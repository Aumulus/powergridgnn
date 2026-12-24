import itertools
import random
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandapower.topology as top
from tqdm import tqdm

SEED = 42
NUM_N2_SAMPLES = 40
V_MIN, V_MAX = 0.90, 1.10
TRIP_THRESH = 115.0  # Emergency thermal relay trip threshold (%)


def load_grid(case_name: str, load_scale: float):
    net = getattr(pn, case_name)()
    pp.runpp(net, enforce_q_lims=True)

    bad_lim = (
        net.line["max_i_ka"].isna()
        | (net.line["max_i_ka"] <= 0.0)
        | (net.line["max_i_ka"] > 50.0)
    )
    if bad_lim.any():
        base_i = net.res_line["i_ka"].values
        floor_i = max(np.median(base_i) * 1.2, 0.1)
        calibrated = np.maximum(base_i * 1.30, floor_i)
        net.line.loc[bad_lim, "max_i_ka"] = calibrated[bad_lim]

    net.load["p_mw"] *= load_scale
    net.load["q_mvar"] *= load_scale
    net.gen["p_mw"] *= load_scale
    if "max_p_mw" in net.gen.columns:
        has_cap = net.gen["max_p_mw"].notna() & (net.gen["max_p_mw"] > 0)
        net.gen.loc[has_cap, "p_mw"] = np.minimum(
            net.gen.loc[has_cap, "p_mw"], net.gen.loc[has_cap, "max_p_mw"]
        )
    return net


def run_dc(net):
    try:
        pp.rundcpp(net)
        return True, float(net.res_line.loc[net.line["in_service"], "loading_percent"].max())
    except Exception:
        return False, np.inf


def run_ac(net):
    try:
        pp.runpp(net, enforce_q_lims=True, max_iteration=30)
        in_srv = net.line["in_service"]
        max_load = float(net.res_line.loc[in_srv, "loading_percent"].max())
        min_v = float(net.res_bus["vm_pu"].min())
        max_v = float(net.res_bus["vm_pu"].max())
        return True, max_load, min_v, max_v
    except Exception:
        return False, np.inf, np.nan, np.nan


def analyze(case_name: str, load_scale: float):
    random.seed(SEED)
    net = load_grid(case_name, load_scale)
    b_ok, b_load, b_vmin, b_vmax = run_ac(net)

    line_ids = list(net.line.index)
    sampled_pairs = random.sample(list(itertools.combinations(line_ids, 2)), NUM_N2_SAMPLES)

    s = {
        "connected": 0,
        "ac_div": 0,
        "ac_therm_only": 0,
        "ac_volt_only": 0,
        "ac_both": 0,
        "n2_above_trip": 0,
        "cases_strict_rescue": 0,
        "cases_stop_115_trip": 0,
        "cases_relieve_5pct": 0,
        "dc_approved": 0,
        "dc_false_safe": 0,
    }

    for l1, l2 in tqdm(sampled_pairs, desc=f"{case_name} @ {load_scale:.2f}", leave=False):
        net.line.at[l1, "in_service"] = False
        net.line.at[l2, "in_service"] = False
        try:
            if len(top.unsupplied_buses(net)) > 0:
                continue
            s["connected"] += 1

            dc_ok, dc_load = run_dc(net)
            ac_ok, ac_load, vmin, vmax = run_ac(net)

            t_bad = (not ac_ok) or (ac_load > 100.0)
            v_bad = (not ac_ok) or (vmin < V_MIN) or (vmax > V_MAX)
            if not ac_ok:
                s["ac_div"] += 1
            elif t_bad and v_bad:
                s["ac_both"] += 1
            elif t_bad:
                s["ac_therm_only"] += 1
            elif v_bad:
                s["ac_volt_only"] += 1
            else:
                continue  # Fault caused no AC violation at all

            above_trip = (not ac_ok) or (ac_load > TRIP_THRESH)
            if above_trip:
                s["n2_above_trip"] += 1

            dc_was_overloaded = dc_ok and (dc_load > 100.0)
            got_strict = False
            got_stop_trip = False
            got_relieve = False

            for cand in line_ids:
                if cand in (l1, l2):
                    continue
                net.line.at[cand, "in_service"] = False
                try:
                    if len(top.unsupplied_buses(net)) > 0:
                        continue

                    c_dc_ok, c_dc_load = run_dc(net)
                    c_ac_ok, c_ac_load, c_vmin, c_vmax = run_ac(net)
                    c_v_ok = c_ac_ok and (V_MIN <= c_vmin) and (c_vmax <= V_MAX)
                    c_strict = c_v_ok and (c_ac_load <= 100.0)

                    if c_strict:
                        got_strict = True
                    if above_trip and c_v_ok and (c_ac_load <= TRIP_THRESH):
                        got_stop_trip = True
                    if ac_ok and t_bad and c_v_ok and (c_ac_load <= ac_load - 5.0):
                        got_relieve = True

                    # Fixed DC filter: only count if DC saw an overload AND switch cleared it
                    if dc_was_overloaded and c_dc_ok and (c_dc_load < 100.0):
                        s["dc_approved"] += 1
                        if not c_strict:
                            s["dc_false_safe"] += 1
                finally:
                    net.line.at[cand, "in_service"] = True

            if got_strict:
                s["cases_strict_rescue"] += 1
            if got_stop_trip:
                s["cases_stop_115_trip"] += 1
            if got_relieve:
                s["cases_relieve_5pct"] += 1
        finally:
            net.line.at[l1, "in_service"] = True
            net.line.at[l2, "in_service"] = True

    total_bad = s["ac_div"] + s["ac_therm_only"] + s["ac_volt_only"] + s["ac_both"]
    dc_rate = f"{100.0 * s['dc_false_safe'] / s['dc_approved']:.1f}%" if s["dc_approved"] > 0 else "N/A"
    print(f"\n=== {case_name} (scale={load_scale:.2f}) | Base AC: load={b_load:.1f}%, Vmin={b_vmin:.3f} ===")
    print(f"  N-2 faults w/ AC issue : {total_bad}/{s['connected']}  "
          f"(Div={s['ac_div']}, ThermOnly={s['ac_therm_only']}, VoltOnly={s['ac_volt_only']}, Both={s['ac_both']})")
    print(f"  Strict <=100% rescue   : {s['cases_strict_rescue']}/{total_bad}")
    print(f"  Stops >115% trip       : {s['cases_stop_115_trip']}/{s['n2_above_trip']}")
    print(f"  Cuts AC load by >=5%   : {s['cases_relieve_5pct']}/{total_bad}")
    print(f"  True DC False-Safe     : {dc_rate} ({s['dc_false_safe']}/{s['dc_approved']})")


if __name__ == "__main__":
    for case in ["case39", "case57"]:
        for scale in [1.05, 1.10]:
            analyze(case, scale)