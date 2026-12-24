import itertools
import random
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandapower.topology as top

SEED = 42
LOAD_SCALES = [1.00, 1.05, 1.10, 1.15]
NUM_N2_SAMPLES = 50
V_MIN, V_MAX = 0.90, 1.10


def load_case39(load_scale: float):
    net = pn.case39()
    pp.runpp(net, enforce_q_lims=True)

    missing_or_huge = net.line["max_i_ka"].isna() | (net.line["max_i_ka"] > 50.0)
    if missing_or_huge.any():
        base_i = net.res_line["i_ka"].values
        floor_i = max(np.median(base_i) * 1.2, 0.1)
        calibrated = np.maximum(base_i * 1.25, floor_i)
        net.line.loc[missing_or_huge, "max_i_ka"] = calibrated[missing_or_huge]

    net.load["p_mw"] *= load_scale
    net.load["q_mvar"] *= load_scale
    net.gen["p_mw"] *= load_scale
    if "max_p_mw" in net.gen.columns:
        net.gen["p_mw"] = net.gen["p_mw"].clip(upper=net.gen["max_p_mw"])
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


def main():
    print(f"{'Scale':>5} | {'Base AC':>7} | {'Base Load%':>10} | {'Base Vmin':>9} | "
          f"{'N2 Overld':>9} | {'DC Appr':>7} | {'DC False%':>9} | {'AC Div':>6} | {'Cases w/ AC Rescue':>18}")
    print("-" * 105)

    for scale in LOAD_SCALES:
        random.seed(SEED)
        net = load_case39(scale)

        base_ok, base_load, base_vmin, base_vmax = run_ac(net)
        base_healthy = base_ok and (base_load <= 100.0) and (V_MIN <= base_vmin) and (base_vmax <= V_MAX)

        line_ids = list(net.line.index)
        sampled_pairs = random.sample(list(itertools.combinations(line_ids, 2)), NUM_N2_SAMPLES)

        n2_overloaded = 0
        dc_approved = 0
        dc_false_safe = 0
        ac_diverged = 0
        cases_with_ac_rescue = 0

        for l1, l2 in sampled_pairs:
            net.line.at[l1, "in_service"] = False
            net.line.at[l2, "in_service"] = False
            try:
                if len(top.unsupplied_buses(net)) > 0:
                    continue

                ac_ok, ac_load, vmin, vmax = run_ac(net)
                ac_is_bad = (not ac_ok) or (ac_load > 100.0) or (vmin < V_MIN) or (vmax > V_MAX)
                if not ac_is_bad:
                    continue
                n2_overloaded += 1

                found_ac_rescue = False
                for cand in line_ids:
                    if cand in (l1, l2):
                        continue
                    net.line.at[cand, "in_service"] = False
                    try:
                        if len(top.unsupplied_buses(net)) > 0:
                            continue

                        dc_ok, dc_load = run_dc(net)
                        c_ac_ok, c_ac_load, c_vmin, c_vmax = run_ac(net)
                        c_ac_safe = c_ac_ok and (c_ac_load <= 100.0) and (V_MIN <= c_vmin) and (c_vmax <= V_MAX)

                        if c_ac_safe:
                            found_ac_rescue = True

                        if dc_ok and dc_load < 100.0:
                            dc_approved += 1
                            if not c_ac_safe:
                                dc_false_safe += 1
                                if not c_ac_ok:
                                    ac_diverged += 1
                    finally:
                        net.line.at[cand, "in_service"] = True

                if found_ac_rescue:
                    cases_with_ac_rescue += 1
            finally:
                net.line.at[l1, "in_service"] = True
                net.line.at[l2, "in_service"] = True

        false_pct = f"{100.0 * dc_false_safe / dc_approved:.1f}%" if dc_approved > 0 else "N/A"
        status = "OK" if base_healthy else "VIOL"
        print(f"{scale:5.2f} | {status:>7} | {base_load:9.1f}% | {base_vmin:9.3f} | "
              f"{n2_overloaded:9d} | {dc_approved:7d} | {false_pct:>9} | {ac_diverged:6d} | "
              f"{cases_with_ac_rescue:3d} / {n2_overloaded:<3d}")


if __name__ == "__main__":
    main()