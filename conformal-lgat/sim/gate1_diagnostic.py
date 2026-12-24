import itertools
import random
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandapower.topology as top
from tqdm import tqdm

SEED = 42
LOAD_SCALE = 1.15        # Slight grid stress so N-2 faults trigger overloads
NUM_N2_SAMPLES = 150     # Number of random N-2 line pairs to test
V_MIN, V_MAX = 0.90, 1.10


def load_stressed_case39(load_scale: float):
    net = pn.case39()

    # Check if thermal ratings exist; calibrate cleanly if missing or placeholder
    pp.runpp(net, enforce_q_lims=True)
    missing_or_huge = net.line["max_i_ka"].isna() | (net.line["max_i_ka"] > 50.0)
    if missing_or_huge.any():
        base_i = net.res_line["i_ka"].values
        floor_i = max(np.median(base_i) * 1.2, 0.1)
        calibrated = np.maximum(base_i * 1.25, floor_i)
        net.line.loc[missing_or_huge, "max_i_ka"] = calibrated[missing_or_huge]
        print(f"[Info] Calibrated thermal limits for {missing_or_huge.sum()} lines.")

    # Scale loads and generators together so the slack bus doesn't absorb everything
    net.load["p_mw"] *= load_scale
    net.load["q_mvar"] *= load_scale
    net.gen["p_mw"] *= load_scale
    if "max_p_mw" in net.gen.columns:
        net.gen["p_mw"] = net.gen["p_mw"].clip(upper=net.gen["max_p_mw"])

    return net


def is_grid_connected(net) -> bool:
    return len(top.unsupplied_buses(net)) == 0


def run_dc_check(net):
    try:
        pp.rundcpp(net)
        max_load = float(net.res_line.loc[net.line["in_service"], "loading_percent"].max())
        return True, max_load
    except Exception:
        return False, np.inf


def run_ac_check(net):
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
    random.seed(SEED)
    net = load_stressed_case39(LOAD_SCALE)

    line_ids = list(net.line.index)
    all_pairs = list(itertools.combinations(line_ids, 2))
    sampled_pairs = random.sample(all_pairs, min(NUM_N2_SAMPLES, len(all_pairs)))

    stats = {
        "n2_connected": 0,
        "n2_dc_overloaded": 0,
        "dc_approved_switches": 0,
        "ac_diverged": 0,
        "ac_voltage_violation": 0,
        "ac_thermal_still_overloaded": 0,
        "truly_ac_safe": 0,
    }

    for l1, l2 in tqdm(sampled_pairs, desc="Testing N-2 faults"):
        net.line.at[l1, "in_service"] = False
        net.line.at[l2, "in_service"] = False
        try:
            if not is_grid_connected(net):
                continue
            stats["n2_connected"] += 1

            dc_ok, base_dc_load = run_dc_check(net)
            if not dc_ok or base_dc_load <= 100.0:
                continue
            stats["n2_dc_overloaded"] += 1

            # Test every remaining line as a candidate single-line switch
            for cand in line_ids:
                if cand in (l1, l2):
                    continue

                net.line.at[cand, "in_service"] = False
                try:
                    if not is_grid_connected(net):
                        continue

                    cand_dc_ok, cand_dc_load = run_dc_check(net)
                    # DC approves the switch if it clears the thermal overload
                    if cand_dc_ok and cand_dc_load < 100.0:
                        stats["dc_approved_switches"] += 1

                        ac_ok, ac_load, min_v, max_v = run_ac_check(net)
                        if not ac_ok:
                            stats["ac_diverged"] += 1
                        else:
                            v_bad = (min_v < V_MIN) or (max_v > V_MAX)
                            t_bad = ac_load > 100.0
                            if v_bad:
                                stats["ac_voltage_violation"] += 1
                            if t_bad:
                                stats["ac_thermal_still_overloaded"] += 1
                            if not v_bad and not t_bad:
                                stats["truly_ac_safe"] += 1
                finally:
                    net.line.at[cand, "in_service"] = True
        finally:
            net.line.at[l1, "in_service"] = True
            net.line.at[l2, "in_service"] = True

    print("\n=== Gate 1 Diagnostic Results (IEEE 39-bus) ===")
    for k, v in stats.items():
        print(f"{k:30s}: {v}")

    if stats["dc_approved_switches"] > 0:
        dc_false_safe = stats["dc_approved_switches"] - stats["truly_ac_safe"]
        rate = 100.0 * dc_false_safe / stats["dc_approved_switches"]
        print(f"\nDC False-Safe Rate            : {rate:.1f}% ({dc_false_safe}/{stats['dc_approved_switches']})")


if __name__ == "__main__":
    main()