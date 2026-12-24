import random
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandapower.topology as top

SEED = 42


def audit_network(name: str):
    fn = getattr(pn, name, None)
    if fn is None:
        print(f"{name:18s} | NOT AVAILABLE in this pandapower version")
        return

    net = fn()
    n_bus, n_line, n_trafo = len(net.bus), len(net.line), len(net.trafo)

    # Test No-Q
    try:
        pp.runpp(net, enforce_q_lims=False)
        v_noq = float(net.res_bus["vm_pu"].min())
        v_max_noq = float(net.res_bus["vm_pu"].max())
        l_noq = float(net.res_line["loading_percent"].max()) if n_line > 0 else np.nan
    except Exception as e:
        v_noq, v_max_noq, l_noq = np.nan, np.nan, np.nan

    # Test Q-Lim (try default init, then dc init if needed)
    q_status = "OK"
    v_q, v_max_q, l_q = np.nan, np.nan, np.nan
    try:
        pp.runpp(net, enforce_q_lims=True, max_iteration=40)
        v_q = float(net.res_bus["vm_pu"].min())
        v_max_q = float(net.res_bus["vm_pu"].max())
        l_q = float(net.res_line["loading_percent"].max()) if n_line > 0 else np.nan
    except Exception:
        try:
            pp.runpp(net, enforce_q_lims=True, init="dc", max_iteration=40)
            q_status = "OK(dc)"
            v_q = float(net.res_bus["vm_pu"].min())
            v_max_q = float(net.res_bus["vm_pu"].max())
            l_q = float(net.res_line["loading_percent"].max()) if n_line > 0 else np.nan
        except Exception:
            q_status = "DIVERG"

    print(
        f"{name:18s} | B:{n_bus:3d} L:{n_line:3d} T:{n_trafo:3d} | "
        f"NoQ V=[{v_noq:.3f},{v_max_noq:.3f}] L={l_noq:5.1f}% | "
        f"QLim {q_status:6s} V=[{v_q:.3f},{v_max_q:.3f}] L={l_q:5.1f}%"
    )


def inspect_case57_low_buses():
    net = pn.case57()
    pp.runpp(net, enforce_q_lims=False)
    low = net.res_bus[net.res_bus["vm_pu"] < 0.90]["vm_pu"].sort_values()
    print(f"\n[case57 detail] Buses with V < 0.90 pu: {len(low)}")
    print(low.head(8).to_string())


def test_calibrated_case118(load_scale: float = 1.10, sample_n1: int = 35):
    random.seed(SEED)
    net = pn.case118()
    pp.runpp(net, enforce_q_lims=True)

    # Uniform thermal calibration: peak base-case line sits at 1/1.30 = 76.9%
    base_i = net.res_line["i_ka"].values
    floor_i = max(float(np.median(base_i)), 0.1)
    net.line["max_i_ka"] = np.maximum(base_i * 1.30, floor_i)

    # Scale load + gen
    net.load["p_mw"] *= load_scale
    net.load["q_mvar"] *= load_scale
    net.gen["p_mw"] *= load_scale
    if "max_p_mw" in net.gen.columns:
        cap = net.gen["max_p_mw"].notna() & (net.gen["max_p_mw"] > 0)
        net.gen.loc[cap, "p_mw"] = np.minimum(net.gen.loc[cap, "p_mw"], net.gen.loc[cap, "max_p_mw"])

    pp.runpp(net, enforce_q_lims=True)
    b_load = float(net.res_line["loading_percent"].max())
    b_vmin = float(net.res_bus["vm_pu"].min())

    line_ids = list(net.line.index)
    faults = random.sample(line_ids, min(sample_n1, len(line_ids)))

    n1_bad, strict_r, relief_r, dc_appr, dc_false = 0, 0, 0, 0, 0

    for l1 in faults:
        net.line.at[l1, "in_service"] = False
        try:
            if len(top.unsupplied_buses(net)) > 0:
                continue
            try:
                pp.rundcpp(net)
                dc_load = float(net.res_line.loc[net.line["in_service"], "loading_percent"].max())
            except Exception:
                dc_load = np.inf

            try:
                pp.runpp(net, enforce_q_lims=True, max_iteration=30)
                ac_ok = True
                ac_load = float(net.res_line.loc[net.line["in_service"], "loading_percent"].max())
                vmin = float(net.res_bus["vm_pu"].min())
                vmax = float(net.res_bus["vm_pu"].max())
            except Exception:
                ac_ok, ac_load, vmin, vmax = False, np.inf, np.nan, np.nan

            if ac_ok and ac_load <= 100.0 and 0.90 <= vmin and vmax <= 1.10:
                continue
            n1_bad += 1

            # Sample 40 candidate switches per fault to keep this quick
            cands = random.sample([x for x in line_ids if x != l1], 40)
            got_strict, got_relief = False, False
            for c in cands:
                net.line.at[c, "in_service"] = False
                try:
                    if len(top.unsupplied_buses(net)) > 0:
                        continue
                    try:
                        pp.rundcpp(net)
                        c_dc = float(net.res_line.loc[net.line["in_service"], "loading_percent"].max())
                    except Exception:
                        c_dc = np.inf
                    try:
                        pp.runpp(net, enforce_q_lims=True, max_iteration=30)
                        c_ac_ok = True
                        c_ac = float(net.res_line.loc[net.line["in_service"], "loading_percent"].max())
                        c_vmin = float(net.res_bus["vm_pu"].min())
                        c_vmax = float(net.res_bus["vm_pu"].max())
                    except Exception:
                        c_ac_ok, c_ac, c_vmin, c_vmax = False, np.inf, np.nan, np.nan

                    c_v_ok = c_ac_ok and (0.90 <= c_vmin) and (c_vmax <= 1.10)
                    c_strict = c_v_ok and (c_ac <= 100.0)
                    if c_strict:
                        got_strict = True
                    if ac_ok and c_v_ok and (c_ac <= ac_load - 5.0):
                        got_relief = True
                    if dc_load > 100.0 and c_dc < 100.0:
                        dc_appr += 1
                        if not c_strict:
                            dc_false += 1
                finally:
                    net.line.at[c, "in_service"] = True

            if got_strict:
                strict_r += 1
            if got_relief:
                relief_r += 1
        finally:
            net.line.at[l1, "in_service"] = True

    rate = f"{100.0 * dc_false / dc_appr:.1f}%" if dc_appr > 0 else "N/A"
    print(
        f"\n[Calibrated case118 @ {load_scale:.2f}] Base AC: Load={b_load:.1f}%, Vmin={b_vmin:.3f}\n"
        f"  N-1 AC Faults: {n1_bad}/{sample_n1} | Strict Rescue: {strict_r} | >=5% Relief: {relief_r} | "
        f"DC False-Safe: {rate} ({dc_false}/{dc_appr})"
    )


if __name__ == "__main__":
    print("=== Built-in Pandapower Grid Audit (scale=1.00) ===")
    for g in ["case_ieee30", "case39", "case57", "case89pegase", "case118", "case_illinois200", "case300"]:
        audit_network(g)

    inspect_case57_low_buses()
    test_calibrated_case118(load_scale=1.10, sample_n1=35)