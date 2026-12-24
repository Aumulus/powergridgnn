import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandapower.topology as top


def inspect_grid(case_name: str):
    net = getattr(pn, case_name)()
    n_bus = len(net.bus)
    n_line = len(net.line)
    n_trafo = len(net.trafo)

    max_i = net.line["max_i_ka"]
    i_min = float(np.nanmin(max_i)) if not max_i.isna().all() else np.nan
    i_med = float(np.nanmedian(max_i)) if not max_i.isna().all() else np.nan
    i_max = float(np.nanmax(max_i)) if not max_i.isna().all() else np.nan

    # Base AC WITHOUT Q limits
    try:
        pp.runpp(net, enforce_q_lims=False)
        v_noq = float(net.res_bus["vm_pu"].min())
        load_noq = float(net.res_line["loading_percent"].max())
    except Exception:
        v_noq, load_noq = np.nan, np.nan

    # Base AC WITH Q limits
    try:
        pp.runpp(net, enforce_q_lims=True)
        v_q = float(net.res_bus["vm_pu"].min())
        load_q = float(net.res_line["loading_percent"].max())
    except Exception:
        v_q, load_q = np.nan, np.nan

    print(
        f"{case_name:8s} | Bus:{n_bus:3d} Line:{n_line:3d} Trafo:{n_trafo:3d} | "
        f"max_i_ka [min/med/max]: {i_min:.2f}/{i_med:.2f}/{i_max:.2f} | "
        f"No-Q (Vmin={v_noq:.3f}, Load={load_noq:5.1f}%) | "
        f"Q-Lim (Vmin={v_q:.3f}, Load={load_q:5.1f}%)"
    )


def check_case39_n1(load_scale: float):
    net = pn.case39()
    net.load["p_mw"] *= load_scale
    net.load["q_mvar"] *= load_scale
    net.gen["p_mw"] *= load_scale
    if "max_p_mw" in net.gen.columns:
        net.gen["p_mw"] = net.gen["p_mw"].clip(upper=net.gen["max_p_mw"])

    line_ids = list(net.line.index)
    n1_overloaded = 0
    cases_strict = 0
    cases_relieve_5 = 0
    dc_appr = 0
    dc_false = 0

    for l1 in line_ids:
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
            n1_overloaded += 1

            got_strict = False
            got_relieve = False
            for cand in line_ids:
                if cand == l1:
                    continue
                net.line.at[cand, "in_service"] = False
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
                        got_relieve = True
                    if dc_load > 100.0 and c_dc < 100.0:
                        dc_appr += 1
                        if not c_strict:
                            dc_false += 1
                finally:
                    net.line.at[cand, "in_service"] = True

            if got_strict:
                cases_strict += 1
            if got_relieve:
                cases_relieve_5 += 1
        finally:
            net.line.at[l1, "in_service"] = True

    rate = f"{100.0 * dc_false / dc_appr:.1f}%" if dc_appr > 0 else "N/A"
    print(
        f"case39 N-1 @ {load_scale:.2f} | AC Faults: {n1_overloaded:2d} | "
        f"Strict Rescue: {cases_strict:2d} | >=5% Relief: {cases_relieve_5:2d} | "
        f"DC False-Safe: {rate} ({dc_false}/{dc_appr})"
    )


if __name__ == "__main__":
    print("=== Raw Benchmark Inspection (scale=1.00) ===")
    for name in ["case39", "case57", "case118", "case300"]:
        inspect_grid(name)

    print("\n=== Exhaustive N-1 Switching Check on case39 ===")
    for s in [1.05, 1.10, 1.15, 1.20]:
        check_case39_n1(s)