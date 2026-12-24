import numpy as np
import pandapower as pp
import pandapower.networks as pn

V_MIN = 0.90
V_MAX = 1.10

# Default starting load scales for each benchmark grid
# (chosen so every un-faulted base grid starts healthy under AC + Q-limits)
DEFAULT_SCALES = {
    "case_ieee30": 1.00,
    "case39": 1.10,
    "case89pegase": 0.90,
    "case118": 1.10,
    "case_illinois200": 0.85,
}


def load_grid(case_name: str, load_scale: float | None = None, target_base_margin: float = 1.35):
    """
    Load a pandapower benchmark grid with standardized thermal ratings and scaling.
    - Keeps authentic thermal ratings when present (e.g., case39, case89pegase, case_illinois200).
    - Calibrates missing/placeholder ratings (raw peak loading < 20%) so nominal peak
      loading sits at 1 / target_base_margin (~74.1%, matching IEEE 39-bus).
    """
    if load_scale is None:
        load_scale = DEFAULT_SCALES.get(case_name, 1.0)

    net = getattr(pn, case_name)()

    # 1. Inspect raw base-case flows without Q-limits to detect missing/dummy thermal limits
    pp.runpp(net, enforce_q_lims=False)
    raw_loading = net.res_line["loading_percent"].values
    raw_max = float(np.nanmax(raw_loading)) if not np.all(np.isnan(raw_loading)) else 0.0
    needs_calibration = (
        net.line["max_i_ka"].isna().any()
        or (net.line["max_i_ka"] <= 0.0).any()
        or (raw_max < 20.0)
    )

    if needs_calibration:
        base_i = np.nan_to_num(net.res_line["i_ka"].values, nan=0.0)
        nonzero_i = base_i[base_i > 1e-4]
        floor_i = float(np.median(nonzero_i)) * 0.8 if len(nonzero_i) > 0 else 0.1
        net.line["max_i_ka"] = np.maximum(base_i * target_base_margin, floor_i)

    # 2. Scale active/reactive loads and generator dispatch together
    if load_scale != 1.0:
        net.load["p_mw"] *= load_scale
        net.load["q_mvar"] *= load_scale
        net.gen["p_mw"] *= load_scale

        if "max_p_mw" in net.gen.columns:
            has_max = net.gen["max_p_mw"].notna() & (net.gen["max_p_mw"] > 0)
            net.gen.loc[has_max, "p_mw"] = np.minimum(
                net.gen.loc[has_max, "p_mw"], net.gen.loc[has_max, "max_p_mw"]
            )
        if "min_p_mw" in net.gen.columns:
            has_min = net.gen["min_p_mw"].notna()
            net.gen.loc[has_min, "p_mw"] = np.maximum(
                net.gen.loc[has_min, "p_mw"], net.gen.loc[has_min, "min_p_mw"]
            )

    return net, needs_calibration


def check_ac_health(net):
    """Run full AC power flow with generator Q-limits enforced and return summary metrics."""
    try:
        pp.runpp(net, enforce_q_lims=True, max_iteration=40)
        in_srv = net.line["in_service"]
        max_load = float(net.res_line.loc[in_srv, "loading_percent"].max())
        vmin = float(net.res_bus["vm_pu"].min())
        vmax = float(net.res_bus["vm_pu"].max())
        healthy = (max_load <= 100.0) and (V_MIN <= vmin) and (vmax <= V_MAX)
        return True, healthy, max_load, vmin, vmax
    except Exception:
        return False, False, np.inf, np.nan, np.nan


if __name__ == "__main__":
    print(f"{'Grid':18s} | {'Scale':>5} | {'Calib':>5} | {'AC OK':>5} | {'Healthy':>7} | {'Peak Load':>9} | {'Vmin - Vmax'}")
    print("-" * 82)
    for name, scale in DEFAULT_SCALES.items():
        net, cal = load_grid(name, scale)
        ok, healthy, load, vmin, vmax = check_ac_health(net)
        print(
            f"{name:18s} | {scale:5.2f} | {str(cal):>5} | {str(ok):>5} | {str(healthy):>7} | "
            f"{load:8.1f}% | [{vmin:.3f}, {vmax:.3f}]"
        )