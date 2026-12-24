import copy
from dataclasses import dataclass
import numpy as np
import pandapower as pp
import pandapower.topology as top
from tqdm import tqdm

try:
    from sim.grids import load_grid, V_MIN, V_MAX
except ModuleNotFoundError:
    from grids import load_grid, V_MIN, V_MAX


@dataclass
class CascadeResult:
    collapsed: bool          # True if AC power flow diverged (voltage collapse)
    voltage_violated: bool   # True if any surviving bus left [0.90, 1.10] pu
    tripped_lines: int       # Extra lines that tripped during the cascade
    cascade_steps: int       # Number of domino rounds before stopping
    load_shed_pct: float     # % of total active demand (MW) blacked out
    final_max_load: float    # Peak surviving line loading (%) at steady state
    final_min_v: float       # Minimum surviving bus voltage (pu) at steady state
    ac_safe: bool            # True if zero cascade, zero blackout, healthy voltages


def simulate_ac_cascade(
    base_net,
    fault_lines: list[int],
    switch_lines: list[int] | None = None,
    thermal_trip_pct: float = 100.0,
    instant_trip_pct: float = 120.0,
    max_steps: int = 15,
) -> CascadeResult:
    """
    Simulate a multi-step AC cascading outage starting from fault_lines + optional switch_lines.
    Uses inverse-time relay logic: lines > instant_trip_pct trip immediately together;
    otherwise the single most overloaded line > thermal_trip_pct trips each step.
    """
    net = copy.deepcopy(base_net)
    total_load_mw = float(net.load.loc[net.load["in_service"], "p_mw"].sum())

    # Apply initial fault(s) and defensive switch action(s)
    for lid in fault_lines:
        net.line.at[lid, "in_service"] = False
    if switch_lines:
        for lid in switch_lines:
            net.line.at[lid, "in_service"] = False

    tripped_lines = 0
    cascade_steps = 0
    voltage_violated = False
    final_max_load = 0.0
    final_min_v = np.nan

    for step in range(max_steps):
        # 1. Deactivate any buses isolated from the main slack/ext_grid
        unsupplied = top.unsupplied_buses(net)
        if unsupplied:
            net.bus.loc[list(unsupplied), "in_service"] = False

        active_buses = set(net.bus.index[net.bus["in_service"]])
        if not active_buses:
            return CascadeResult(True, True, tripped_lines, step, 100.0, np.inf, np.nan, False)

        # 2. Run full AC power flow with generator Q-limits enforced
        try:
            pp.runpp(net, enforce_q_lims=True, max_iteration=35)
        except Exception:
            return CascadeResult(True, True, tripped_lines, step, 100.0, np.inf, np.nan, False)

        # 3. Check surviving bus voltages
        surv_v = net.res_bus.loc[net.bus["in_service"], "vm_pu"].dropna()
        if surv_v.empty:
            return CascadeResult(True, True, tripped_lines, step, 100.0, np.inf, np.nan, False)

        min_v = float(surv_v.min())
        max_v = float(surv_v.max())
        final_min_v = min_v
        if min_v < V_MIN or max_v > V_MAX:
            voltage_violated = True

        # 4. Check surviving line thermal loadings
        active_lines = (
            net.line["in_service"]
            & net.line["from_bus"].isin(active_buses)
            & net.line["to_bus"].isin(active_buses)
        )
        loadings = net.res_line.loc[active_lines, "loading_percent"].dropna()
        if loadings.empty:
            final_max_load = 0.0
            break

        final_max_load = float(loadings.max())

        # 5. Decide which overloaded line(s) trip next
        instant = loadings[loadings > instant_trip_pct]
        if not instant.empty:
            to_trip = list(instant.index)
        else:
            over = loadings[loadings > thermal_trip_pct]
            if not over.empty:
                to_trip = [int(over.idxmax())]
            else:
                break  # Cascade stabilized!

        for lid in to_trip:
            net.line.at[lid, "in_service"] = False
        tripped_lines += len(to_trip)
        cascade_steps += 1

    # Compute final load shed (%) from any blacked-out islands
    active_buses = set(net.bus.index[net.bus["in_service"]])
    served_mask = net.load["in_service"] & net.load["bus"].isin(active_buses)
    served_mw = float(net.load.loc[served_mask, "p_mw"].sum())
    load_shed_pct = 100.0 * max(0.0, total_load_mw - served_mw) / max(total_load_mw, 1e-6)

    # If the loop hit max_steps while still overloaded, mark as unresolved
    still_overloaded = final_max_load > thermal_trip_pct
    ac_safe = (
        (not voltage_violated)
        and (tripped_lines == 0)
        and (load_shed_pct < 1e-3)
        and (not still_overloaded)
    )

    return CascadeResult(
        collapsed=False,
        voltage_violated=voltage_violated,
        tripped_lines=tripped_lines,
        cascade_steps=cascade_steps,
        load_shed_pct=load_shed_pct,
        final_max_load=final_max_load,
        final_min_v=final_min_v,
        ac_safe=ac_safe,
    )


def run_dc_max_load(base_net, out_lines: list[int]) -> float:
    """Fast DC check used to see what a DC-only policy would approve."""
    net = copy.deepcopy(base_net)
    for lid in out_lines:
        net.line.at[lid, "in_service"] = False
    if top.unsupplied_buses(net):
        return np.inf
    try:
        pp.rundcpp(net)
        return float(net.res_line.loc[net.line["in_service"], "loading_percent"].max())
    except Exception:
        return np.inf


if __name__ == "__main__":
    # Smoke test on IEEE 39-bus @ 1.15: compare No-Action vs DC-Approved vs Best AC Switch
    net, _ = load_grid("case39", load_scale=1.15)
    line_ids = list(net.line.index)

    cascading_faults = 0
    no_action_collapses = 0
    no_action_sheds = []
    no_action_trips = []

    dc_switch_total = 0
    dc_switch_collapsed = 0
    dc_switch_stopped = 0

    faults_stopped_by_ac = 0
    faults_improved_by_ac = 0

    for l1 in tqdm(line_ids, desc="Simulating N-1 cascades on case39 @ 1.15"):
        base_res = simulate_ac_cascade(net, fault_lines=[l1])
        if base_res.ac_safe:
            continue  # Fault didn't trigger any cascade or violation

        cascading_faults += 1
        if base_res.collapsed:
            no_action_collapses += 1
        no_action_sheds.append(base_res.load_shed_pct)
        no_action_trips.append(base_res.tripped_lines)

        base_dc = run_dc_max_load(net, [l1])
        got_stop = False
        got_improve = False

        for c in line_ids:
            if c == l1:
                continue
            cand_res = simulate_ac_cascade(net, fault_lines=[l1], switch_lines=[c])

            if cand_res.ac_safe:
                got_stop = True
            if (not cand_res.collapsed) and (
                (base_res.collapsed)
                or (cand_res.load_shed_pct < base_res.load_shed_pct - 1.0)
                or (cand_res.tripped_lines < base_res.tripped_lines)
            ):
                got_improve = True

            # Check if a DC policy would have approved this switch
            if base_dc > 100.0:
                cand_dc = run_dc_max_load(net, [l1, c])
                if cand_dc < 100.0:
                    dc_switch_total += 1
                    if cand_res.collapsed:
                        dc_switch_collapsed += 1
                    if cand_res.ac_safe:
                        dc_switch_stopped += 1

        if got_stop:
            faults_stopped_by_ac += 1
        if got_improve:
            faults_improved_by_ac += 1

    print("\n=== Multi-Step AC Cascade Smoke Test (case39 @ 1.15, N-1) ===")
    print(f"Cascading / unsafe N-1 faults : {cascading_faults} / {len(line_ids)}")
    print(f"  No-Action collapses         : {no_action_collapses} / {cascading_faults}")
    print(f"  No-Action avg load shed     : {np.mean(no_action_sheds):.1f}%")
    print(f"  No-Action avg extra trips   : {np.mean(no_action_trips):.2f} lines")
    print(f"Faults fully stopped by AC sw : {faults_stopped_by_ac} / {cascading_faults}")
    print(f"Faults improved by AC switch  : {faults_improved_by_ac} / {cascading_faults}")
    if dc_switch_total > 0:
        print(
            f"DC-approved switches tested   : {dc_switch_total} "
            f"(AC Safe: {dc_switch_stopped}, Collapsed: {dc_switch_collapsed})"
        )