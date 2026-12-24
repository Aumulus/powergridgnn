"""
Multi-grid pure-switching N-1 (and N-2 on dense grids) AC cascade audit.

Enforces strict Step-0 connectivity (`count_unsupplied == 0` after applying both
the fault and candidate switch) so that load-shedding by intentional islanding is
excluded and only pure defensive transmission switching is evaluated.
"""

from __future__ import annotations

import copy
import itertools
import random
import numpy as np
import pandapower.topology as top
from tqdm import tqdm

try:
    from sim.cascade import CascadeResult, run_dc_max_load, simulate_ac_cascade
    from sim.grids import DEFAULT_SCALES, load_grid
except ModuleNotFoundError:
    from cascade import CascadeResult, run_dc_max_load, simulate_ac_cascade
    from grids import DEFAULT_SCALES, load_grid

SEED = 42
MAX_FAULTS_PER_GRID = 50
MAX_CANDS_PER_FAULT = 45

# Test grids at their clean base scales (and case39 @ 1.15 stressed regime)
AUDIT_CONFIGS = [
    ("case_ieee30", DEFAULT_SCALES["case_ieee30"], "N-1"),
    ("case39", DEFAULT_SCALES["case39"], "N-1"),
    ("case39", 1.15, "N-1"),
    ("case89pegase", DEFAULT_SCALES["case89pegase"], "N-1"),
    ("case89pegase", 0.85, "N-1"),
    ("case118", DEFAULT_SCALES["case118"], "N-1"),
    ("case_illinois200", DEFAULT_SCALES["case_illinois200"], "N-1"),
]


def count_unsupplied(base_net, out_lines: list[int]) -> int:
    net = copy.deepcopy(base_net)
    for lid in out_lines:
        net.line.at[lid, "in_service"] = False
    return len(top.unsupplied_buses(net))


def is_mitigated(base_res: CascadeResult, cand_res: CascadeResult) -> bool:
    """True if candidate switch strictly mitigates cascade without new voltage violations."""
    if cand_res.collapsed or cand_res.voltage_violated:
        return False
    if base_res.collapsed:
        return True
    return (
        (cand_res.load_shed_pct <= base_res.load_shed_pct - 5.0)
        or (cand_res.tripped_lines < base_res.tripped_lines)
        or cand_res.ac_safe
    )


def audit_grid(case_name: str, scale: float, mode: str = "N-1") -> dict:
    random.seed(SEED)
    net, calibrated = load_grid(case_name, load_scale=scale)
    line_ids = list(net.line.index)

    if mode == "N-1":
        faults = [[lid] for lid in line_ids]
    else:
        faults = [list(p) for p in itertools.combinations(line_ids, 2)]

    if len(faults) > MAX_FAULTS_PER_GRID:
        faults = random.sample(faults, MAX_FAULTS_PER_GRID)

    tested_connected = 0
    unsafe_faults = 0
    no_action_collapses = 0
    no_action_sheds = []
    no_action_trips = []

    faults_strict_stop = 0
    faults_mitigated = 0
    dc_approved = 0
    dc_false_safe = 0
    dc_collapsed = 0

    for fault in tqdm(faults, desc=f"{case_name} @ {scale:.2f}", leave=False):
        if count_unsupplied(net, fault) > 0:
            continue
        tested_connected += 1

        base_res = simulate_ac_cascade(net, fault_lines=fault)
        if base_res.ac_safe:
            continue

        unsafe_faults += 1
        if base_res.collapsed:
            no_action_collapses += 1
        no_action_sheds.append(base_res.load_shed_pct)
        no_action_trips.append(base_res.tripped_lines)

        base_dc = run_dc_max_load(net, fault)
        remaining = [lid for lid in line_ids if lid not in fault]
        if len(remaining) > MAX_CANDS_PER_FAULT:
            cands = random.sample(remaining, MAX_CANDS_PER_FAULT)
        else:
            cands = remaining

        got_stop = False
        got_mitigate = False
        for c in cands:
            # Strict Step-0 connectivity: exclude switches that island any bus
            if count_unsupplied(net, fault + [c]) > 0:
                continue

            cand_res = simulate_ac_cascade(net, fault_lines=fault, switch_lines=[c])
            if cand_res.ac_safe:
                got_stop = True
            if is_mitigated(base_res, cand_res):
                got_mitigate = True

            if base_dc > 100.0:
                cand_dc = run_dc_max_load(net, fault + [c])
                if cand_dc < 100.0:
                    dc_approved += 1
                    if not cand_res.ac_safe:
                        dc_false_safe += 1
                    if cand_res.collapsed:
                        dc_collapsed += 1

        if got_stop:
            faults_strict_stop += 1
        if got_mitigate:
            faults_mitigated += 1

    avg_shed = float(np.mean(no_action_sheds)) if no_action_sheds else 0.0
    avg_trips = float(np.mean(no_action_trips)) if no_action_trips else 0.0
    dc_false_str = (
        f"{100.0 * dc_false_safe / dc_approved:.1f}% ({dc_false_safe}/{dc_approved})"
        if dc_approved > 0
        else "N/A"
    )
    return {
        "grid": case_name,
        "scale": scale,
        "tested": tested_connected,
        "unsafe": unsafe_faults,
        "collapses": no_action_collapses,
        "avg_shed": avg_shed,
        "avg_trips": avg_trips,
        "strict_stop": faults_strict_stop,
        "mitigated": faults_mitigated,
        "dc_false": dc_false_str,
        "dc_collapsed": dc_collapsed,
    }


def main() -> None:
    header = (
        f"{'Grid':18s} | {'Scale':>5} | {'Conn':>4} | {'Unsafe':>6} | {'Coll':>4} | "
        f"{'AvgShed':>7} | {'Trips':>5} | {'Stop':>4} | {'Mitig':>5} | {'DC False-Safe (Coll)'}"
    )
    print("\n=== Pure-Switching Multi-Grid AC Cascade Audit (No Step-0 Islanding) ===", flush=True)
    print(header, flush=True)
    print("-" * len(header) + "-" * 10, flush=True)

    rows = []
    for name, scale, mode in AUDIT_CONFIGS:
        r = audit_grid(name, scale, mode)
        rows.append(r)
        print(
            f"{r['grid']:18s} | {r['scale']:5.2f} | {r['tested']:4d} | {r['unsafe']:6d} | "
            f"{r['collapses']:4d} | {r['avg_shed']:6.1f}% | {r['avg_trips']:5.2f} | "
            f"{r['strict_stop']:4d} | {r['mitigated']:5d} | {r['dc_false']} [coll={r['dc_collapsed']}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
