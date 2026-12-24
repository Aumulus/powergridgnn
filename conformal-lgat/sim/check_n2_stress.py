"""
Check N-2 (and stressed N-1) cascade regimes on the dense unseen test grids:
- case89pegase (at 0.85, 0.90)
- case_illinois200 (at 0.85, 0.95, 1.00, 1.05)

Enforces strict Step-0 connectivity (`count_unsupplied == 0` after [fault, switch]).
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
    from sim.grids import check_ac_health, load_grid
except ModuleNotFoundError:
    from cascade import CascadeResult, run_dc_max_load, simulate_ac_cascade
    from grids import check_ac_health, load_grid

SEED = 42
NUM_FAULTS = 40
NUM_CANDS = 40

TESTS = [
    ("case89pegase", 0.85, "N-2"),
    ("case89pegase", 0.90, "N-2"),
    ("case_illinois200", 0.95, "N-1"),
    ("case_illinois200", 1.05, "N-1"),
    ("case_illinois200", 0.85, "N-2"),
    ("case_illinois200", 0.95, "N-2"),
]


def count_unsupplied(base_net, out_lines: list[int]) -> int:
    net = copy.deepcopy(base_net)
    for lid in out_lines:
        net.line.at[lid, "in_service"] = False
    return len(top.unsupplied_buses(net))


def is_mitigated(base_res: CascadeResult, cand_res: CascadeResult) -> bool:
    if cand_res.collapsed or cand_res.voltage_violated:
        return False
    if base_res.collapsed:
        return True
    return (
        (cand_res.load_shed_pct <= base_res.load_shed_pct - 5.0)
        or (cand_res.tripped_lines < base_res.tripped_lines)
        or cand_res.ac_safe
    )


def run_one(case_name: str, scale: float, mode: str) -> None:
    random.seed(SEED)
    net, _ = load_grid(case_name, load_scale=scale)
    ok, healthy, b_load, b_vmin, b_vmax = check_ac_health(net)
    if not ok or not healthy:
        print(
            f"{case_name:18s} | {scale:5.2f} | {mode:3s} | BASE UNHEALTHY "
            f"(ok={ok}, load={b_load:.1f}%, V=[{b_vmin:.3f},{b_vmax:.3f}])",
            flush=True,
        )
        return

    line_ids = list(net.line.index)
    if mode == "N-1":
        pool = [[x] for x in line_ids]
    else:
        pool = [list(p) for p in itertools.combinations(line_ids, 2)]

    sampled = random.sample(pool, min(NUM_FAULTS, len(pool)))
    conn = 0
    unsafe = 0
    coll = 0
    sheds = []
    trips = []
    stops = 0
    mitigs = 0
    dc_appr = 0
    dc_false = 0
    dc_coll = 0

    for fault in tqdm(sampled, desc=f"{case_name} {mode} @ {scale:.2f}", leave=False):
        if count_unsupplied(net, fault) > 0:
            continue
        conn += 1

        base_res = simulate_ac_cascade(net, fault_lines=fault)
        if base_res.ac_safe:
            continue

        unsafe += 1
        if base_res.collapsed:
            coll += 1
        sheds.append(base_res.load_shed_pct)
        trips.append(base_res.tripped_lines)

        base_dc = run_dc_max_load(net, fault)
        remaining = [lid for lid in line_ids if lid not in fault]
        cands = random.sample(remaining, min(NUM_CANDS, len(remaining)))

        got_stop, got_mitig = False, False
        for c in cands:
            if count_unsupplied(net, fault + [c]) > 0:
                continue
            cand_res = simulate_ac_cascade(net, fault_lines=fault, switch_lines=[c])
            if cand_res.ac_safe:
                got_stop = True
            if is_mitigated(base_res, cand_res):
                got_mitig = True
            if base_dc > 100.0:
                cand_dc = run_dc_max_load(net, fault + [c])
                if cand_dc < 100.0:
                    dc_appr += 1
                    if not cand_res.ac_safe:
                        dc_false += 1
                    if cand_res.collapsed:
                        dc_coll += 1

        if got_stop:
            stops += 1
        if got_mitig:
            mitigs += 1

    avg_shed = float(np.mean(sheds)) if sheds else 0.0
    avg_trips = float(np.mean(trips)) if trips else 0.0
    dc_str = f"{100.0 * dc_false / dc_appr:.1f}% ({dc_false}/{dc_appr})" if dc_appr > 0 else "N/A"
    print(
        f"{case_name:18s} | {scale:5.2f} | {mode:3s} | {conn:4d} | {unsafe:6d} | {coll:4d} | "
        f"{avg_shed:6.1f}% | {avg_trips:5.2f} | {stops:4d} | {mitigs:5d} | {dc_str} [coll={dc_coll}]",
        flush=True,
    )


def main() -> None:
    header = (
        f"{'Grid':18s} | {'Scale':>5} | {'Mod':>3} | {'Conn':>4} | {'Unsafe':>6} | {'Coll':>4} | "
        f"{'AvgShed':>7} | {'Trips':>5} | {'Stop':>4} | {'Mitig':>5} | {'DC False-Safe (Coll)'}"
    )
    print("\n=== Unseen Test Grid N-2 & Stress Calibration (No Step-0 Islanding) ===", flush=True)
    print(header, flush=True)
    print("-" * (len(header) + 12), flush=True)
    for name, scale, mode in TESTS:
        run_one(name, scale, mode)


if __name__ == "__main__":
    main()
