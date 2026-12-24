"""
Formal non-AI baselines for AC cascading-blackout defensive line switching.

Baselines evaluated under strict Step-0 connectivity (`count_unsupplied == 0`):
  1. No-Action           : Do nothing after the initial fault.
  2. Random              : Pick a random connected non-fault switch.
  3. DC-Screening        : Run `rundcpp` over all connected switches; pick lowest DC max loading.
  4. LODF Heuristic      : Compute analytical PTDF/LODF matrix from post-fault DC B-bus;
                           rank switches by predicted flow relief on the bottleneck line.
  5. Exhaustive AC Oracle: Simulate every connected switch in full AC; pick the best outcome.

Reports safety, blackout mitigation, and wall-clock latency (ms/fault).
"""

from __future__ import annotations

import copy
import itertools
import random
import time
from dataclasses import dataclass
import numpy as np
import pandapower as pp
import pandapower.topology as top
from scipy.sparse.linalg import spsolve
from tqdm import tqdm

try:
    from sim.cascade import CascadeResult, run_dc_max_load, simulate_ac_cascade
    from sim.grids import DEFAULT_SCALES, load_grid
except ModuleNotFoundError:
    from cascade import CascadeResult, run_dc_max_load, simulate_ac_cascade
    from grids import DEFAULT_SCALES, load_grid


@dataclass
class FaultEval:
    collapsed: bool
    voltage_violated: bool
    ac_safe: bool
    mitigated: bool
    load_shed_pct: float
    tripped_lines: int
    latency_ms: float


def count_unsupplied(base_net, out_lines: list[int]) -> int:
    net = copy.deepcopy(base_net)
    for lid in out_lines:
        net.line.at[lid, "in_service"] = False
    return len(top.unsupplied_buses(net))


def get_connected_candidates(base_net, fault_lines: list[int]) -> list[int]:
    """Return all in-service lines (excluding fault_lines) that do not island any bus."""
    line_ids = [int(lid) for lid in base_net.line.index if lid not in fault_lines]
    valid = []
    for c in line_ids:
        if count_unsupplied(base_net, fault_lines + [c]) == 0:
            valid.append(c)
    return valid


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


def score_cascade_result(res: CascadeResult) -> tuple:
    """Lower is better: (collapsed, voltage_violated, load_shed_pct, tripped_lines, final_max_load)."""
    return (
        int(res.collapsed),
        int(res.voltage_violated),
        round(res.load_shed_pct, 4),
        res.tripped_lines,
        res.final_max_load if np.isfinite(res.final_max_load) else 1e9,
    )


def pick_dc_screening(base_net, fault_lines: list[int], cands: list[int]) -> int | None:
    best_c, best_load = None, np.inf
    for c in cands:
        dc_load = run_dc_max_load(base_net, fault_lines + [c])
        if dc_load < best_load:
            best_load = dc_load
            best_c = c
    return best_c


def pick_lodf_heuristic(base_net, fault_lines: list[int], cands: list[int]) -> int | None:
    """
    Analytical DC Line Outage Distribution Factor (LODF) heuristic:
    1. Run post-fault DC power flow to identify the bottleneck line `m` and its flow `f_m`.
    2. Using the DC susceptance matrix Bbus, compute the sensitivity of line `m` flow
       to opening each candidate line `c`:
           LODF_{m, c} = (b_m * a_m^T B^{-1} a_c) / (1 - b_c * a_c^T B^{-1} a_c)
       Predicted post-switch flow on `m` is `f_m + LODF_{m, c} * f_c`.
    3. Pick candidate `c` that minimizes `|f_m + LODF_{m, c} * f_c| / f_m_max`.
    """
    net = copy.deepcopy(base_net)
    for lid in fault_lines:
        net.line.at[lid, "in_service"] = False
    try:
        pp.rundcpp(net)
    except Exception:
        return cands[0] if cands else None

    active_mask = net.line["in_service"]
    loadings = net.res_line.loc[active_mask, "loading_percent"].dropna()
    if loadings.empty:
        return cands[0] if cands else None

    bottleneck_lid = int(loadings.idxmax())

    # Build DC susceptance matrix from pandapower internal _ppc
    ppc = net._ppc
    if ppc is None or "internal" not in ppc:
        return cands[0] if cands else None

    try:
        from pandapower.pypower.makeBdc import makeBdc

        baseMVA = ppc["baseMVA"]
        bus = ppc["internal"]["bus"]
        branch = ppc["internal"]["branch"]
        slack_idx = int(np.where(bus[:, 1] == 3)[0][0])  # REF bus
        Bbus, Bf, _, _ = makeBdc(baseMVA, bus, branch)

        # Solve reduced Bbus (drop slack row/col) for PTDF of bottleneck branch
        n_bus = Bbus.shape[0]
        keep = [i for i in range(n_bus) if i != slack_idx]
        B_red = Bbus[keep, :][:, keep].tocsc()

        # Map pandapower line index -> internal branch row
        line_lookup = net._pd2ppc_lookups["branch"]["line"]
        m_row = int(line_lookup[bottleneck_lid])
        f_m = float(net.res_line.at[bottleneck_lid, "p_from_mw"])

        # Solve B_red^T x = Bf_m_red^T -> PTDF row for bottleneck line m
        bf_m_full = Bf[m_row, :].toarray().ravel()
        x_red = spsolve(B_red.T, bf_m_full[keep])
        ptdf_m = np.zeros(n_bus)
        ptdf_m[keep] = x_red

        # Also solve for diagonal PTDFs of candidate lines
        best_c, best_score = None, np.inf
        for c in cands:
            c_row = int(line_lookup[c])
            f_bus = int(branch[c_row, 0].real)
            t_bus = int(branch[c_row, 1].real)
            x_pu = float(branch[c_row, 3].real)
            if abs(x_pu) < 1e-9:
                continue
            b_c = 1.0 / x_pu

            # PTDF_{c, c}: flow change on c per unit injection at (f_bus - t_bus)
            rhs = np.zeros(n_bus)
            rhs[f_bus] += 1.0
            rhs[t_bus] -= 1.0
            theta_red = spsolve(B_red, rhs[keep])
            theta = np.zeros(n_bus)
            theta[keep] = theta_red
            ptdf_cc = b_c * (theta[f_bus] - theta[t_bus])
            denom = 1.0 - ptdf_cc
            if abs(denom) < 1e-3:
                continue  # Opening c would island or nearly split the DC graph

            ptdf_mc = ptdf_m[f_bus] - ptdf_m[t_bus]
            lodf_mc = ptdf_mc / denom
            f_c = float(net.res_line.at[c, "p_from_mw"])
            pred_f_m = abs(f_m + lodf_mc * f_c)
            if pred_f_m < best_score:
                best_score = pred_f_m
                best_c = c

        return best_c if best_c is not None else (cands[0] if cands else None)
    except Exception:
        return cands[0] if cands else None


def evaluate_policy(
    base_net,
    faults: list[list[int]],
    policy_name: str,
    rng: random.Random,
    max_cands: int = 45,
) -> dict:
    evals: list[FaultEval] = []

    for fault in tqdm(faults, desc=policy_name, leave=False):
        base_res = simulate_ac_cascade(base_net, fault_lines=fault)
        if base_res.ac_safe:
            continue

        if policy_name == "No-Action":
            t0 = time.perf_counter()
            res = base_res
            dt_ms = (time.perf_counter() - t0) * 1000.0
            evals.append(
                FaultEval(
                    res.collapsed,
                    res.voltage_violated,
                    res.ac_safe,
                    False,
                    res.load_shed_pct,
                    res.tripped_lines,
                    dt_ms,
                )
            )
            continue

        t0 = time.perf_counter()
        cands = get_connected_candidates(base_net, fault)
        if len(cands) > max_cands:
            cands = rng.sample(cands, max_cands)

        if not cands:
            res = base_res
        elif policy_name == "Random":
            chosen = rng.choice(cands)
            res = simulate_ac_cascade(base_net, fault_lines=fault, switch_lines=[chosen])
        elif policy_name == "DC-Screening":
            chosen = pick_dc_screening(base_net, fault, cands)
            res = (
                simulate_ac_cascade(base_net, fault_lines=fault, switch_lines=[chosen])
                if chosen is not None
                else base_res
            )
        elif policy_name == "LODF":
            chosen = pick_lodf_heuristic(base_net, fault, cands)
            res = (
                simulate_ac_cascade(base_net, fault_lines=fault, switch_lines=[chosen])
                if chosen is not None
                else base_res
            )
        elif policy_name == "AC-Oracle":
            best_res = base_res
            for c in cands:
                cand_res = simulate_ac_cascade(base_net, fault_lines=fault, switch_lines=[c])
                if score_cascade_result(cand_res) < score_cascade_result(best_res):
                    best_res = cand_res
            res = best_res
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        dt_ms = (time.perf_counter() - t0) * 1000.0
        evals.append(
            FaultEval(
                res.collapsed,
                res.voltage_violated,
                res.ac_safe,
                is_mitigated(base_res, res),
                res.load_shed_pct,
                res.tripped_lines,
                dt_ms,
            )
        )

    n = max(len(evals), 1)
    return {
        "policy": policy_name,
        "n_faults": len(evals),
        "collapse_pct": 100.0 * sum(e.collapsed for e in evals) / n,
        "volt_viol_pct": 100.0 * sum(e.voltage_violated for e in evals) / n,
        "ac_safe_pct": 100.0 * sum(e.ac_safe for e in evals) / n,
        "mitig_pct": 100.0 * sum(e.mitigated for e in evals) / n,
        "avg_shed_pct": float(np.mean([e.load_shed_pct for e in evals])) if evals else 0.0,
        "avg_trips": float(np.mean([e.tripped_lines for e in evals])) if evals else 0.0,
        "ms_per_fault": float(np.mean([e.latency_ms for e in evals])) if evals else 0.0,
    }


def benchmark_grid(case_name: str, scale: float, mode: str = "N-1", max_faults: int = 35, seed: int = 42) -> None:
    rng = random.Random(seed)
    net, _ = load_grid(case_name, load_scale=scale)
    line_ids = list(net.line.index)
    if mode == "N-1":
        pool = [[lid] for lid in line_ids]
    else:
        pool = [list(p) for p in itertools.combinations(line_ids, 2)]

    rng.shuffle(pool)
    faults = []
    for f in pool:
        if count_unsupplied(net, f) == 0:
            faults.append(f)
        if len(faults) >= max_faults:
            break

    print(f"\n=== Baselines: {case_name} @ {scale:.2f} ({mode}, {len(faults)} connected faults) ===", flush=True)
    header = (
        f"{'Policy':14s} | {'Unsafe':>6} | {'Coll%':>6} | {'VViol%':>6} | "
        f"{'Safe%':>6} | {'Mitig%':>6} | {'Shed%':>6} | {'Trips':>5} | {'Latency(ms)':>11}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for pol in ["No-Action", "Random", "DC-Screening", "LODF", "AC-Oracle"]:
        r = evaluate_policy(net, faults, pol, random.Random(seed))
        print(
            f"{r['policy']:14s} | {r['n_faults']:6d} | {r['collapse_pct']:5.1f}% | {r['volt_viol_pct']:5.1f}% | "
            f"{r['ac_safe_pct']:5.1f}% | {r['mitig_pct']:5.1f}% | {r['avg_shed_pct']:5.1f}% | "
            f"{r['avg_trips']:5.2f} | {r['ms_per_fault']:11.1f}",
            flush=True,
        )


if __name__ == "__main__":
    benchmark_grid("case_ieee30", DEFAULT_SCALES["case_ieee30"], mode="N-1", max_faults=35)
    benchmark_grid("case39", 1.15, mode="N-1", max_faults=35)
    benchmark_grid("case118", DEFAULT_SCALES["case118"], mode="N-1", max_faults=35)
