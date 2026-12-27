"""
Unified head-to-head benchmark: Non-AI baselines (@1 & @3) vs. Neural models (@1, @3, Screen-Then-Verify)
with scenario-level Split Conformal calibration and bootstrap 95% confidence intervals.

Usage:
    python models/benchmark_all.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from joblib import Parallel, delayed
import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from data.generate_dataset import GRID_REGIMES, sample_healthy_operating_point
from models.conformal import (
    calibrate_coverage_threshold,
    calibrate_safety_threshold_scenario,
    compute_scenario_false_safe_rate,
    evaluate_conformal_filter,
)
from models.train_eval import build_model, predict_graphs
from sim.baselines import rank_dc_screening, rank_lodf_heuristic
from sim.cascade import simulate_ac_cascade


def paired_bootstrap_and_mcnemar(a: list[int], b: list[int], n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired bootstrap 95% CI on (a - b) in percentage points + exact McNemar two-sided p-value."""
    from math import comb
    arr_a = np.asarray(a, dtype=np.int64)
    arr_b = np.asarray(b, dtype=np.int64)
    diff = (arr_a - arr_b).astype(np.float64) * 100.0
    rng = np.random.default_rng(seed)
    boot_means = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    n01 = int(((arr_a == 0) & (arr_b == 1)).sum())
    n10 = int(((arr_a == 1) & (arr_b == 0)).sum())
    m = n01 + n10
    if m == 0:
        p_val = 1.0
    else:
        k = min(n01, n10)
        p_val = min(1.0, 2.0 * sum(comb(m, i) for i in range(k + 1)) * (0.5 ** m))
    return {
        "diff_pp": round(float(diff.mean()), 2),
        "ci95_pp": [round(float(np.percentile(boot_means, 2.5)), 2), round(float(np.percentile(boot_means, 97.5)), 2)],
        "mcnemar_p": round(float(p_val), 6),
        "n_discordant": [n10, n01],
    }


def bootstrap_ci(binary_outcomes: list[int], n_boot: int = 1000, seed: int = 42) -> list[float]:
    """Return [low_pct, high_pct] 95% bootstrap confidence interval for a 0/1 indicator list."""
    arr = np.asarray(binary_outcomes, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1) * 100.0
    return [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]


def eval_non_ai_baselines(case_name: str, samples: list[dict], seed: int = 42) -> dict[str, dict]:
    """Evaluate No-Action, Random, DC-Screening (@1/@3), LODF (@1/@3), and AC-Oracle."""
    regime = GRID_REGIMES[case_name]
    n = max(len(samples), 1)

    no_act_coll = [int(s["base_collapsed"]) for s in samples]

    # Random (5 seeds)
    rng_rand = np.random.default_rng(seed)
    rand_coll, rand_mitig, rand_safe = [], [], []
    for _ in range(5):
        c_cnt, m_cnt, s_cnt = 0, 0, 0
        for s in samples:
            mask = s["eval_mask"].numpy()
            idx = np.where(mask)[0]
            if len(idx) == 0:
                c_cnt += int(s["base_collapsed"])
                continue
            pick = int(rng_rand.choice(idx))
            c_cnt += int(s["y_no_collapse"][pick].item() < 0.5)
            m_cnt += int(s["y_mitigated"][pick].item() >= 0.5)
            s_cnt += int(s["y_ac_safe"][pick].item() >= 0.5)
        rand_coll.append(100.0 * c_cnt / n)
        rand_mitig.append(100.0 * m_cnt / n)
        rand_safe.append(100.0 * s_cnt / n)

    # AC-Oracle
    oracle_coll, oracle_mitig, oracle_safe = [], [], []
    for s in samples:
        mask = s["eval_mask"].numpy()
        y_nc = s["y_no_collapse"].numpy()[mask]
        y_m = s["y_mitigated"].numpy()[mask]
        y_s = s["y_ac_safe"].numpy()[mask]
        if len(y_nc) == 0:
            oracle_coll.append(int(s["base_collapsed"]))
            oracle_mitig.append(0)
            oracle_safe.append(0)
            continue
        best_score = y_s * 4.0 + y_m * 2.0 + y_nc
        best_i = int(np.argmax(best_score))
        oracle_coll.append(int(y_nc[best_i] < 0.5))
        oracle_mitig.append(int(y_m[best_i] >= 0.5))
        oracle_safe.append(int(y_s[best_i] >= 0.5))

    # DC-Screening (@1, @3, Ver@3) & LODF (@1, @3, Ver@3)
    dc_coll, dc_mitig1, dc_mitig3, dc_safe1, dc_ver_coll, dc_ver_mitig = [], [], [], [], [], []
    lodf_coll, lodf_mitig1, lodf_mitig3, lodf_safe1, lodf_ver_coll, lodf_ver_mitig = [], [], [], [], [], []
    dc_times, lodf_times, single_ac_times = [], [], []

    def _verify_top3(s: dict, ranked_lids: list[int], lid_to_node: dict[int, int]) -> tuple[int, int]:
        sel = [lid_to_node[l] for l in ranked_lids[:3]]
        safe = [idx for idx in sel if s["y_no_collapse"][idx].item() >= 0.5]
        if not safe:
            return int(s["base_collapsed"]), 0
        best_i = max(safe, key=lambda idx: (s["y_ac_safe"][idx].item(), s["y_mitigated"][idx].item(), s["y_no_collapse"][idx].item()))
        return int(s["y_no_collapse"][best_i].item() < 0.5), int(s["y_mitigated"][best_i].item() >= 0.5)

    def _eval_one_baseline_scenario(idx_s: int, s: dict):
        rng_s = np.random.default_rng(int(s["scenario_seed"]))
        net, _ = sample_healthy_operating_point(
            case_name, regime["scale_range"], regime["jitter"], rng_s
        )
        mask = s["eval_mask"].numpy()
        line_ids = s["line_ids"].numpy()
        cand_lids = [int(lid) for lid in line_ids[mask]]
        lid_to_node = {int(line_ids[i]): i for i in np.where(mask)[0]}
        fault = list(s["fault_lines"])
        bc = int(s["base_collapsed"])

        if net is None or not cand_lids:
            return (bc, 0, 0, 0, 0.0, bc, 0), (bc, 0, 0, 0, 0.0, bc, 0), None

        t0 = time.perf_counter()
        dc_ranked = [lid for lid in rank_dc_screening(net, fault, cand_lids) if lid in lid_to_node]
        dc_dt = (time.perf_counter() - t0) * 1000.0
        if dc_ranked:
            n0 = lid_to_node[dc_ranked[0]]
            d_vc, d_vm = _verify_top3(s, dc_ranked, lid_to_node)
            dc_res = (
                int(s["y_no_collapse"][n0].item() < 0.5),
                int(s["y_mitigated"][n0].item() >= 0.5),
                int(any(s["y_mitigated"][lid_to_node[l]].item() >= 0.5 for l in dc_ranked[:3])),
                int(s["y_ac_safe"][n0].item() >= 0.5),
                dc_dt, d_vc, d_vm,
            )
        else:
            dc_res = (bc, 0, 0, 0, dc_dt, bc, 0)

        t0 = time.perf_counter()
        lodf_ranked = [lid for lid in rank_lodf_heuristic(net, fault, cand_lids) if lid in lid_to_node]
        lodf_dt = (time.perf_counter() - t0) * 1000.0
        if lodf_ranked:
            n0 = lid_to_node[lodf_ranked[0]]
            l_vc, l_vm = _verify_top3(s, lodf_ranked, lid_to_node)
            lodf_res = (
                int(s["y_no_collapse"][n0].item() < 0.5),
                int(s["y_mitigated"][n0].item() >= 0.5),
                int(any(s["y_mitigated"][lid_to_node[l]].item() >= 0.5 for l in lodf_ranked[:3])),
                int(s["y_ac_safe"][n0].item() >= 0.5),
                lodf_dt, l_vc, l_vm,
            )
        else:
            lodf_res = (bc, 0, 0, 0, lodf_dt, bc, 0)

        ac_dt = None
        if idx_s < 3:
            t0 = time.perf_counter()
            for cid in cand_lids[:3]:
                simulate_ac_cascade(net, fault_lines=fault, switch_lines=[cid])
            ac_dt = ((time.perf_counter() - t0) * 1000.0) / max(len(cand_lids[:3]), 1)

        return dc_res, lodf_res, ac_dt

    par_out = Parallel(n_jobs=-1)(
        delayed(_eval_one_baseline_scenario)(idx_s, s) for idx_s, s in enumerate(samples)
    )
    for dc_res, lodf_res, ac_dt in par_out:
        dc_coll.append(dc_res[0]); dc_mitig1.append(dc_res[1]); dc_mitig3.append(dc_res[2]); dc_safe1.append(dc_res[3]); dc_times.append(dc_res[4]); dc_ver_coll.append(dc_res[5]); dc_ver_mitig.append(dc_res[6])
        lodf_coll.append(lodf_res[0]); lodf_mitig1.append(lodf_res[1]); lodf_mitig3.append(lodf_res[2]); lodf_safe1.append(lodf_res[3]); lodf_times.append(lodf_res[4]); lodf_ver_coll.append(lodf_res[5]); lodf_ver_mitig.append(lodf_res[6])
        if ac_dt is not None:
            single_ac_times.append(ac_dt)

    per_ac_ms = float(np.mean(single_ac_times)) if single_ac_times else 300.0
    avg_cands = float(np.mean([int(s["eval_mask"].sum()) for s in samples]))

    return {
        "No-Action": {
            "coll_pct": 100.0 * float(np.mean(no_act_coll)),
            "coll_ci95": bootstrap_ci(no_act_coll),
            "mitig1_pct": 0.0,
            "mitig3_pct": 0.0,
            "ac_safe_pct": 0.0,
            "latency_ms": 0.0,
        },
        "Random": {
            "coll_pct": float(np.mean(rand_coll)),
            "mitig1_pct": float(np.mean(rand_mitig)),
            "mitig3_pct": float(np.mean(rand_mitig)),
            "ac_safe_pct": float(np.mean(rand_safe)),
            "latency_ms": 0.0,
        },
        "DC-Screening": {
            "coll_pct": 100.0 * float(np.mean(dc_coll)),
            "coll_ci95": bootstrap_ci(dc_coll),
            "coll_vec": dc_coll,
            "mitig1_pct": 100.0 * float(np.mean(dc_mitig1)),
            "mitig1_ci95": bootstrap_ci(dc_mitig1),
            "mitig3_pct": 100.0 * float(np.mean(dc_mitig3)),
            "mitig3_ci95": bootstrap_ci(dc_mitig3),
            "mitig3_vec": dc_mitig3,
            "ver_coll_pct": 100.0 * float(np.mean(dc_ver_coll)),
            "ver_coll_vec": dc_ver_coll,
            "ver_mitig_pct": 100.0 * float(np.mean(dc_ver_mitig)),
            "ver_latency_ms": (float(np.mean(dc_times)) if dc_times else 0.0) + per_ac_ms,
            "ac_safe_pct": 100.0 * float(np.mean(dc_safe1)),
            "latency_ms": float(np.mean(dc_times)) if dc_times else 0.0,
        },
        "LODF": {
            "coll_pct": 100.0 * float(np.mean(lodf_coll)),
            "coll_ci95": bootstrap_ci(lodf_coll),
            "mitig1_pct": 100.0 * float(np.mean(lodf_mitig1)),
            "mitig1_ci95": bootstrap_ci(lodf_mitig1),
            "mitig3_pct": 100.0 * float(np.mean(lodf_mitig3)),
            "mitig3_ci95": bootstrap_ci(lodf_mitig3),
            "ver_coll_pct": 100.0 * float(np.mean(lodf_ver_coll)),
            "ver_mitig_pct": 100.0 * float(np.mean(lodf_ver_mitig)),
            "ver_latency_ms": (float(np.mean(lodf_times)) if lodf_times else 0.0) + per_ac_ms,
            "ac_safe_pct": 100.0 * float(np.mean(lodf_safe1)),
            "latency_ms": float(np.mean(lodf_times)) if lodf_times else 0.0,
        },
        "AC-Oracle": {
            "coll_pct": 100.0 * float(np.mean(oracle_coll)),
            "coll_ci95": bootstrap_ci(oracle_coll),
            "mitig1_pct": 100.0 * float(np.mean(oracle_mitig)),
            "mitig3_pct": 100.0 * float(np.mean(oracle_mitig)),
            "ac_safe_pct": 100.0 * float(np.mean(oracle_safe)),
            "latency_ms": per_ac_ms * avg_cands,
            "per_ac_ms": per_ac_ms,
        },
    }


def main() -> None:
    data_dir = PROJECT_DIR / "data" / "processed"
    ckpt_dir = PROJECT_DIR / "models" / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cal_raw = torch.load(data_dir / "cal.pt", weights_only=False)
    val_raw = torch.load(data_dir / "val.pt", weights_only=False)
    test_grids = [
        g for g in ["case89pegase", "case118", "case_illinois200", "case_illinois200_n1"]
        if (data_dir / f"test_{g}.pt").exists()
    ]
    test_data = {g: torch.load(data_dir / f"test_{g}.pt", weights_only=False) for g in test_grids}

    summary: dict[str, dict] = {"baselines": {}, "models": {}}

    # 1. Non-AI Baselines (@1 & @3)
    print("=== Non-AI Baselines (@1 & @3) ===", flush=True)
    for g in test_grids:
        res = eval_non_ai_baselines(g, test_data[g])
        summary["baselines"][g] = res
        print(f"\n[{g}] (N={len(test_data[g])})", flush=True)
        for bname, m in res.items():
            print(
                f"  {bname:14s} | Coll={m['coll_pct']:5.1f}% | Mitig@1={m['mitig1_pct']:5.1f}% | "
                f"Mitig@3={m['mitig3_pct']:5.1f}% | Latency={m['latency_ms']:7.1f} ms",
                flush=True,
            )

    # 2. Neural Models + Scenario-Level Conformal Alpha Sweep + Screen-Then-Verify
    specs = [
        ("lgat_layer", "lgat", "layer", False),
        ("lgat_graph", "lgat", "graph", False),
        ("gine_layer", "gine", "layer", False),
        ("gine_graph", "gine", "graph", False),
        ("gine_graph_dconly", "gine", "graph", True),
        ("lgat_layer_dconly", "lgat", "layer", True),
        ("gcn_layer", "gcn", "layer", False),
        ("mlp_layer", "mlp", "layer", False),
    ]
    alphas = [0.05, 0.10, 0.15, 0.20]

    print("\n=== Neural Models, Scenario-Level Conformal Sweep & Screen-Then-Verify ===", flush=True)
    for tag, mname, norm, dc_only in specs:
        seed_ckpts = [
            p for p in [ckpt_dir / f"{tag}.pt", ckpt_dir / f"{tag}_s43.pt", ckpt_dir / f"{tag}_s44.pt"]
            if p.exists()
        ]
        if not seed_ckpts:
            continue

        seed_runs = []
        for ckpt_path in seed_ckpts:
            model = build_model(mname, norm_type=norm).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

            cal_p_nc, cal_p_m = predict_graphs(model, cal_raw, device, dc_only=dc_only)
            p_m_flat = np.concatenate([p[g["eval_mask"].numpy()] for p, g in zip(cal_p_m, cal_raw)])
            y_m_flat = np.concatenate([g["y_mitigated"].numpy()[g["eval_mask"].numpy()] for g in cal_raw])

            sweep = {}
            for alpha in alphas:
                q_safe = calibrate_safety_threshold_scenario(cal_raw, cal_p_nc, alpha=alpha)
                q_cov = calibrate_coverage_threshold(p_m_flat, y_m_flat, alpha=alpha)
                grid_res = {}
                for g in test_grids:
                    t0 = time.perf_counter()
                    p_nc, p_m = predict_graphs(model, test_data[g], device, dc_only=dc_only)
                    lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_data[g]), 1)
                    ev = evaluate_conformal_filter(test_data[g], p_nc, p_m, q_safe=q_safe, top_k=3)
                    ev["latency_ms"] = round(lat_ms, 2)
                    # Parallel 3-core AC verification latency = neural_ms + 1 * per_ac_ms * (1 - abstain)
                    per_ac = summary["baselines"][g]["AC-Oracle"]["per_ac_ms"]
                    non_abst = 1.0 - (ev["conf_abstain_pct"] / 100.0)
                    ev["verified_latency_ms"] = round(lat_ms + per_ac * non_abst, 1)
                    ev["q_safe"] = round(q_safe, 4)
                    ev["q_cov"] = round(q_cov, 4)
                    grid_res[g] = ev
                sweep[str(alpha)] = grid_res
            seed_runs.append(sweep)

        agg_sweep: dict[str, dict] = {}
        for a in [str(x) for x in alphas]:
            agg_sweep[a] = {}
            for g in test_grids:
                keys = seed_runs[0][a][g].keys()
                agg_sweep[a][g] = {
                    k: round(float(np.mean([sr[a][g][k] for sr in seed_runs])), 4)
                    for k in keys
                }

        multi_seed = {"n_seeds": len(seed_runs)}
        metric_keys = [
            "raw_top1_coll_pct", "raw_top1_mitig_pct", "raw_topk_mitig_pct",
            "raw_ver_coll_pct", "raw_ver_mitig_pct",
            "conf_top1_coll_pct", "conf_top1_mitig_pct", "conf_topk_mitig_pct",
            "verified_coll_pct", "verified_mitig_pct", "verified_latency_ms",
            "scenario_fsr_pct", "conf_abstain_pct", "latency_ms",
        ]
        for g in test_grids:
            multi_seed[g] = {}
            for k in metric_keys:
                vals = [sr["0.1"][g][k] for sr in seed_runs]
                multi_seed[g][k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}

        summary["models"][tag] = {"alpha_sweep": agg_sweep, "multi_seed": multi_seed}
        print(f"\n[{tag}] (seeds={len(seed_runs)}, alpha=0.10, q_safe={agg_sweep['0.1'][test_grids[0]]['q_safe']:.4f})", flush=True)
        for g in test_grids:
            ev = agg_sweep["0.1"][g]
            print(
                f"  {g:18s} | Conf@1 Coll={ev['conf_top1_coll_pct']:5.1f}% Mitig@1={ev['conf_top1_mitig_pct']:5.1f}% "
                f"Mitig@3={ev['conf_topk_mitig_pct']:5.1f}% | VerColl={ev['verified_coll_pct']:5.1f}% "
                f"VerMitig={ev['verified_mitig_pct']:5.1f}% ({ev['verified_latency_ms']:6.1f} ms) | Abst={ev['conf_abstain_pct']:5.1f}%",
                flush=True,
            )

    # 3. Paired statistical comparison: gine_graph (seed 42) vs. DC-Screening at alpha=0.10
    if (ckpt_dir / "gine_graph.pt").exists():
        gine_m = build_model("gine", norm_type="graph").to(device)
        gine_m.load_state_dict(torch.load(ckpt_dir / "gine_graph.pt", map_location=device, weights_only=True))
        cal_p_nc, _ = predict_graphs(gine_m, cal_raw, device, dc_only=False)
        q_s = calibrate_safety_threshold_scenario(cal_raw, cal_p_nc, alpha=0.10)
        paired_stats = {}
        for g in test_grids:
            p_nc_l, p_m_l = predict_graphs(gine_m, test_data[g], device, dc_only=False)
            g_ver_coll, g_conf_m3 = [], []
            for s, p_nc, p_m in zip(test_data[g], p_nc_l, p_m_l):
                mask = s["eval_mask"].numpy()
                y_nc, y_m, y_s = s["y_no_collapse"].numpy()[mask], s["y_mitigated"].numpy()[mask], s["y_ac_safe"].numpy()[mask]
                order = np.argsort(-(p_m[mask] * p_nc[mask]))
                admitted = [idx for idx in order if p_nc[mask][idx] > q_s]
                if not admitted:
                    g_ver_coll.append(int(s["base_collapsed"]))
                    g_conf_m3.append(0)
                else:
                    sel = admitted[:3]
                    g_conf_m3.append(int((y_m[sel] >= 0.5).any()))
                    safe = [idx for idx in sel if y_nc[idx] >= 0.5]
                    g_ver_coll.append(int(s["base_collapsed"]) if not safe else 0)
            paired_stats[g] = {
                "ver_coll_vs_dc": paired_bootstrap_and_mcnemar(g_ver_coll, summary["baselines"][g]["DC-Screening"]["coll_vec"]),
                "ver_coll_vs_dc_ver3": paired_bootstrap_and_mcnemar(g_ver_coll, summary["baselines"][g]["DC-Screening"]["ver_coll_vec"]),
                "conf_m3_vs_dc": paired_bootstrap_and_mcnemar(g_conf_m3, summary["baselines"][g]["DC-Screening"]["mitig3_vec"]),
            }
        summary["paired_vs_dc"] = paired_stats
        val_p_nc, _ = predict_graphs(gine_m, val_raw, device, dc_only=False)
        val_fsr, val_n_u = compute_scenario_false_safe_rate(val_raw, val_p_nc, q_s)
        summary["in_dist_val_fsr"] = {"fsr_pct": round(val_fsr, 2), "n_unsafe_scenarios": val_n_u, "q_safe": round(q_s, 4)}
        for g in test_grids:
            summary["baselines"][g]["DC-Screening"].pop("coll_vec", None)
            summary["baselines"][g]["DC-Screening"].pop("ver_coll_vec", None)
            summary["baselines"][g]["DC-Screening"].pop("mitig3_vec", None)

    out_path = ckpt_dir / "benchmark_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved unified benchmark summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
