"""
Unified head-to-head benchmark: Non-AI baselines vs. Neural models + Conformal Risk Control.

Evaluates on the exact same held-out scenarios in:
  - data/processed/test_case89pegase.pt
  - data/processed/test_case118.pt
  - data/processed/test_case_illinois200.pt

Baselines:
  - No-Action, Random (5 seeds), DC-Screening, LODF Heuristic, AC-Oracle
Neural models (from models/checkpoints/*.pt):
  - lgat_layer, lgat_graph, lgat_layer_dconly, gcn_layer, mlp_layer

Usage:
    python models/benchmark_all.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from data.generate_dataset import GRID_REGIMES, sample_healthy_operating_point
from models.conformal import calibrate_coverage_threshold, calibrate_safety_threshold, evaluate_conformal_filter
from models.train_eval import build_model, predict_graphs
from sim.baselines import pick_dc_screening, pick_lodf_heuristic
from sim.cascade import simulate_ac_cascade


def eval_non_ai_baselines(case_name: str, samples: list[dict], seed: int = 42) -> dict[str, dict]:
    """Evaluate No-Action, Random, DC-Screening, LODF, and AC-Oracle on saved test scenarios."""
    regime = GRID_REGIMES[case_name]
    n = max(len(samples), 1)

    # 1. No-Action
    no_act_coll = sum(1 for s in samples if s["base_collapsed"])

    # 2. Random (averaged over 5 seeds)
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

    # 3. AC-Oracle (ground-truth best switch in eval_mask; time 3 scenarios for ms/fault)
    oracle_coll, oracle_mitig, oracle_safe = 0, 0, 0
    for s in samples:
        mask = s["eval_mask"].numpy()
        y_nc = s["y_no_collapse"].numpy()[mask]
        y_m = s["y_mitigated"].numpy()[mask]
        y_s = s["y_ac_safe"].numpy()[mask]
        if len(y_nc) == 0:
            oracle_coll += int(s["base_collapsed"])
            continue
        # Oracle prefers ac_safe > mitigated > no_collapse
        best_score = y_s * 4.0 + y_m * 2.0 + y_nc
        best_i = int(np.argmax(best_score))
        oracle_coll += int(y_nc[best_i] < 0.5)
        oracle_mitig += int(y_m[best_i] >= 0.5)
        oracle_safe += int(y_s[best_i] >= 0.5)

    # 4. DC-Screening & LODF (reconstruct exact scenario net from scenario_seed)
    dc_coll, dc_mitig, dc_safe = 0, 0, 0
    lodf_coll, lodf_mitig, lodf_safe = 0, 0, 0
    dc_times, lodf_times, oracle_times = [], [], []

    for idx_s, s in enumerate(samples):
        rng_s = np.random.default_rng(int(s["scenario_seed"]))
        net, _ = sample_healthy_operating_point(
            case_name, regime["scale_range"], regime["jitter"], rng_s
        )
        mask = s["eval_mask"].numpy()
        line_ids = s["line_ids"].numpy()
        cand_lids = [int(lid) for lid in line_ids[mask]]
        lid_to_node = {int(line_ids[i]): i for i in np.where(mask)[0]}
        fault = list(s["fault_lines"])

        if net is None or not cand_lids:
            dc_coll += int(s["base_collapsed"])
            lodf_coll += int(s["base_collapsed"])
            continue

        # DC-Screening
        t0 = time.perf_counter()
        dc_lid = pick_dc_screening(net, fault, cand_lids)
        dc_times.append((time.perf_counter() - t0) * 1000.0)
        if dc_lid is not None and dc_lid in lid_to_node:
            ni = lid_to_node[dc_lid]
            dc_coll += int(s["y_no_collapse"][ni].item() < 0.5)
            dc_mitig += int(s["y_mitigated"][ni].item() >= 0.5)
            dc_safe += int(s["y_ac_safe"][ni].item() >= 0.5)
        else:
            dc_coll += int(s["base_collapsed"])

        # LODF Heuristic
        t0 = time.perf_counter()
        lodf_lid = pick_lodf_heuristic(net, fault, cand_lids)
        lodf_times.append((time.perf_counter() - t0) * 1000.0)
        if lodf_lid is not None and lodf_lid in lid_to_node:
            ni = lid_to_node[lodf_lid]
            lodf_coll += int(s["y_no_collapse"][ni].item() < 0.5)
            lodf_mitig += int(s["y_mitigated"][ni].item() >= 0.5)
            lodf_safe += int(s["y_ac_safe"][ni].item() >= 0.5)
        else:
            lodf_coll += int(s["base_collapsed"])

        # Estimate AC-Oracle latency on first 2 scenarios
        if idx_s < 2:
            t0 = time.perf_counter()
            for cid in cand_lids[:5]:
                simulate_ac_cascade(net, fault_lines=fault, switch_lines=[cid])
            per_cand_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(cand_lids[:5]), 1)
            oracle_times.append(per_cand_ms * len(cand_lids))

    return {
        "No-Action": {
            "coll_pct": 100.0 * no_act_coll / n,
            "mitig1_pct": 0.0,
            "ac_safe_pct": 0.0,
            "latency_ms": 0.0,
        },
        "Random": {
            "coll_pct": float(np.mean(rand_coll)),
            "mitig1_pct": float(np.mean(rand_mitig)),
            "ac_safe_pct": float(np.mean(rand_safe)),
            "latency_ms": 0.0,
        },
        "DC-Screening": {
            "coll_pct": 100.0 * dc_coll / n,
            "mitig1_pct": 100.0 * dc_mitig / n,
            "ac_safe_pct": 100.0 * dc_safe / n,
            "latency_ms": float(np.mean(dc_times)) if dc_times else 0.0,
        },
        "LODF": {
            "coll_pct": 100.0 * lodf_coll / n,
            "mitig1_pct": 100.0 * lodf_mitig / n,
            "ac_safe_pct": 100.0 * lodf_safe / n,
            "latency_ms": float(np.mean(lodf_times)) if lodf_times else 0.0,
        },
        "AC-Oracle": {
            "coll_pct": 100.0 * oracle_coll / n,
            "mitig1_pct": 100.0 * oracle_mitig / n,
            "ac_safe_pct": 100.0 * oracle_safe / n,
            "latency_ms": float(np.mean(oracle_times)) if oracle_times else 0.0,
        },
    }


def main() -> None:
    data_dir = PROJECT_DIR / "data" / "processed"
    ckpt_dir = PROJECT_DIR / "models" / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cal_raw = torch.load(data_dir / "cal.pt", weights_only=False)
    test_grids = [
        g for g in ["case89pegase", "case118", "case_illinois200", "case_illinois200_n1"]
        if (data_dir / f"test_{g}.pt").exists()
    ]
    test_data = {g: torch.load(data_dir / f"test_{g}.pt", weights_only=False) for g in test_grids}

    summary: dict[str, dict] = {"baselines": {}, "models": {}}

    # 1. Non-AI Baselines
    print("=== Non-AI Baselines ===", flush=True)
    for g in test_grids:
        res = eval_non_ai_baselines(g, test_data[g])
        summary["baselines"][g] = res
        print(f"\n[{g}]", flush=True)
        for bname, m in res.items():
            print(
                f"  {bname:14s} | Coll={m['coll_pct']:5.1f}% | Mitig@1={m['mitig1_pct']:5.1f}% | "
                f"AC-Safe={m['ac_safe_pct']:5.1f}% | Latency={m['latency_ms']:7.1f} ms",
                flush=True,
            )

    # 2. Neural Models + Conformal Alpha Sweep
    specs = [
        ("lgat_layer", "lgat", "layer", False),
        ("lgat_graph", "lgat", "graph", False),
        ("lgat_layer_dconly", "lgat", "layer", True),
        ("gcn_layer", "gcn", "layer", False),
        ("mlp_layer", "mlp", "layer", False),
    ]
    alphas = [0.05, 0.10, 0.15, 0.20]

    print("\n=== Neural Models & Conformal Risk-Coverage Sweep ===", flush=True)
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
            p_nc_flat = np.concatenate([p[g["eval_mask"].numpy()] for p, g in zip(cal_p_nc, cal_raw)])
            y_nc_flat = np.concatenate([g["y_no_collapse"].numpy()[g["eval_mask"].numpy()] for g in cal_raw])
            p_m_flat = np.concatenate([p[g["eval_mask"].numpy()] for p, g in zip(cal_p_m, cal_raw)])
            y_m_flat = np.concatenate([g["y_mitigated"].numpy()[g["eval_mask"].numpy()] for g in cal_raw])

            sweep = {}
            for alpha in alphas:
                q_safe = calibrate_safety_threshold(p_nc_flat, y_nc_flat, alpha=alpha)
                q_cov = calibrate_coverage_threshold(p_m_flat, y_m_flat, alpha=alpha)
                grid_res = {}
                for g in test_grids:
                    t0 = time.perf_counter()
                    p_nc, p_m = predict_graphs(model, test_data[g], device, dc_only=dc_only)
                    lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_data[g]), 1)
                    ev = evaluate_conformal_filter(test_data[g], p_nc, p_m, q_safe=q_safe, top_k=3)
                    ev["latency_ms"] = round(lat_ms, 2)
                    ev["q_safe"] = round(q_safe, 4)
                    ev["q_cov"] = round(q_cov, 4)
                    grid_res[g] = ev
                sweep[str(alpha)] = grid_res
            seed_runs.append(sweep)

        # Primary alpha_sweep = mean across seeds (preserving exact schema)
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
        for g in test_grids:
            multi_seed[g] = {}
            for k in ["raw_top1_coll_pct", "raw_topk_mitig_pct", "conf_top1_coll_pct", "conf_topk_mitig_pct", "conf_abstain_pct", "latency_ms"]:
                vals = [sr["0.1"][g][k] for sr in seed_runs]
                multi_seed[g][k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}

        model_entry = {"alpha_sweep": agg_sweep, "multi_seed": multi_seed}

        summary["models"][tag] = model_entry
        print(f"\n[{tag}] (alpha=0.10, q_safe={model_entry['alpha_sweep']['0.1']['case118']['q_safe']:.4f})", flush=True)
        for g in test_grids:
            ev = model_entry["alpha_sweep"]["0.1"][g]
            print(
                f"  {g:18s} | RawColl={ev['raw_top1_coll_pct']:5.1f}% RawMitig@3={ev['raw_topk_mitig_pct']:5.1f}% | "
                f"ConfColl={ev['conf_top1_coll_pct']:5.1f}% ConfMitig@3={ev['conf_topk_mitig_pct']:5.1f}% | "
                f"Abstain={ev['conf_abstain_pct']:5.1f}% | Latency={ev['latency_ms']:5.2f} ms",
                flush=True,
            )

    out_path = ckpt_dir / "benchmark_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved unified benchmark summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
