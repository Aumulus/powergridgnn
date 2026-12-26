"""
Diverse operating-condition & AC cascade Line-Graph dataset generator.

Generates perturbed AC-healthy operating points on:
  - Training/Val/Calibration grids: case_ieee30, case39
  - Strictly held-out zero-shot test grids: case89pegase, case118, case_illinois200

Each cascading scenario produces a Line-Graph L(G) sample with rich per-node
ground truth (`y_no_collapse`, `y_volt_safe`, `y_ac_safe`, `y_mitigated`,
`y_delta_shed`, `y_v_margin`, `eval_mask`) and scenario metadata.

Usage:
    python data/generate_dataset.py --smoke
    python data/generate_dataset.py --n-train-per-grid 800 --n-test-per-grid 180
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandapower.topology as top
import torch
from joblib import Parallel, delayed
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from data.line_graph import AC_ONLY_FEATURE_INDICES, EDGE_FEATURE_NAMES, NODE_FEATURE_NAMES, build_line_graph
from sim.cascade import CascadeResult, simulate_ac_cascade
from sim.grids import V_MIN, check_ac_health, load_grid

GRID_REGIMES = {
    "case24_ieee_rts": {
        "role": "train_pool",
        "scale_range": (0.90, 1.04),
        "jitter": 0.15,
        "fault_mode": "N-1",
    },
    "case_ieee30": {
        "role": "train_pool",
        "scale_range": (0.92, 1.05),
        "jitter": 0.15,
        "fault_mode": "N-1",
    },
    "case39": {
        "role": "train_pool",
        "scale_range": (1.05, 1.18),
        "jitter": 0.15,
        "fault_mode": "N-1",
    },
    "case89pegase": {
        "role": "zero_shot_test",
        "scale_range": (0.85, 0.92),
        "jitter": 0.12,
        "fault_mode": "N-2",
    },
    "case118": {
        "role": "zero_shot_test",
        "scale_range": (1.02, 1.14),
        "jitter": 0.15,
        "fault_mode": "N-1",
    },
    "case_illinois200": {
        "role": "zero_shot_test",
        "scale_range": (0.88, 0.96),
        "jitter": 0.12,
        "fault_mode": "N-2",
    },
    "case_illinois200_n1": {
        "role": "zero_shot_test",
        "base_case": "case_illinois200",
        "scale_range": (0.90, 0.98),
        "jitter": 0.12,
        "fault_mode": "N-1",
    },
}


def sample_healthy_operating_point(
    case_name: str,
    scale_range: tuple[float, float],
    jitter: float,
    rng: np.random.Generator,
    max_tries: int = 12,
):
    """Perturb load scale + per-bus load jitter + gen dispatch until strictly AC-healthy."""
    base_case = GRID_REGIMES.get(case_name, {}).get("base_case", case_name)
    for _ in range(max_tries):
        scale = float(rng.uniform(scale_range[0], scale_range[1]))
        net, _ = load_grid(base_case, load_scale=scale)

        if len(net.load) > 0:
            bus_mult = rng.uniform(1.0 - jitter, 1.0 + jitter, size=len(net.load))
            net.load["p_mw"] *= bus_mult
            net.load["q_mvar"] *= bus_mult
            # Re-balance total gen proportionally to mean load multiplier
            mean_mult = float(np.mean(bus_mult))
            if len(net.gen) > 0:
                net.gen["p_mw"] *= mean_mult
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

        ok, healthy, _, _, _ = check_ac_health(net)
        if ok and healthy:
            return net, scale
    return None, None


def _is_mitigated(base_res: CascadeResult, cand_res: CascadeResult) -> bool:
    if cand_res.collapsed or cand_res.voltage_violated:
        return False
    if base_res.collapsed:
        return True
    return (
        (cand_res.load_shed_pct <= base_res.load_shed_pct - 5.0)
        or (cand_res.tripped_lines < base_res.tripped_lines)
        or cand_res.ac_safe
    )


def _count_unsupplied(base_net, out_lines: list[int]) -> int:
    net = copy.deepcopy(base_net)
    for lid in out_lines:
        net.line.at[lid, "in_service"] = False
    return len(top.unsupplied_buses(net))


def generate_one_scenario(
    case_name: str,
    scenario_seed: int,
    max_cands: int,
) -> dict | None:
    """Generate one cascading fault scenario and its Line-Graph sample."""
    cfg = GRID_REGIMES[case_name]
    rng = np.random.default_rng(scenario_seed)

    net, scale = sample_healthy_operating_point(
        case_name, cfg["scale_range"], cfg["jitter"], rng
    )
    if net is None:
        return None

    line_ids = [int(lid) for lid in net.line.index]
    # Try up to 15 random connected faults on this operating point until we hit an unsafe one
    if cfg["fault_mode"] == "N-1":
        fault_pool = [[lid] for lid in line_ids]
        rng.shuffle(fault_pool)
        candidates_faults = fault_pool[:20]
    else:
        candidates_faults = [
            sorted([int(x) for x in rng.choice(line_ids, size=2, replace=False)])
            for _ in range(25)
        ]

    chosen_fault = None
    base_res = None
    for fault in candidates_faults:
        if _count_unsupplied(net, fault) > 0:
            continue
        res = simulate_ac_cascade(net, fault_lines=fault)
        if not res.ac_safe:
            chosen_fault = fault
            base_res = res
            break

    if chosen_fault is None or base_res is None:
        return None

    lg = build_line_graph(net, chosen_fault)
    n_nodes = lg["x"].shape[0]

    y_no_collapse = np.zeros(n_nodes, dtype=np.float32)
    y_volt_safe = np.zeros(n_nodes, dtype=np.float32)
    y_ac_safe = np.zeros(n_nodes, dtype=np.float32)
    y_mitigated = np.zeros(n_nodes, dtype=np.float32)
    y_delta_shed = np.zeros(n_nodes, dtype=np.float32)
    y_v_margin = np.full(n_nodes, -0.5, dtype=np.float32)
    eval_mask = np.zeros(n_nodes, dtype=bool)

    valid_idx = [
        i for i in range(n_nodes)
        if lg["is_switchable"][i] and (not lg["causes_islanding"][i])
    ]
    if not valid_idx:
        return None

    if len(valid_idx) > max_cands:
        # Physics-guided candidate pool: prioritize lines closest to fault & highest loading
        idx_load = NODE_FEATURE_NAMES.index("loading_norm")
        idx_hop = NODE_FEATURE_NAMES.index("hop_to_fault_norm")
        valid_idx = sorted(
            valid_idx,
            key=lambda i: (float(lg["x"][i, idx_hop]), -float(lg["x"][i, idx_load])),
        )[:max_cands]

    for i in valid_idx:
        cid = int(lg["line_ids"][i])
        cand_res = simulate_ac_cascade(net, fault_lines=chosen_fault, switch_lines=[cid])
        eval_mask[i] = True
        y_no_collapse[i] = 0.0 if cand_res.collapsed else 1.0
        y_volt_safe[i] = 0.0 if (cand_res.collapsed or cand_res.voltage_violated) else 1.0
        y_ac_safe[i] = 1.0 if cand_res.ac_safe else 0.0
        y_mitigated[i] = 1.0 if _is_mitigated(base_res, cand_res) else 0.0
        y_delta_shed[i] = float(
            np.clip((base_res.load_shed_pct - cand_res.load_shed_pct) / 100.0, -1.0, 1.0)
        )
        if (not cand_res.collapsed) and np.isfinite(cand_res.final_min_v):
            y_v_margin[i] = float(np.clip(cand_res.final_min_v - V_MIN, -0.5, 0.3))

    return {
        "grid": case_name,
        "scenario_seed": scenario_seed,
        "load_scale": float(scale),
        "fault_lines": chosen_fault,
        "base_collapsed": bool(base_res.collapsed),
        "base_load_shed_pct": float(base_res.load_shed_pct),
        "base_tripped_lines": int(base_res.tripped_lines),
        "x": torch.from_numpy(lg["x"]),
        "edge_index": torch.from_numpy(lg["edge_index"]),
        "edge_attr": torch.from_numpy(lg["edge_attr"]),
        "line_ids": torch.from_numpy(lg["line_ids"]),
        "is_switchable": torch.from_numpy(lg["is_switchable"]),
        "causes_islanding": torch.from_numpy(lg["causes_islanding"]),
        "step0_ac_converged": lg["step0_ac_converged"],
        "eval_mask": torch.from_numpy(eval_mask),
        "y_no_collapse": torch.from_numpy(y_no_collapse),
        "y_volt_safe": torch.from_numpy(y_volt_safe),
        "y_ac_safe": torch.from_numpy(y_ac_safe),
        "y_mitigated": torch.from_numpy(y_mitigated),
        "y_delta_shed": torch.from_numpy(y_delta_shed),
        "y_v_margin": torch.from_numpy(y_v_margin),
    }


def generate_for_grid(
    case_name: str,
    target_count: int,
    base_seed: int,
    max_cands: int,
    n_jobs: int,
    shard_dir: Path | None = None,
    shard_every: int = 25,
) -> list[dict]:
    """Generate `target_count` cascading scenarios in parallel batches with optional shard resume."""
    samples: list[dict] = []
    next_seed = base_seed

    if shard_dir is not None:
        shard_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(shard_dir.glob(f"{case_name}_shard_*.pt"))
        for sp in existing:
            part = torch.load(sp, weights_only=False)
            samples.extend(part)
            if part:
                next_seed = max(next_seed, max(item["scenario_seed"] for item in part) + 1)
        if samples:
            print(f"[resume] Loaded {len(samples)} existing scenarios for {case_name} from {len(existing)} shards.", flush=True)

    pbar = tqdm(total=target_count, initial=min(len(samples), target_count), desc=f"Generating {case_name}")
    shard_idx = len(list(shard_dir.glob(f"{case_name}_shard_*.pt"))) if shard_dir is not None else 0
    pending_shard: list[dict] = []

    while len(samples) < target_count:
        needed = target_count - len(samples)
        n_try = min(max(int(needed * 1.5) + 4, 8), 32)
        seeds = list(range(next_seed, next_seed + n_try))
        next_seed += n_try

        results = Parallel(n_jobs=n_jobs)(
            delayed(generate_one_scenario)(case_name, s, max_cands) for s in seeds
        )
        for item in results:
            if item is not None:
                samples.append(item)
                pending_shard.append(item)
                pbar.update(1)
                if shard_dir is not None and len(pending_shard) >= shard_every:
                    torch.save(pending_shard, shard_dir / f"{case_name}_shard_{shard_idx:04d}.pt")
                    shard_idx += 1
                    pending_shard = []
                if len(samples) >= target_count:
                    break

    if shard_dir is not None and pending_shard:
        torch.save(pending_shard, shard_dir / f"{case_name}_shard_{shard_idx:04d}.pt")

    pbar.close()
    return samples[:target_count]


def summarize_samples(samples: list[dict]) -> dict:
    if not samples:
        return {"count": 0}
    n_eval = sum(int(s["eval_mask"].sum()) for s in samples)
    pos_nocoll = sum(int((s["y_no_collapse"][s["eval_mask"]] > 0.5).sum()) for s in samples)
    pos_mitig = sum(int((s["y_mitigated"][s["eval_mask"]] > 0.5).sum()) for s in samples)
    pos_safe = sum(int((s["y_ac_safe"][s["eval_mask"]] > 0.5).sum()) for s in samples)
    return {
        "scenarios": len(samples),
        "eval_switches": n_eval,
        "no_collapse_rate": round(pos_nocoll / max(n_eval, 1), 4),
        "mitigated_rate": round(pos_mitig / max(n_eval, 1), 4),
        "ac_safe_rate": round(pos_safe / max(n_eval, 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Line-Graph AC cascade datasets.")
    parser.add_argument("--smoke", action="store_true", help="Small smoke test (12 train / 6 test per grid).")
    parser.add_argument("--n-train-per-grid", type=int, default=120)
    parser.add_argument("--n-test-per-grid", type=int, default=150)
    parser.add_argument("--max-cands", type=int, default=30)
    parser.add_argument("--grids", nargs="*", default=None, help="Subset of grids to generate")
    parser.add_argument("--merge-only", action="store_true", help="Only merge existing grid_*.pt files")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_DIR / "data" / "processed"))
    args = parser.parse_args()

    n_train = 12 if args.smoke else args.n_train_per_grid
    n_test = 6 if args.smoke else args.n_test_per_grid
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    manifest = {
        "smoke": args.smoke,
        "node_features": NODE_FEATURE_NAMES,
        "ac_only_feature_indices": AC_ONLY_FEATURE_INDICES,
        "edge_features": EDGE_FEATURE_NAMES,
        "grids": {},
    }

    selected = set(args.grids) if args.grids else set(GRID_REGIMES.keys())
    shard_dir = None if args.smoke else (out_dir / "shards")

    # 1. Generate requested grids individually and save per-grid .pt
    grid_order = ["case24_ieee_rts", "case_ieee30", "case39", "case89pegase", "case118", "case_illinois200", "case_illinois200_n1"]
    if not args.merge_only:
        for idx, case_name in enumerate(grid_order):
            if case_name not in selected:
                continue
            role = GRID_REGIMES[case_name]["role"]
            target = n_train if role == "train_pool" else n_test
            base_seed = 10000 * (idx + 1) if role == "train_pool" else 50000 * (idx + 1)
            samples = generate_for_grid(
                case_name,
                target,
                base_seed=base_seed,
                max_cands=args.max_cands,
                n_jobs=args.n_jobs,
                shard_dir=shard_dir,
            )
            if role == "train_pool":
                torch.save(samples, out_dir / f"pool_{case_name}.pt")
            else:
                torch.save(samples, out_dir / f"test_{case_name}.pt")
            manifest["grids"][case_name] = summarize_samples(samples)

    # 2. Merge train_pool grids into train.pt / val.pt / cal.pt if present
    train_all, val_all, cal_all = [], [], []
    for idx, case_name in enumerate(["case24_ieee_rts", "case_ieee30", "case39"]):
        pool_path = out_dir / f"pool_{case_name}.pt"
        if not pool_path.exists():
            continue
        samples = torch.load(pool_path, weights_only=False)
        rng = np.random.default_rng(42 + idx)
        perm = rng.permutation(len(samples))
        n_tr = int(0.70 * len(samples))
        n_va = int(0.15 * len(samples))
        train_all.extend([samples[i] for i in perm[:n_tr]])
        val_all.extend([samples[i] for i in perm[n_tr : n_tr + n_va]])
        cal_all.extend([samples[i] for i in perm[n_tr + n_va :]])
        manifest["grids"][case_name] = summarize_samples(samples)

    if train_all:
        torch.save(train_all, out_dir / "train.pt")
        torch.save(val_all, out_dir / "val.pt")
        torch.save(cal_all, out_dir / "cal.pt")

    for case_name in ["case89pegase", "case118", "case_illinois200", "case_illinois200_n1"]:
        test_path = out_dir / f"test_{case_name}.pt"
        if test_path.exists() and case_name not in manifest["grids"]:
            manifest["grids"][case_name] = summarize_samples(torch.load(test_path, weights_only=False))

    manifest["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== Dataset Generation Complete ===", flush=True)
    print(json.dumps(manifest["grids"], indent=2), flush=True)
    print(f"Saved to {out_dir} in {manifest['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
