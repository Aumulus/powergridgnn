"""
Train Line-Graph GAT (and MLP / GCN / DC-only ablations), calibrate Split Conformal
Safety Filter on D_cal, and evaluate zero-shot on unseen larger grids.

Usage:
    python models/train_eval.py --model lgat --epochs 35
    python models/train_eval.py --model lgat --dc-only --epochs 35
    python models/train_eval.py --model gcn --epochs 35
    python models/train_eval.py --model mlp --epochs 35
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from data.line_graph import AC_ONLY_FEATURE_INDICES
from models.architectures import LineGraphGAT, LineGraphGCN, PerLineMLP
from models.conformal import calibrate_safety_threshold, evaluate_conformal_filter


def to_pyg_data(sample: dict, dc_only: bool = False) -> Data:
    x = sample["x"].clone()
    if dc_only:
        x[:, AC_ONLY_FEATURE_INDICES] = 0.0
    edge_attr = sample["edge_attr"].clone()
    if dc_only:
        edge_attr.zero_()
    return Data(
        x=x,
        edge_index=sample["edge_index"],
        edge_attr=edge_attr,
        eval_mask=sample["eval_mask"],
        y_no_collapse=sample["y_no_collapse"],
        y_mitigated=sample["y_mitigated"],
        y_delta_shed=sample["y_delta_shed"],
        y_v_margin=sample["y_v_margin"],
    )


def compute_loss(out: dict[str, torch.Tensor], batch: Data, pos_weight_mitig: float = 8.0) -> torch.Tensor:
    mask = batch.eval_mask
    if mask.sum() == 0:
        return torch.tensor(0.0, device=batch.x.device, requires_grad=True)

    loss_nc = F.binary_cross_entropy_with_logits(
        out["logit_no_collapse"][mask], batch.y_no_collapse[mask]
    )
    pw = torch.tensor(pos_weight_mitig, device=batch.x.device)
    loss_m = F.binary_cross_entropy_with_logits(
        out["logit_mitigated"][mask], batch.y_mitigated[mask], pos_weight=pw
    )
    loss_shed = F.smooth_l1_loss(out["pred_delta_shed"][mask], batch.y_delta_shed[mask])
    loss_vm = F.smooth_l1_loss(out["pred_v_margin"][mask], batch.y_v_margin[mask])
    return loss_nc + loss_m + 0.5 * loss_shed + 0.5 * loss_vm


@torch.no_grad()
def predict_graphs(model: nn.Module, raw_samples: list[dict], device: torch.device, dc_only: bool = False):
    model.eval()
    probs_nc, probs_m = [], []
    for s in raw_samples:
        d = to_pyg_data(s, dc_only=dc_only).to(device)
        batch_vec = torch.zeros(d.x.size(0), dtype=torch.long, device=device)
        out = model(d.x, d.edge_index, edge_attr=d.edge_attr, batch=batch_vec)
        probs_nc.append(torch.sigmoid(out["logit_no_collapse"]).cpu().numpy())
        probs_m.append(torch.sigmoid(out["logit_mitigated"]).cpu().numpy())
    return probs_nc, probs_m


def build_model(name: str, norm_type: str = "layer") -> nn.Module:
    if name == "lgat":
        return LineGraphGAT(in_dim=25, edge_dim=5, hidden_dim=128, num_layers=3, heads=4, norm_type=norm_type)
    if name == "gcn":
        return LineGraphGCN(in_dim=25, hidden_dim=128, num_layers=3)
    if name == "mlp":
        return PerLineMLP(in_dim=25, hidden_dim=128, num_layers=3)
    raise ValueError(f"Unknown model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lgat", "gcn", "mlp"], default="lgat")
    parser.add_argument("--norm", choices=["layer", "graph"], default="layer")
    parser.add_argument("--dc-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag-suffix", type=str, default="")
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_DIR / "data" / "processed"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    train_raw = torch.load(data_dir / "train.pt", weights_only=False)
    val_raw = torch.load(data_dir / "val.pt", weights_only=False)
    cal_raw = torch.load(data_dir / "cal.pt", weights_only=False)

    train_loader = DataLoader([to_pyg_data(s, args.dc_only) for s in train_raw], batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader([to_pyg_data(s, args.dc_only) for s in val_raw], batch_size=args.batch_size, shuffle=False)

    model = build_model(args.model, norm_type=args.norm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = float("inf")
    ckpt_dir = PROJECT_DIR / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}_{args.norm}{'_dconly' if args.dc_only else ''}{args.tag_suffix}"
    ckpt_path = ckpt_dir / f"{tag}.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            out = model(batch.x, batch.edge_index, edge_attr=batch.edge_attr, batch=batch.batch)
            loss = compute_loss(out, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
        sched.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                out = model(batch.x, batch.edge_index, edge_attr=batch.edge_attr, batch=batch.batch)
                va_loss += float(compute_loss(out, batch).item())
        va_loss /= max(len(val_loader), 1)
        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), ckpt_path)
        if epoch % 5 == 0 or epoch == 1:
            print(f"[{tag}] Epoch {epoch:02d}/{args.epochs} | train={tr_loss/max(len(train_loader),1):.4f} | val={va_loss:.4f}", flush=True)

    model.load_state_dict(torch.load(ckpt_path, weights_only=True))

    # Calibrate Split Conformal safety threshold on D_cal (30/39-bus)
    cal_p_nc, _ = predict_graphs(model, cal_raw, device, dc_only=args.dc_only)
    p_flat = np.concatenate([p[g["eval_mask"].numpy()] for p, g in zip(cal_p_nc, cal_raw)])
    y_flat = np.concatenate([g["y_no_collapse"].numpy()[g["eval_mask"].numpy()] for g in cal_raw])
    q_safe = calibrate_safety_threshold(p_flat, y_flat, alpha=args.alpha)
    print(f"\n[{tag}] Split Conformal q_safe (alpha={args.alpha:.2f}): {q_safe:.4f}", flush=True)

    # Zero-shot evaluation on unseen test grids
    results = {}
    for test_grid in ["case89pegase", "case118", "case_illinois200", "case_illinois200_n1"]:
        test_path = data_dir / f"test_{test_grid}.pt"
        if not test_path.exists():
            continue
        t_raw = torch.load(test_path, weights_only=False)
        p_nc, p_m = predict_graphs(model, t_raw, device, dc_only=args.dc_only)
        res = evaluate_conformal_filter(t_raw, p_nc, p_m, q_safe=q_safe, top_k=args.top_k)
        results[test_grid] = res
        print(
            f"  {test_grid:18s} | RawTop1 Coll={res['raw_top1_coll_pct']:5.1f}% Mitig@{args.top_k}={res['raw_topk_mitig_pct']:5.1f}% | "
            f"ConfTop1 Coll={res['conf_top1_coll_pct']:5.1f}% Mitig@{args.top_k}={res['conf_topk_mitig_pct']:5.1f}% | "
            f"Abstain={res['conf_abstain_pct']:5.1f}% | Shortlist={res['avg_shortlist_size']:.1f}",
            flush=True,
        )

    with open(ckpt_dir / f"{tag}_eval.json", "w", encoding="utf-8") as f:
        json.dump({"q_safe": q_safe, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
