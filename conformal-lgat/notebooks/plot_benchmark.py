"""
Generate publication-ready figures and Markdown tables from benchmark_summary.json.

Outputs (under notebooks/figures/ and notebooks/benchmark_tables.md):
  1. risk_coverage_sweep.png   : Collapse % & Abstain % across conformal alpha in [0.05, 0.10, 0.15, 0.20]
  2. latency_vs_mitigation.png : Log-scale latency (ms/fault) vs. Mitigation % Pareto plot
  3. ac_vs_dc_ablation.png     : AC+Topo LGAT vs. DC-only LGAT ablation at alpha=0.10
  4. benchmark_tables.md       : Formatted Markdown summary tables

Usage:
    conformal-lgat\.venv\Scripts\python.exe conformal-lgat/notebooks/plot_benchmark.py
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
SUMMARY_PATH = PROJECT_DIR / "models" / "checkpoints" / "benchmark_summary.json"
FIG_DIR = Path(__file__).resolve().parent / "figures"
TABLE_PATH = Path(__file__).resolve().parent / "benchmark_tables.md"

GRIDS = ["case89pegase", "case118", "case_illinois200", "case_illinois200_n1"]
GRID_TITLES = {
    "case89pegase": "case89pegase (N-2)",
    "case118": "case118 (N-1)",
    "case_illinois200": "case_illinois200 (N-2)",
    "case_illinois200_n1": "case_illinois200 (N-1)",
}
MODEL_LABELS = {
    "gine_graph": "GINE (GraphNorm)",
    "gine_layer": "GINE (LayerNorm)",
    "lgat_layer": "LGAT (LayerNorm)",
    "lgat_graph": "LGAT (GraphNorm)",
    "lgat_layer_dconly": "LGAT (DC-only)",
    "gcn_layer": "GCN (LayerNorm)",
    "mlp_layer": "MLP (LayerNorm)",
}
COLORS = {
    "gine_graph": "#e6550d",
    "gine_layer": "#fdae6b",
    "lgat_layer": "#1f77b4",
    "lgat_graph": "#ff7f0e",
    "gcn_layer": "#2ca02c",
    "mlp_layer": "#9467bd",
    "lgat_layer_dconly": "#7f7f7f",
}


def plot_risk_coverage(data: dict) -> None:
    alphas = ["0.05", "0.1", "0.15", "0.2"]
    alpha_vals = [float(a) for a in alphas]
    models = [m for m in ["gine_graph", "lgat_graph", "gcn_layer", "mlp_layer"] if m in data["models"]]

    fig, axes = plt.subplots(2, len(GRIDS), figsize=(4.3 * len(GRIDS), 7.2), sharex=True)
    for col, g in enumerate(GRIDS):
        ax_c = axes[0, col]
        ax_a = axes[1, col]

        for m in models:
            sweep = data["models"][m]["alpha_sweep"]
            coll = [sweep[a][g]["conf_top1_coll_pct"] for a in alphas]
            abst = [sweep[a][g]["conf_abstain_pct"] for a in alphas]
            ax_c.plot(alpha_vals, coll, marker="o", linewidth=2, color=COLORS[m], label=MODEL_LABELS[m])
            ax_a.plot(alpha_vals, abst, marker="s", linewidth=2, color=COLORS[m], label=MODEL_LABELS[m])

        no_act = data["baselines"][g]["No-Action"]["coll_pct"]
        oracle = data["baselines"][g]["AC-Oracle"]["coll_pct"]
        ax_c.axhline(no_act, color="black", linestyle="--", linewidth=1.2, label="No-Action")
        ax_c.axhline(oracle, color="#d62728", linestyle=":", linewidth=1.5, label="AC-Oracle")

        ax_c.set_title(GRID_TITLES[g], fontsize=11, fontweight="bold")
        ax_c.set_ylim(-2, 75)
        ax_a.set_ylim(-5, 105)
        ax_c.grid(alpha=0.3)
        ax_a.grid(alpha=0.3)
        ax_a.set_xticks(alpha_vals)
        ax_a.set_xlabel(r"Conformal Risk Level $\alpha$")
        if col == 0:
            ax_c.set_ylabel("Conformal Collapse Rate (%)")
            ax_a.set_ylabel("Abstention Rate (%)")

    axes[0, 0].legend(fontsize=8, loc="upper left", ncol=2)
    fig.suptitle("Split Conformal Risk-Coverage Trade-off on Unseen Grids", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "risk_coverage_sweep.png", dpi=200)
    plt.close(fig)


def plot_latency_vs_mitigation(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    eval_grids = ["case89pegase", "case118"]

    for ax, g in zip(axes, eval_grids):
        # Baselines with >0 latency
        for bname, marker, color in [
            ("LODF", "^", "#8c564b"),
            ("DC-Screening", "D", "#e377c2"),
            ("AC-Oracle", "*", "#d62728"),
        ]:
            b = data["baselines"][g][bname]
            lbl = f"{bname} (@1)" if bname in ("LODF", "DC-Screening") else bname
            ax.scatter(max(b["latency_ms"], 0.5), b["mitig1_pct"], s=130, marker=marker, color=color, label=lbl, zorder=4)
            if "ver_latency_ms" in b and bname in ("LODF", "DC-Screening"):
                ax.scatter(b["ver_latency_ms"], b["ver_mitig_pct"], s=130, marker=marker, edgecolor="black", color=color, label=f"{bname} (Ver@3)", zorder=4)

        # Neural models at alpha=0.10: Ultra-Fast Top-1 & Screen-Then-Verify Top-3
        for m in [m for m in ["mlp_layer", "gcn_layer", "lgat_graph", "gine_graph"] if m in data["models"]]:
            ev = data["models"][m]["alpha_sweep"]["0.1"][g]
            ax.scatter(ev["latency_ms"], ev["conf_top1_mitig_pct"], s=90, marker="o", color=COLORS[m], label=f"{MODEL_LABELS[m]} (@1)", zorder=5)
            ax.scatter(ev["verified_latency_ms"], ev["verified_mitig_pct"], s=110, marker="s", edgecolor="black", color=COLORS[m], label=f"{MODEL_LABELS[m]} (Verified@3)", zorder=6)

        ax.set_xscale("log")
        ax.set_xlim(0.6, 80000)
        ax.set_ylim(-5, 88)
        ax.set_title(GRID_TITLES[g], fontsize=11, fontweight="bold")
        ax.set_xlabel("Inference / Screening Latency (ms / fault, log scale)")
        ax.grid(True, which="both", alpha=0.25)

    axes[0].set_ylabel("Mitigation Rate (%)\n(@1 and Verified@3)")
    axes[0].legend(fontsize=7.8, loc="upper left", ncol=2)
    fig.suptitle("Latency vs. Cascade Mitigation (Zero-Shot Transfer)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "latency_vs_mitigation.png", dpi=200)
    plt.close(fig)


def plot_ac_vs_dc(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0))
    metrics = [
        ("raw_top1_coll_pct", "Raw Top-1 Collapse (%)"),
        ("conf_topk_mitig_pct", "Conformal Mitig@3 (%)"),
        ("conf_abstain_pct", "Conformal Abstain (%)"),
    ]
    x = np.arange(len(GRIDS))
    w = 0.35

    for ax, (key, ylabel) in zip(axes, metrics):
        ac_vals = [data["models"]["gine_graph"]["alpha_sweep"]["0.1"][g][key] for g in GRIDS]
        dc_vals = [data["models"]["gine_graph_dconly"]["alpha_sweep"]["0.1"][g][key] for g in GRIDS]
        ax.bar(x - w / 2, ac_vals, w, label="GINE (AC + Topo)", color="#e6550d")
        ax.bar(x + w / 2, dc_vals, w, label="GINE (DC-only)", color="#7f7f7f")
        ax.set_xticks(x)
        ax.set_xticklabels(["case89", "case118", "ill200-N2", "ill200-N1"], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)

    axes[0].legend(fontsize=8.5)
    fig.suptitle(r"AC+Topology vs. DC-Only Feature Ablation ($\alpha = 0.10$)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ac_vs_dc_ablation.png", dpi=200)
    plt.close(fig)


def write_markdown_tables(data: dict) -> None:
    lines = ["# Zero-Shot Benchmark & Conformal Sweep Tables\n"]
    lines.append("## 1. Non-AI Baselines vs. Conformal Models ($\\alpha = 0.10$)\n")
    lines.append("| Method | " + " | ".join(f"{g} (Coll / Mitig / Lat)" for g in GRIDS) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in GRIDS) + " |")

    for b in ["No-Action", "Random", "DC-Screening", "LODF", "AC-Oracle"]:
        cells = []
        for g in GRIDS:
            r = data["baselines"][g][b]
            if "ver_coll_pct" in r:
                cells.append(f"{r['coll_pct']:.1f}% / @1:{r['mitig1_pct']:.1f}% / @3:{r['mitig3_pct']:.1f}% / Ver:{r['ver_coll_pct']:.1f}% ({r['ver_latency_ms']:.0f}ms)")
            else:
                cells.append(f"{r['coll_pct']:.1f}% / {r['mitig1_pct']:.1f}% / {r['latency_ms']:.1f} ms")
        lines.append(f"| **{b}** | " + " | ".join(cells) + " |")

    for m in ["gine_graph", "gine_graph_dconly", "lgat_graph", "gcn_layer", "mlp_layer"]:
        cells = []
        for g in GRIDS:
            r = data["models"][m]["alpha_sweep"]["0.1"][g]
            cells.append(
                f"{r['conf_top1_coll_pct']:.1f}% / @1:{r['conf_top1_mitig_pct']:.1f}% / @3:{r['conf_topk_mitig_pct']:.1f}% / Ver:{r['verified_coll_pct']:.1f}% ({r['verified_latency_ms']:.0f}ms)"
            )
        lines.append(f"| `{m}` | " + " | ".join(cells) + " |")

    lines.append("\n## 2. Conformal $\\alpha$-Sweep (`lgat_layer` vs. `lgat_graph`)\n")
    lines.append("| Model | $\\alpha$ | $q_{\\text{safe}}$ | " + " | ".join(f"{g} (Coll / Mitig@3 / Abst)" for g in GRIDS) + " |")
    lines.append("| :--- | :---: | :---: | " + " | ".join(":---:" for _ in GRIDS) + " |")
    for m in [m for m in ["gine_graph", "lgat_graph"] if m in data["models"]]:
        for a in ["0.05", "0.1", "0.15", "0.2"]:
            gs = data["models"][m]["alpha_sweep"][a]
            q_s = gs["case118"]["q_safe"]
            cells = [
                f"{gs[g]['conf_top1_coll_pct']:.1f}% / {gs[g]['conf_topk_mitig_pct']:.1f}% / {gs[g]['conf_abstain_pct']:.1f}%"
                for g in GRIDS
            ]
            lines.append(f"| `{m}` | {float(a):.2f} | {q_s:.4f} | " + " | ".join(cells) + " |")

    lines.append("\n## 3. Multi-Seed Mean $\\pm$ Std ($\\alpha = 0.10$, 3 Seeds)\n")
    lines.append("| Model | Seeds | " + " | ".join(f"{g} (ConfColl / ConfMitig@3)" for g in GRIDS) + " |")
    lines.append("| :--- | :---: | " + " | ".join(":---:" for _ in GRIDS) + " |")
    for m in [m for m in ["gine_graph", "lgat_graph", "gcn_layer", "mlp_layer"] if m in data["models"]]:
        ms = data["models"][m].get("multi_seed")
        if not ms:
            continue
        cells = [
            f"{ms[g]['conf_top1_coll_pct']['mean']:.1f}$\\pm${ms[g]['conf_top1_coll_pct']['std']:.1f}% / "
            f"{ms[g]['conf_topk_mitig_pct']['mean']:.1f}$\\pm${ms[g]['conf_topk_mitig_pct']['std']:.1f}%"
            for g in GRIDS
        ]
        lines.append(f"| `{m}` | {ms['n_seeds']} | " + " | ".join(cells) + " |")

    TABLE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        data = json.load(f)

    plot_risk_coverage(data)
    plot_latency_vs_mitigation(data)
    plot_ac_vs_dc(data)
    write_markdown_tables(data)
    print(f"Generated 3 figures in {FIG_DIR} and tables in {TABLE_PATH}")


if __name__ == "__main__":
    main()
