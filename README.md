# powergridgnn (`conformal-lgat`)

Zero-shot defensive transmission line switching for AC cascading-blackout mitigation using a **Conformal Line-Graph Neural Network** (`LineGraphGINE` / `LineGraphGAT`) with **scenario-level Split Conformal Prediction** and closed-loop AC verification (**Screen-Then-Verify**).

📄 **Paper:** [LaTeX Source](conformal-lgat/paper/main.tex) | [Compiled PDF](conformal-lgat/paper/main.pdf) *(upload from Overleaf)*

## Overview

Given a post-fault power grid operating point, we construct the **Line Graph** $L(G)$ where candidate switchable lines/transformers are nodes ($25$ AC + topological features) and shared substations are edges ($5$ bus voltage/reactive-reserve features). A multi-task GNN predicts per-line switching safety (`no_collapse`), blackout mitigation (`mitigated`), load-shedding reduction (`delta_shed`), and voltage margin (`v_margin`). A **scenario-level Split Conformal Safety Filter** calibrated on $30/39$-bus grids controls false-safe risk at level $\alpha$ on $600$ unseen test scenarios ($150$ each on `case89pegase`, `case118`, `case_illinois200` N-2, and `case_illinois200` N-1).

### Key Results ($\alpha = 0.10$, $N = 150$ per Unseen Grid, 3-Seed Mean)

- **Ultra-Fast Neural Top-1 (~6 ms):** `gine_graph` (`LineGraphGINE` + `GraphNorm` + input skip) outperforms both `DC-Screening` and `LODF` on `case118` at **Top-1 (`20.2%` vs. `20.0%` / `12.7%`)** and **Top-3 (`37.6%` vs. `30.0%` / `31.3%`)** in **`6.0 ms/fault`** (**500× faster** than `DC-Screening` at `3.0 s/fault`).
- **Closed-Loop Screen-Then-Verify (0% Excess Collapse):** Verifying at most $K=3$ conformally admitted switches in parallel AC power flow drives collapse **at or below No-Action on all 4 unseen grids** — cutting `case118` collapse from **`13.3%` (No-Action) to `5.8%`** in **`1.36 s`** (**33× faster** than exhaustive `AC-Oracle` at `44.9 s`), and **`25.1%` vs. `26.0%`** on `case89pegase` in `399 ms`.
- **Unmitigable 200-Bus Stress Test (`case_illinois200`):** Where even `AC-Oracle` mitigates only `0.7%–1.3%` of faults and `DC-Screening`/`LODF` worsen collapse to `47.3%–58.7%`, scenario-level conformal abstention (`46.7%–100%` depending on backbone and $\alpha$) skips unnecessary AC checks and matches No-Action (`37.3%` N-2, `30.0%` N-1).

### Figures & Tables

- [Full Benchmark Tables](conformal-lgat/notebooks/benchmark_tables.md)

![Latency vs. Cascade Mitigation](conformal-lgat/notebooks/figures/latency_vs_mitigation.png)
![Split Conformal Risk-Coverage Sweep](conformal-lgat/notebooks/figures/risk_coverage_sweep.png)
![AC+Topo vs. DC-Only Ablation](conformal-lgat/notebooks/figures/ac_vs_dc_ablation.png)

## Offloading Compute to Google Colab

This repo offloads dataset generation and GPU training to Google Colab via `google-colab-cli` (`colab`) and [conformal-lgat/colab_offload.py](conformal-lgat/colab_offload.py).

```powershell
# 1. Start a Colab GPU runtime and install dependencies
python conformal-lgat/colab_offload.py up --gpu T4

# 2. Generate datasets (400 train-pool per grid, 150 physics-guided test per grid)
python conformal-lgat/colab_offload.py run data/generate_dataset.py --n-train-per-grid 400 --n-test-per-grid 150

# 3. Train & evaluate models
python conformal-lgat/colab_offload.py run models/train_eval.py --model gine --norm graph --epochs 40
python conformal-lgat/colab_offload.py run models/train_eval.py --model lgat --norm graph --epochs 40

# 4. Run unified benchmark (@1/@3, scenario-level conformal sweep, Screen-Then-Verify)
python conformal-lgat/colab_offload.py run models/benchmark_all.py

# 5. Stop the Colab runtime when finished
python conformal-lgat/colab_offload.py stop
```

### Local Plotting

```powershell
conformal-lgat\.venv\Scripts\python.exe conformal-lgat/notebooks/plot_benchmark.py
```

Dependencies for Colab VMs are listed in [conformal-lgat/requirements-colab.txt](conformal-lgat/requirements-colab.txt).
