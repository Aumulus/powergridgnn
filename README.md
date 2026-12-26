# powergridgnn (`conformal-lgat`)

Zero-shot defensive transmission line switching for AC cascading-blackout mitigation using a **Conformal Line-Graph Neural Network** (`LineGraphGINE` / `LineGraphGAT`) with **scenario-level Split Conformal Prediction** and closed-loop AC verification (**Screen-Then-Verify**).

📄 **Paper:** [LaTeX Source](conformal-lgat/paper/main.tex) | [Compiled PDF](conformal-lgat/paper/main.pdf) *(upload from Overleaf)*

## Overview

Given a post-fault power grid operating point, we construct the **Line Graph** $L(G)$ where candidate switchable lines/transformers are nodes ($25$ AC + topological features) and shared substations are edges ($5$ bus voltage/reactive-reserve features). A multi-task GNN predicts per-line switching safety (`no_collapse`), blackout mitigation (`mitigated`), load-shedding reduction (`delta_shed`), and voltage margin (`v_margin`). A **scenario-level Split Conformal Safety Filter** calibrated on $24/30/39$-bus grids ($1{,}200$ train-pool graphs) controls false-safe risk at level $\alpha$ on $600$ test scenarios across $3$ distinct unseen topologies (`case89pegase`, `case118`, `case_illinois200` N-2 & N-1).

### Key Results ($\alpha = 0.10$, $N = 150$ per Split, 3-Seed Mean)

- **Ultra-Fast Neural Screening (~4.2 ms):** `gine_graph` (`LineGraphGINE` + `GraphNorm` + input skip) achieves **`19.1%` Top-1** and **`38.0%` Top-3** mitigation on `case118` (vs. `18.0%` / `30.7%` for `DC-Screening`) in **`4.2 ms/fault`** (**600× faster** than `DC-Screening` at `2.6 s/fault`).
- **Closed-Loop Screen-Then-Verify (0% Observed Excess Collapse):** Verifying at most $K=3$ conformally admitted switches in parallel AC power flow keeps collapse **at or below No-Action on all 4 splits** — cutting `case118` collapse from **`13.3%` (No-Action) to `6.4%`** (vs. `20.7%` `DC-Screening`, McNemar $p = 10^{-5}$) in **`1.03 s`** (**31× faster** than exhaustive `AC-Oracle` at `32.3 s`).
- **AC-vs.-DC Ablation on `gine_graph`:** Removing the 11 AC-only node features and 5 AC edge features (`gine_graph_dconly`) drops `case118` Top-3 mitigation by **`-14.7 pp`** (`38.0%` $\rightarrow$ `23.3%`) and worsens verified collapse (`6.4%` $\rightarrow$ `9.1%`).
- **Unmitigable 200-Bus Stress Test (`case_illinois200`):** Where even `AC-Oracle` mitigates only `0.7%–1.3%` of faults and `DC-Screening`/`LODF` worsen collapse to `45.3%–58.7%`, scenario-level conformal abstention (`57.8%–66.7%` for `gine_graph`, `93.3%–93.8%` for `lgat_graph`) skips unnecessary AC checks and matches No-Action (`37.3%` N-2, `30.0%` N-1, $p < 10^{-6}$ vs. `DC-Screening`).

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
