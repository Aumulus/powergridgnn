# powergridgnn (`conformal-lgat`)

Zero-shot defensive line switching for AC cascading blackout mitigation using a **Line-Graph Attention Network (`LineGraphGAT`)** with **Split Conformal Prediction** risk control.

## Overview

Given a post-fault power grid operating point, we construct the **Line Graph** $L(G)$ where transmission lines/transformers are nodes (25 AC + topological features) and shared buses are edges (5 bus voltage/reactive-reserve features). A multi-task GNN predicts per-line switching safety (`no_collapse`), blackout mitigation (`mitigated`), load-shedding reduction (`delta_shed`), and voltage margin (`v_margin`). A **Split Conformal Safety Filter** calibrated on 30/39-bus grids controls the false-safe rate at level $\alpha$ on unseen 89-, 118-, and 200-bus grids.

### Key Results ($\alpha = 0.10$, Zero-Shot Transfer)

- **Speedup:** **1.0–6.8 ms/fault** neural inference (~180× faster than DC-Screening at ~1.2 s/fault, ~5–6× faster than LODF at ~38 ms/fault, and ~650–2,600× faster than Exhaustive AC-Oracle at 4.2–17.8 s/fault).
- **Generalization:** Scaling the training pool from 240 to 800 scenarios improved `lgat_graph` validation loss (`0.8875` $\rightarrow$ `0.8500`), raised `case89pegase` `ConfMitig@3` to **15.0%** (0.0% abstention), and halved `case118` collapse to **12.5%** (`20.0%` `ConfMitig@3`).
- **Safety Gate (`case_illinois200`):** On severe N-2 faults where even AC-Oracle mitigates only 2.5% of cases, Random/LODF/DC-Screening increase collapse to 47.5%–48.5% (vs. 37.5% No-Action), whereas `lgat_layer`'s conformal filter abstains 72.5%–100.0% depending on $\alpha$.

Full tables and figures:
- [Benchmark Tables](conformal-lgat/notebooks/benchmark_tables.md)
- [Risk–Coverage Sweep](conformal-lgat/notebooks/figures/risk_coverage_sweep.png)
- [Latency vs. Mitigation](conformal-lgat/notebooks/figures/latency_vs_mitigation.png)
- [AC+Topo vs. DC-Only Ablation](conformal-lgat/notebooks/figures/ac_vs_dc_ablation.png)

## Offloading Compute to Google Colab

This repo offloads dataset generation and GPU training to Google Colab via `google-colab-cli` (`colab`) and [conformal-lgat/colab_offload.py](conformal-lgat/colab_offload.py).

### One-Time Sign-In

```powershell
colab sessions
```

### Workflow

```powershell
# 1. Start a Colab GPU runtime and install dependencies
python conformal-lgat/colab_offload.py up --gpu T4

# 2. Generate datasets (e.g. 400 train-pool per grid, 40 zero-shot test per grid)
python conformal-lgat/colab_offload.py run data/generate_dataset.py --n-train-per-grid 400 --n-test-per-grid 40

# 3. Train & evaluate models
python conformal-lgat/colab_offload.py run models/train_eval.py --model lgat --norm graph --epochs 40
python conformal-lgat/colab_offload.py run models/train_eval.py --model lgat --norm layer --epochs 40

# 4. Run unified non-AI vs. AI benchmark & conformal alpha-sweep
python conformal-lgat/colab_offload.py run models/benchmark_all.py

# 5. Stop the Colab runtime when finished
python conformal-lgat/colab_offload.py stop
```

### Local Plotting

```powershell
conformal-lgat\.venv\Scripts\python.exe conformal-lgat/notebooks/plot_benchmark.py
```

Dependencies for Colab VMs are listed in [conformal-lgat/requirements-colab.txt](conformal-lgat/requirements-colab.txt).
