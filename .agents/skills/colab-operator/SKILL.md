---
name: colab-operator
description: Operate Google Colab environments via the `colab` CLI and this repo's `conformal-lgat/colab_offload.py` helper. Use when asked to offload simulations, dataset generation, or GNN training to Google Colab CPU/GPU/TPU runtimes, sync files, or manage Colab sessions.
---

# Skill: Colab Session Operator (powergridgnn)

Operate Google Colab environments via the official `colab` CLI (`google-colab-cli`) and this repository's helper script `conformal-lgat/colab_offload.py`.

## Repo Offloading Workflow (Preferred for `powergridgnn`)

Prefer `python conformal-lgat/colab_offload.py` for running project code on Colab:

- **Provision + install deps + sync code**:
  - CPU runtime: `python conformal-lgat/colab_offload.py up`
  - GPU runtime: `python conformal-lgat/colab_offload.py up --gpu T4` (or `L4`, `A100`, `H100`)
- **Run any script remotely (auto-syncs local edits & streams output)**:
  - `python conformal-lgat/colab_offload.py run sim/grids.py`
  - `python conformal-lgat/colab_offload.py run sim/cascade.py`
- **Pull generated datasets / trained weights back locally**:
  - `python conformal-lgat/colab_offload.py pull data/<file> conformal-lgat/data/<file>`
  - `python conformal-lgat/colab_offload.py pull models/<file> conformal-lgat/models/<file>`
- **Inspect & clean up (ALWAYS stop when done to avoid burning compute units)**:
  - `python conformal-lgat/colab_offload.py status`
  - `python conformal-lgat/colab_offload.py usage`
  - `python conformal-lgat/colab_offload.py stop`

Dependencies installed on Colab live in `conformal-lgat/requirements-colab.txt`. Remote project path on the VM is `/content/powergridgnn/conformal-lgat`.

## Core `colab` CLI Rules

- **A session is a live Jupyter kernel on a billable VM.** `colab new -s <name>` allocates it; `colab stop -s <name>` releases it. Always pass `-s <name>`.
- **Kernel state persists across `colab exec` calls.** `colab_offload.py run` automatically clears cached local project modules before re-running so synced edits take effect.
- **One-shot ephemeral jobs**: `colab run [--gpu T4] script.py [args...]` provisions, runs, and tears down automatically.
- **Authentication**: Default is `--auth=oauth2` (cached in OS keyring after one-time browser login). Verify with `colab sessions` or `colab usage`. Do NOT confuse `colab auth` (VM-side GCP creds) with CLI authentication.
- **Avoid interactive TTY commands from agents**: never run bare `colab repl`, `colab ssh` (without `-- CMD`), `colab auth`, or `colab drivemount` without a human at the terminal.
- **Safety**: Always run `colab stop -s <name>` (or `colab_offload.py stop`) when finished.
