# powergridgnn

Simulation of power grids via a graph neural network (`conformal-lgat`).

## Offloading Compute to Google Colab

This repo is configured to offload simulations, dataset generation, and GNN training to Google Colab via the official `google-colab-cli` (`colab`) and [conformal-lgat/colab_offload.py](conformal-lgat/colab_offload.py).

### One-Time Sign-In

```powershell
colab sessions
```

This opens your browser once for Google OAuth2 sign-in and caches your credentials in the Windows Credential Manager.

### Daily Workflow

```powershell
# 1. Start a Colab runtime (CPU by default, or add --gpu T4 / L4 / A100 / H100)
python conformal-lgat/colab_offload.py up --gpu T4

# 2. Sync local code and run any project script on Colab
python conformal-lgat/colab_offload.py run sim/grids.py
python conformal-lgat/colab_offload.py run sim/cascade.py

# 3. Pull generated datasets or model checkpoints back locally
python conformal-lgat/colab_offload.py pull data/dataset.pt

# 4. Check compute balance or stop the runtime when done
python conformal-lgat/colab_offload.py usage
python conformal-lgat/colab_offload.py stop
```

Packages installed on Colab VMs are listed in [conformal-lgat/requirements-colab.txt](conformal-lgat/requirements-colab.txt).
