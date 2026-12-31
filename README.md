<div align="center">

# ⚡ _mlpdft_ — Leveraging Foundational Models for Accurate & Blazingly Fast Li–F–B Cells

[![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/pytorch-%3E%3D2.2-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![MACE](https://img.shields.io/badge/mace--torch-%3E%3D0.3.6-8A2BE2)](https://github.com/ACEsuit/mace)
[![License](https://img.shields.io/badge/license-MIT-green)](./LICENSE)
[![Hugging Face](https://img.shields.io/badge/🤗_HF-mlpdft--collection-ff9d00)](https://hf.co/collections/jorgemunozl/message-passing-neural-networks-for-lithium-fluoride-cells)

<br>

![MPNN Architecture](beamer/images/mpnn_illustration.png)

**Inference study · Active learning · Fine-tuning MACE foundation models · FitSNAP baseline**

</div>

---

## 🧠 What is this?

This project explores **fine-tuning MACE foundation models** — MACE‑MP,
MACE‑OFF, and **MACE‑OMAT** — on lithium–fluoride DFT data computed with
Quantum ESPRESSO. The goal: replace expensive DFT calculations with a
fast, accurate message‑passing neural network potential for ionic battery
materials. A **FitSNAP** (SNAP + MLP) model serves as the classical
baseline.

---

## 🤗 Hugging Face

<div align="center">

| Resource | Link |
|:--------:|------|
| 📦 Dataset | [`jorgemunozl/minimal_li_f_mace_dataset`](https://huggingface.co/datasets/jorgemunozl/minimal_li_f_mace_dataset) (PRIVATE) |
| 🚀 Fine-tuned model | [`jorgemunozl/mace_omat_medium`](https://huggingface.co/jorgemunozl/mace_omat_medium) (OPEN) |

</div>

---

## 📊 Dataset

All DFT data lives under `dataset/`. Each group is a Quantum ESPRESSO
`pw.x` run:

<table>
<tr>
  <th>Group</th>
  <th>Description</th>
</tr>
<tr><td><code>LIF64_KJPAW_V2</code></td><td>Bulk LiF — NVE / NPT trajectories</td></tr>
<tr><td><code>LIF64_ISOLATED</code></td><td>Isolated bulk LiF frames</td></tr>
<tr><td><code>LIFINTERFACE_KJPAW_V1</code></td><td>LiF interface (first version)</td></tr>
<tr><td><code>LIFINTERFACE_KJPAW_NPT</code></td><td>LiF interface — NPT</td></tr>
<tr><td><code>LIFINTERFACE_KJPAW_NPT_V2</code></td><td>LiF interface — NPT (second version)</td></tr>
<tr><td><code>LIWITHF_V3</code></td><td>Li + F slabs (third version)</td></tr>
<tr><td><code>LIWITHF_ISOLATED</code></td><td>Isolated Li + F frames</td></tr>
<tr><td><code>LIWITHF_NPT_FINAL</code></td><td>Li + F — NPT (final)</td></tr>
<tr><td><code>BLI_V2</code></td><td>B–Li system</td></tr>
<tr><td><code>LIBF4_V4</code></td><td>Li–B–F system</td></tr>
<tr><td><code>LIBF4</code></td><td>Li–B–F</td></tr>
</table>

### 🔄 Convert QE output → `.extxyz`

```bash
uv run python -c "
from mlpdft.config import MaceConfig
from mlpdft.utils.qe_out_to_extxyz import convert_qe_out_to_extxyz

config = MaceConfig(
    group='LIFINTERFACE_KJPAW_V1',
    frame_stride=5,
    max_frames=None,       # use all frames after striding
)
convert_qe_out_to_extxyz(config)
"
```

Each configuration carries:
- `REF_energy` — total DFT energy (eV) in `atoms.info`
- `REF_forces` — per-atom forces (eV/Å) in `atoms.arrays`
- `stress` — stress tensor (when available)
- `config_type` — group label

### Merge all groups & upload to Hugging Face

```bash
export HF_TOKEN="hf_…"
uv run python src/mlpdft/utils/upload_ds_hf.py
```

The script reads every group's `.extxyz`, merges all frames into a single
file, builds a dataset card from
[`dataset_readme_template.md`](src/mlpdft/utils/dataset_readme_template.md),
and uploads everything to the Hub.

---

## 🎯 Fine-tuning MACE

[`src/mlpdft/train.py`](src/mlpdft/train.py) fine-tunes a MACE foundation
model with **LoRA** on any of the available groups:

```bash
uv run python src/mlpdft/train.py
```

The script uses `Mace_TrainerConfig` — edit the config at the top of the
file to change group, model key, hyperparameters, etc.:

```python
config = Mace_TrainerConfig(
    model_key="0-small",          # or "0b3-medium", "0-omat-medium"
    group="LIF_KJPAW",            # dataset group
    experiment_name="small_first_second",
    r_max=0.1,
    device="cpu",
    max_num_epochs=2,
    batch_size=1,
    lora=True,
    lora_rank=8,
)
```

Checkpoints, models, logs, and results are written to
`src/mlpdft/outputs/`.

<details>
<summary>🔧 Shell alternative</summary>

A full CLI template with every `mace_run_train` flag is at
[`scripts/run_train.sh`](scripts/run_train.sh).
</details>

---

## 📈 Evaluation

### MACE on a single group

```python
from mlpdft.config import MaceConfig
from mlpdft.evaluate import eval

config = MaceConfig(
    model_key="0-omat-medium",
    group="LIF_KJPAW",
    frame_stride=10,
    max_frames=20,
)
eval(config)
```

Predictions are written to an `.extxyz` file with `energy`, `forces`, and
optionally `node_energy` prefixed fields.

### Batch MACE evaluation (all groups)

[`src/mlpdft/evaluate_mace_metrics.py`](src/mlpdft/evaluate_mace_metrics.py)
runs the `0-omat-medium` model on **all groups** and prints a summary table
with energy/force MAE, RMSE, and MaxAE:

```bash
uv run python src/mlpdft/evaluate_mace_metrics.py
```

### FitSNAP single-point evaluation

```bash
uv run python scripts/evaluate_fitsnap_singlepoint.py
```

Loads a trained FitTorch model into LAMMPS + mliappy, evaluates on `.extxyz`
frames, and writes metrics `.txt` files to `src/mlpdft/fitsnap/metrics/`.

### Inspect a FitSNAP checkpoint

```bash
uv run python scripts/inspect_fitsnap_pt.py fitsnap_models/LI_F/checkpoints/LiF_Pytorch.pt
```

---

## 🔬 Molecular Dynamics

[`src/mlpdft/md.py`](src/mlpdft/md.py) runs MD from the first frame of a
dataset using a MACE potential:

```python
from mlpdft.config import MaceConfig
from mlpdft.md import run_md

config = MaceConfig(
    model_key="0-omat-medium",
    group="LIF_KJPAW",
    frame_stride=10,
    max_frames=20,
)
run_md(config, temperature_K=300.0, n_steps=10_000)
```

Supported thermostats: **Langevin**, **Nosé–Hoover chain**, **Velocity Verlet**.
Trajectories and logs are saved alongside the model output directory.

---

## 📐 FitSNAP metrics

Stored in [`src/mlpdft/fitsnap/metrics/`](src/mlpdft/fitsnap/metrics/).
A Typst table summarises energy and force errors across all datasets:

```bash
typst compile src/mlpdft/fitsnap/metrics/metrics_table.typ
```

---

## 🐍 Python environment

[`pyproject.toml`](pyproject.toml) installs **`mace-torch`** and
**`huggingface-hub`** with **`torch` from the CPU-only PyTorch index**
(avoids pulling NVIDIA CUDA wheels on Linux).

```bash
cd /path/to/mlpdft
uv sync
# Cache MACE‑MP checkpoints under the repo
export XDG_CACHE_HOME=$PWD/.cache
```

---

## 🎞 Presentation

[`beamer/main.typst`](beamer/main.typst) — proof-of-concept deck (Typst).

```bash
typst compile beamer/main.typst
```

---

## ✅ Prerequisites

- **`uv`** — Python package manager
- **MACE foundation models** — downloaded automatically on first use to
  `~/.cache/mace/` (or `$XDG_CACHE_HOME`)
- **FitSNAP / LAMMPS** — only needed for FitSNAP evaluation scripts
  (`evaluate_fitsnap_singlepoint.py`, `evaluate_dataset.py`)
- **Hugging Face token** — only needed for `upload_ds_hf.py`
  (`export HF_TOKEN="hf_…"` or `huggingface-cli login`)

---

## 📄 License and citation

The code and documentation are under the [MIT license](LICENSE): reuse is free,
as long as the copyright notice stays with every copy. If you use this work,
please cite it; `Cite this repository` on GitHub gives the reference, taken
from [`CITATION.cff`](CITATION.cff).

Files made by others keep their own license:

- Pseudopotentials (`assets/quantum_expresso/**/*.UPF`):
  [PSlibrary](https://github.com/dalcorso/pslibrary) by A. Dal Corso, GPL-2.0.
- Fine-tuned models (`assets/research/**/*.model`): derived from a
  [MACE foundation model](https://github.com/ACEsuit/mace-foundations), so its
  license applies (MACE-OMAT-0: Academic Software License, no commercial use).
