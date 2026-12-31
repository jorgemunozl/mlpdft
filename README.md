# mlpdft

Uncertainty estimates for a fine-tuned MACE foundation model, tested on
lithium–fluorine systems.

The foundation model MACE-OMAT-0 (medium) is fine-tuned on bulk LiF only, with
labels from density functional theory (DFT, Quantum ESPRESSO, 40/320 Ry). Each
uncertainty method is then tested on data that move away from the training set:
bulk LiF at another density, F-doped Li metal, pure Li metal, and a thin LiF
film on Li metal.

| Method | What is trained |
|---|---|
| Committee | five independent fine-tunes |
| Snapshots | four models from one run with warm restarts |
| Multi-head committee | four readout heads on the frozen body |
| Shallow ensemble | four readout heads trained with a likelihood loss, frozen body |
| Last-layer prediction rigidity (LLPR) | one readout head, uncertainty in closed form |

The study is in progress. [`STATUS.md`](assets/research/STATUS.md) says what is
settled, what is open and what comes next.

## Where things are

| Path | Contents |
|---|---|
| [`assets/research/`](assets/research/README.md) | Research record: [charter](assets/research/CHARTER.md), [decisions](assets/research/decisions/), [datasets](assets/research/datasets/), [experiment plan](assets/research/experiments/PLAN.md) and results |
| [`assets/runs/`](assets/runs/) | Step-by-step instructions for each cluster and GPU run |
| [`assets/quantum_expresso/`](assets/quantum_expresso/) | DFT inputs and pseudopotentials |
| [`src/mlpdft/`](src/mlpdft/) | Training, evaluation and analysis code |
| [`scripts/`](scripts/) | Shell and SLURM entry points |
| [`configs/shift_ladder/`](configs/shift_ladder/) | Settings of every training run |
| [`tests/`](tests/) | Tests; they need no GPU |

The main steps of the study:

| Step | Code |
|---|---|
| Build the datasets from the DFT output | [`utils/build_shift_ladder_dataset.py`](src/mlpdft/utils/build_shift_ladder_dataset.py) |
| Train the methods | [`uq_compare.py`](src/mlpdft/uq_compare.py) |
| Evaluate them on every set | [`uq_evaluate.py`](src/mlpdft/uq_evaluate.py), [`uq_metrics.py`](src/mlpdft/uq_metrics.py) |
| Compare them, with intervals over seeds | [`uq_inference.py`](src/mlpdft/uq_inference.py) |

## Setup

You need [`uv`](https://docs.astral.sh/uv/) and Python 3.10 or newer.

```bash
git clone https://github.com/jorgemunozl/mlpdft.git
cd mlpdft
uv sync
```

On Linux this installs PyTorch with CUDA 12.4.

Run the tests:

```bash
uv run --with pytest pytest tests
```

Evaluate the foundation model on the small bulk LiF sample in `dataset/`. The
model is downloaded on first use, and the predictions are written to
`src/mlpdft/outputs/predictions/`:

```bash
uv run python -m mlpdft.evaluate
```

## Run the study

One command trains, evaluates and uploads every method for one training-set
size and seed set:

```bash
NODE_ENV=configs/shift_ladder/smoke.env RUN_ID=my-smoke-run bash scripts/run_shift_ladder.sh
```

It needs a GPU and a Hugging Face token with access to the dataset, which is
private until the paper is out. The full instructions are in
[`run_shift_ladder_runpod.md`](assets/runs/run_shift_ladder_runpod.md) for a
rented GPU and [`run_shift_ladder_slurm.md`](assets/runs/run_shift_ladder_slurm.md)
for a SLURM cluster without internet.

## Older code

These parts come from earlier stages of the project and are not used in the
current study: low-rank and committee fine-tuning
([`train.py`](src/mlpdft/train.py), [`multi-train.py`](src/mlpdft/multi-train.py)),
molecular dynamics and diffusion ([`md.py`](src/mlpdft/md.py),
[`utils/diffusion.py`](src/mlpdft/utils/diffusion.py)), active learning
([`active_learning.py`](src/mlpdft/active_learning.py),
[`uq_active_learning.py`](src/mlpdft/uq_active_learning.py)) and the FitSNAP
comparison ([`fitsnap/`](src/mlpdft/fitsnap/)).

## License and citation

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
