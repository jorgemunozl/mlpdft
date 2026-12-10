# Run the shift-ladder GPU jobs on SLURM

These are graphics processing unit (GPU) jobs for the SLURM job scheduler, one
GPU per job:
- 1 setup check (a minute or two, no training);
- 1 smoke check;
- 11 ladder nodes.

The two checks at 1,000 labels (`shallow-mace-1000-s1`, `forcefirst-1000-s1`)
already ran on rented GPUs on 2026-12-05 and passed. Do not submit them here.

Compute nodes may have no internet, so the jobs neither download nor upload
anything. You prepare everything once on the login node (step 3). The jobs
write their results to `run_outputs/<run id>/train`, and you upload them from
the login node at the end (step 7).

## Prerequisites

| Requirement | Notes |
|---|---|
| **SLURM account with GPUs** | One GPU per job; 48 GB (A40/A6000/L40S/A100) is what the settings were sized on |
| **Internet on the login node** | Python packages, the private dataset and the foundation model are fetched there; compute nodes need none |
| **A shared file system** | The checkout, `~/.local/bin/uv` and uv's cache must be visible from the compute nodes (home or scratch) |
| **Hugging Face token** | From the project owner; write access to the results repository |

## 1. Get the code (once)

Use a new clone on scratch, separate from the one that runs the QE (Quantum
ESPRESSO) jobs, so the two never disturb each other. Plan for about 10 GB:
the Python environment is about 6 GB, and each node's results are small.

```bash
cd <your scratch folder>
git clone https://github.com/jorgemunozl/mlpdft.git mlpdft-gpu
cd mlpdft-gpu
git checkout orx/re-init-committee-probe-and-shallow-nll-at-60-ep
```

Run every command below from this folder.

## 2. Token and uv (once)

```bash
printf '%s' '<token>' > ~/.hf_token && chmod 600 ~/.hf_token
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh   # installs to ~/.local/bin
```

## 3. Stage on the login node (once, a few minutes)

```bash
bash scripts/stage_offline.sh
```

It installs the Python environment (`.venv`), downloads the dataset into
`staged/`, checks its checksums, and downloads the foundation model. It must
end with a line starting `OK:`. Running it again is safe.

## 4. Setup check (a minute or two)

Checks that a compute node sees the environment, the dataset and the model
without internet. It does not train.

```bash
sbatch --account=<account> --partition=<gpu partition> --time=00:15:00 \
  --export=ALL,NODE_ENV=configs/shift_ladder/smoke_cluster.env,RUN_ID=setup-check,SETUP_ONLY=1 \
  scripts/slurm_shift_ladder.sbatch
```

The log `slurm-shift-ladder-<jobid>.out` must end with `setup only: OK`.

## 5. Smoke check (about 20 min)

```bash
sbatch --account=<account> --partition=<gpu partition> --time=01:00:00 \
  --export=ALL,NODE_ENV=configs/shift_ladder/smoke_cluster.env,RUN_ID=smoke-cluster \
  scripts/slurm_shift_ladder.sbatch
```

The log must end with `completed: shallow-nll committee-forcefirst` and
`failed: none` (the line `offline: upload … skipped` is expected). If it does
not, send me the log before going on.

## 6. The 11 nodes

Submit everything at once; the jobs are independent.

```bash
sub() {  # sub <settings file> <run id>
  sbatch --account=<account> --partition=<gpu partition> --time=24:00:00 \
    --export=ALL,NODE_ENV=$1,RUN_ID=$2 scripts/slurm_shift_ladder.sbatch
}
for f in configs/shift_ladder/nodes/*.env; do
  n=$(basename "$f" .env)
  sub "$f" "$n"
done
```

Expected time on an A40 (estimate): about 11 h for each node. Slower GPUs
take longer. A job stops starting new steps 30 min before its time limit, and
every step finished by then is already saved under `run_outputs/<run id>/train`.

## 7. Upload from the login node

When `squeue -u $USER` shows no jobs left:

```bash
bash scripts/upload_results.sh
```

It uploads every `run_outputs/*/train` (smoke check included) to the private
results repository, without model checkpoints, and ends with
`uploaded: <run ids>` and `not uploaded: none`.

## 8. Tell me

Send me the list of job ids, the last two lines of the upload, and any
`slurm-shift-ladder-*.out` whose last lines show `failed:` with a name.

If your compute nodes do have internet, you may add `OFFLINE=0` to each
`--export` and skip step 7: the jobs then download and upload by themselves.
