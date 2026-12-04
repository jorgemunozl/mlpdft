# Run the shift-ladder GPU jobs on SLURM

14 GPU jobs, one GPU each:
- 1 smoke check;
- 2 checks at 1,000 labels;
- 11 ladder nodes.

Each job downloads the private dataset, trains, evaluates, and uploads its
results to a private Hugging Face repository. Nothing has to be copied back
by hand.

## Prerequisites

| Requirement | Notes |
|---|---|
| **SLURM account with GPUs** | One GPU per job; 48 GB (A40/A6000/L40S/A100) is what the settings were sized on |
| **Internet on compute nodes** | Python packages, dataset download, results upload. If compute nodes are offline, stop and tell me |
| **Hugging Face token** | From the project owner; write access to the results repository |

## 1. Get the code (once)

```bash
git clone https://github.com/jorgemunozl/mlpdft.git   # or: cd mlpdft && git fetch
cd mlpdft
git checkout orx/re-init-committee-probe-and-shallow-nll-at-60-ep
```

## 2. Install (once, on the login node)

```bash
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh   # installs to ~/.local/bin
uv sync --locked --no-dev
```

Run this once before submitting, so the jobs do not all build the environment
at the same time.

## 3. Token (once)

```bash
printf '%s' '<token>' > ~/.hf_token && chmod 600 ~/.hf_token
```

## 4. Smoke check (about 20 min)

```bash
sbatch --account=<account> --partition=<gpu partition> --time=01:00:00 \
  --export=ALL,NODE_ENV=configs/shift_ladder/smoke_cluster.env,RUN_ID=smoke-cluster \
  scripts/slurm_shift_ladder.sbatch
```

The job's log `slurm-shift-ladder-<jobid>.out` must end with
`completed: shallow-nll committee-forcefirst` and `failed: none`. If it does
not, send me the log before going on.

## 5. The two checks and the 11 nodes

Submit everything at once; the jobs are independent.

```bash
sub() {  # sub <settings file> <run id>
  sbatch --account=<account> --partition=<gpu partition> --time=24:00:00 \
    --export=ALL,NODE_ENV=$1,RUN_ID=$2 scripts/slurm_shift_ladder.sbatch
}
sub configs/shift_ladder/shallow_mace.env shallow-mace-1000-s1
sub configs/shift_ladder/forcefirst.env forcefirst-1000-s1
for f in configs/shift_ladder/nodes/*.env; do
  n=$(basename "$f" .env)
  sub "$f" "$n"
done
```

Expected times on an A40 (estimates): about 5 h for each check and about
11 h for each node. Slower GPUs take longer. A job stops starting new steps
30 min before its time limit, and every step finished by then is already
uploaded.

## 6. Tell me

When `squeue -u $USER` shows no jobs left, send me the list of job ids and
any `slurm-shift-ladder-*.out` whose last lines show `failed:` with a name.
