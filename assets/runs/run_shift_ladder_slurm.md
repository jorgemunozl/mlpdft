# Run the shift-ladder GPU jobs on SLURM

> **Reference energies corrected on 2026-12-17.** Every node file carries
> `--reference-energy-shift -3.08096`, because the isolated-atom energies of
> the recipe come from 20 Ry inputs and damaged the forces under shift
> ([ADR-0008](../research/decisions/ADR-0008-40ry-labels-and-md-protocol.md), result
> note 2026-12-17). The smoke check passed with the shift on 2026-12-17.
> Use the tag `cluster-run-4`, which carries it. It trains exactly as
> `cluster-run-3` did and changes only the scoring and convergence checks that
> run after training (2026-12-19), the two defect jobs of the QE campaign, and
> these instructions.

These are graphics processing unit (GPU) jobs for the SLURM job scheduler, one
GPU per job:
- 1 setup check (a minute or two, no training);
- 1 smoke check (about 30 min), plus a 2-minute restart check;
- 11 ladder jobs on an A40, submitted together, each about 13.5 h.

The two checks at 1,000 labels (`shallow-mace-1000-s1`, `forcefirst-1000-s1`)
already ran on rented GPUs on 2026-12-05 and passed, and node `L1000-s1` ran
on a rented A40 on 2026-12-18. Do not submit them here.

Compute nodes may have no internet, so the jobs neither download nor upload
anything. You prepare everything once on the login node (step 3). The jobs
write their results to `run_outputs/<run id>/train`, and you upload them from
the login node as each job ends (step 8).

## Prerequisites

| Requirement | Notes |
|---|---|
| **SLURM account with A40 or A100 GPUs** | One GPU per job. The settings were sized and timed on a 48 GB A40. A 12-16 GB card runs out of memory, and a slower card can lose the last arms at the 24 h limit |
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
git checkout cluster-run-4
```

`cluster-run-4` is a fixed tag, so every job runs the same code. Do not
`git pull` while jobs are queued or running. Run every command below from this
folder.

If you already checked out `cluster-run-3` or an earlier tag, switch with
`git fetch --tags && git checkout cluster-run-4` and run step 3 again (the
Python environment is unchanged, so it is quick). The training is the same as
in `cluster-run-3`, so a setup and smoke check that already passed on
`cluster-run-3` need not be repeated. `cluster-run-3` carried the corrected
reference energies, and `cluster-run-1` and `-2` are older. If any GPU job already ran on an
earlier tag, tell me before going on.

## 2. Token, uv and the GPU type (once)

```bash
printf '%s' '<token>' > ~/.hf_token && chmod 600 ~/.hf_token
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh   # installs to ~/.local/bin
sinfo -o "%P %G" | grep -i gpu     # partitions and their GPU types
```

Clusters often mix GPU types in one partition. Find the A40 type name in the
`sinfo` output, for example `gpu:a40:4`, and set `GPU=a40` (or `GPU=a100`).
Every `sbatch` below passes `--gres=gpu:$GPU:1`, so no job lands on a smaller
card.

```bash
GPU=a40   # the type name from sinfo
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
sbatch --account=<account> --partition=<gpu partition> --gres=gpu:$GPU:1 --time=00:15:00 \
  --export=ALL,NODE_ENV=configs/shift_ladder/smoke_cluster.env,RUN_ID=setup-check,SETUP_ONLY=1 \
  scripts/slurm_shift_ladder.sbatch
```

The log `slurm-shift-ladder-<jobid>.out` must end with `setup only: OK`, and
its `GPU:` line must name the A40 (or A100).

## 5. Smoke check (about 30 min), then a restart check (2 min)

```bash
smoke() {
  sbatch --account=<account> --partition=<gpu partition> --gres=gpu:$GPU:1 --time=01:00:00 \
    --export=ALL,NODE_ENV=configs/shift_ladder/smoke_cluster.env,RUN_ID=smoke-cluster \
    scripts/slurm_shift_ladder.sbatch
}
smoke
```

The log must end with `completed: shallow-nll committee-forcefirst snapshots` and
`failed: none` (the line `offline: upload … skipped` is expected).

Then submit `smoke` once more with the same run id. This checks that a stopped
or requeued job resumes instead of starting over. The new log must say
`finished on an earlier attempt, kept` for all three groups and end with
`failed: none` within a few minutes. If either check does not pass, send me
the log before going on.

## 6. The 11 ladder jobs (about 13.5 h each), submitted together

```bash
sub() {  # sub <run id>
  sbatch --account=<account> --partition=<gpu partition> --gres=gpu:$GPU:1 --time=24:00:00 \
    --export=ALL,NODE_ENV=configs/shift_ladder/nodes/$1.env,RUN_ID=$1 \
    scripts/slurm_shift_ladder.sbatch
}
for n in L250-s1 L500-s1 L1536-s1 \
         L250-s2 L250-s3 L500-s2 L500-s3 L1000-s2 L1000-s3 L1536-s2 L1536-s3; do
  sub "$n"
done
```

The jobs are independent. `L1000-s1` is not among them: it ran on a rented
A40 on 2026-12-18. Expected time on an A40: about 13.5 h for each node. A job
stops starting new steps 30 min before its time limit, and every step finished
by then is already saved under `run_outputs/<run id>/train`.

If your queue limits how many jobs you may have at once, submit the three of
seed set 1 first (`L250-s1 L500-s1 L1536-s1`): their convergence checks are
the ones that could ask for extra jobs (step 7).

## 7. Possible extra jobs, after I read the checks

When each job ends, upload it (step 8) and tell me. I read its convergence
checks within a day. If a model of seed set 1 is still improving at the end of
its budget, I may ask for one more job: that model again with twice the
epochs. Only if this longer run is clearly more accurate do I ask you to rerun
that one arm group in seed sets 2 and 3 at the same label count, as shown under
"If a job stops early". At 1,000 labels every model passed the checks of this tag.

## 8. Upload each node when it ends

From the login node, as soon as a job leaves `squeue -u $USER`:

```bash
bash scripts/upload_results.sh <run id>      # for example L250-s1
```

It uploads `run_outputs/<run id>/train` to the private results repository,
without model checkpoints, and ends with `uploaded: <run id>` and
`not uploaded: none`. Uploading node by node means nothing waits on scratch
for a week.

## If a job stops early

Submit it again with the same command, for example `sub L500-s2`. The job
keeps every arm group that finished, evaluates a group whose training had
finished, and trains again only the group that was cut off.

To rerun one arm group on purpose, delete its folder and pass the group:

```bash
rm -rf run_outputs/L500-s2/train/committee
sbatch --account=<account> --partition=<gpu partition> --gres=gpu:$GPU:1 --time=24:00:00 \
  --export=ALL,NODE_ENV=configs/shift_ladder/nodes/L500-s2.env,RUN_ID=L500-s2,ARM_GROUPS=committee \
  scripts/slurm_shift_ladder.sbatch
```

## 9. Tell me

Send me the job ids, the last two lines of each upload, and any
`slurm-shift-ladder-*.out` whose last lines show `failed:` with a name.

If your compute nodes do have internet, you may add `OFFLINE=0` to each
`--export` and skip step 8: the jobs then download and upload by themselves.
