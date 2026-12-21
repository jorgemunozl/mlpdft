# GPU jobs on SLURM: 11 training jobs

11 independent jobs, one A40 GPU each, about 13.5 h each (limit 24 h). Code:
the fixed tag `cluster-run-4`.

**You need**
- a SLURM account with A40 (48 GB) or A100 GPUs; smaller cards run out of memory;
- internet on the login node (compute nodes need none);
- about 10 GB on a disk the compute nodes see (scratch);
- two Hugging Face tokens from Jorge: a read token for the private dataset and
  model, and an upload token for the results.

## 1. Set up, once, on the login node

Use a new folder, not the one of the QE jobs.

```bash
cd <scratch folder>
git clone https://github.com/jorgemunozl/mlpdft.git mlpdft-gpu
cd mlpdft-gpu
git checkout cluster-run-4
printf '%s' '<read token>'   > ~/.hf_token_read && chmod 600 ~/.hf_token_read
printf '%s' '<upload token>' > ~/.hf_token      && chmod 600 ~/.hf_token
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
HF_TOKEN_FILE=$HOME/.hf_token_read bash scripts/stage_offline.sh   # must end with a line starting "OK:"
sinfo -o "%P %G" | grep -i gpu     # the A40 type name, e.g. gpu:a40:4
```

If you already have a clone on `cluster-run-3`, run
`git fetch --tags && git checkout cluster-run-4 && HF_TOKEN_FILE=$HOME/.hf_token_read bash scripts/stage_offline.sh`
instead. Do not `git pull` while jobs are queued.

Then, in every new shell, from `mlpdft-gpu` (write the A40 type name from
`sinfo` in place of `a40` if it differs):

```bash
S="sbatch --account=<account> --partition=<gpu partition> --gres=gpu:a40:1"
SMOKE=configs/shift_ladder/smoke_cluster.env
```

## 2. Two quick checks

Skip them if they already passed on `cluster-run-3`.

```bash
$S --time=00:15:00 --export=ALL,NODE_ENV=$SMOKE,RUN_ID=setup-check,SETUP_ONLY=1 scripts/slurm_shift_ladder.sbatch
$S --time=01:00:00 --export=ALL,NODE_ENV=$SMOKE,RUN_ID=smoke-cluster scripts/slurm_shift_ladder.sbatch
```

| Check | Time | Its log `slurm-shift-ladder-<jobid>.out` must end with |
|---|---|---|
| setup-check | 2 min | `setup only: OK`, and the `GPU:` line names an A40 |
| smoke-cluster | 30 min | `failed: none` |

When the smoke job has ended, submit the same smoke line once more. Within a
few minutes that log must say `finished on an earlier attempt, kept` three
times and end with `failed: none`. This shows that a stopped job resumes. If
any check fails, send me the log and stop.

## 3. Submit the 11 jobs

```bash
for n in L250-s1 L500-s1 L1536-s1 L250-s2 L250-s3 L500-s2 L500-s3 \
         L1000-s2 L1000-s3 L1536-s2 L1536-s3; do
  $S --time=24:00:00 --export=ALL,NODE_ENV=configs/shift_ladder/nodes/$n.env,RUN_ID=$n scripts/slurm_shift_ladder.sbatch
done
```

If your queue caps the number of jobs, submit the first three first.

## 4. When a job ends

```bash
bash scripts/upload_results.sh <run id>     # e.g. L250-s1; ends with "not uploaded: none"
```

If the job was cut off, or its log ends with `failed:` followed by a name,
submit that one again with the same line from step 3. It keeps what finished
and redoes only the rest.

## 5. Tell me

Send the job ids, the last two lines of each upload, and any log whose last
line is `failed:` followed by a name. After reading the results I may ask
for one extra job.
