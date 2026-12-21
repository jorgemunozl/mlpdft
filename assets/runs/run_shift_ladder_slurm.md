# GPU jobs on SLURM: one command

11 training jobs, one A40 GPU each, about 13.5 h each. One script does
everything from the login node: it prepares the environment, runs a 30-minute
smoke check, submits the 11 jobs (they start only if the check passes),
uploads each job when it ends, and resubmits a job that stopped early.

**You need** a SLURM account with A40 (48 GB) or A100 GPUs, internet on the
login node, about 10 GB on scratch, and the two tokens from Jorge.

## Start, once, on the login node

Use a folder separate from the QE jobs.

```bash
cd <scratch folder>
git clone https://github.com/jorgemunozl/mlpdft.git mlpdft-gpu
cd mlpdft-gpu
git checkout cluster-run-5
HF_READ_TOKEN=<read token> HF_UPLOAD_TOKEN=<upload token> bash scripts/cluster_run.sh
```

It asks for the SLURM account and partition, and ends with a table of the
jobs. If you already have a clone, run `git fetch --tags && git checkout
cluster-run-5` in it, then the last line.

## Then

The first command returns after a few minutes, and the jobs go on without you:

1. The smoke check waits in the queue, then runs for about 30 min.
2. If it passes, the 11 jobs start by themselves as GPUs become free, each
   for about 13.5 h. Depending on the queue, all 11 may take a few days.
3. The compute nodes have no internet, so results leave the cluster only when
   the script runs again on the login node.

So, from `mlpdft-gpu`, run `bash scripts/cluster_run.sh` about once a day.
Each time, it uploads every job that has ended, resubmits a job that ran out
of time (the new job continues where the old one stopped; at most 3 tries),
and prints a table such as:

```
run            job       try  state                                  uploaded
smoke-cluster  123456    1    done                                   yes
L250-s1        123457    1    running                                no
L500-s1        123470    2    stopped early, resubmitted             no
```

| State | Meaning | What to do |
|---|---|---|
| `pending`, `running` | waiting for a GPU, or training | nothing |
| `done` | finished; `yes` under uploaded | nothing |
| `stopped early, resubmitted` | ran out of time; a new job continues it | nothing |
| `failed: <name>` or `stopped, not resubmitted` | part of the job failed, or it ran out of time 3 times; what finished is uploaded | send Jorge the table |
| `cancelled` or `not submitted: smoke check did not pass` | the smoke check failed, so the 11 jobs did not run | send Jorge the log file the script names |
| `FAILED, see …` under uploaded | the upload did not go through | run the script again later; if it repeats, send that file |

Instead of running it once a day, you can leave it running: start `tmux`
(or `screen`), run `bash scripts/cluster_run.sh --watch`, and detach. It
checks every 30 min and stops by itself when every job has ended. If the
session is closed, start it again; nothing is lost.

Please do not `git pull`, delete `run_outputs/` (it holds the results and the
script's record of the jobs), or submit these jobs by hand.

Send Jorge the table when the first jobs show `done`, and again when the
script prints "Every job has ended".
