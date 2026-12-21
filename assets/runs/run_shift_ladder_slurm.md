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

From `mlpdft-gpu`, run `bash scripts/cluster_run.sh` about once a day. It
uploads the jobs that ended, resubmits stopped ones and prints the table.
Running it again is always safe. To let it do this by itself, run
`bash scripts/cluster_run.sh --watch` inside `tmux` or `screen`.

When it prints "Every job has ended", send Jorge the table. If it says the
smoke check did not pass, send the log file it names.
