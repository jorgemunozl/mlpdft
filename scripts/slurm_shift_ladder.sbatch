#!/bin/bash
# One shift-ladder node on one GPU of a SLURM cluster (runbook:
# assets/runs/run_shift_ladder_slurm.md). Submit from the repository root:
#   sbatch --account=<account> --partition=<gpu partition> \
#     --export=ALL,NODE_ENV=configs/shift_ladder/nodes/L500-s1.env,RUN_ID=L500-s1 \
#     scripts/slurm_shift_ladder.sbatch
# Needs internet on the compute node (uv packages, the private dataset, the
# results upload) and a Hugging Face token in ~/.hf_token (chmod 600). The
# token is read into the environment here and never printed.
#SBATCH --job-name=shift-ladder
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
: "${NODE_ENV:?pass NODE_ENV with --export}"
: "${RUN_ID:?pass RUN_ID with --export}"
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
[ -f scripts/run_shift_ladder.sh ] || { echo "submit from the repository root" >&2; exit 2; }
token_file=${HF_TOKEN_FILE:-$HOME/.hf_token}
[ -r "$token_file" ] || { echo "missing $token_file (Hugging Face token)" >&2; exit 2; }
HF_TOKEN=$(<"$token_file")
export HF_TOKEN
# uv in the user's home if the cluster has none (one-time download).
if ! command -v uv >/dev/null && [ -x "$HOME/.local/bin/uv" ]; then
  export PATH="$HOME/.local/bin:$PATH"
fi
# Stop starting new steps 30 min before the job's time limit, so a node that
# runs out of time still has every finished arm group uploaded.
if [ -z "${DEADLINE_MINUTES:-}" ]; then
  limit=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o 'TimeLimit=[^ ]*' | cut -d= -f2 || true)
  if [[ $limit =~ ^(([0-9]+)-)?([0-9]+):([0-9]+):([0-9]+)$ ]]; then
    minutes=$(( ${BASH_REMATCH[2]:-0} * 1440 + 10#${BASH_REMATCH[3]} * 60 + 10#${BASH_REMATCH[4]} ))
    DEADLINE_MINUTES=$(( minutes > 60 ? minutes - 30 : minutes ))
    export DEADLINE_MINUTES
  fi
fi
echo "job $SLURM_JOB_ID on $(hostname): $NODE_ENV as $RUN_ID, commit $(git rev-parse --short HEAD), deadline ${DEADLINE_MINUTES:-none} min"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
exec bash scripts/run_shift_ladder.sh
