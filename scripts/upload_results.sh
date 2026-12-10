#!/usr/bin/env bash
# Upload finished shift-ladder runs to RESULTS_REPO from a host with internet
# (the login node, after offline jobs). Run from the repository root:
#   bash scripts/upload_results.sh              # every run_outputs/*/train
#   bash scripts/upload_results.sh L500-s1 ...  # only these run ids
# Each run_outputs/<run id>/train goes to <RESULTS_REPO>/<run id>, without
# checkpoints or .pt files, as the jobs' own upload does. RESULTS_REPO comes
# from configs/shift_ladder/smoke_cluster.env unless set. The Hugging Face
# token is read from ~/.hf_token (or HF_TOKEN_FILE) and never printed.
set -euo pipefail
[ -f scripts/run_shift_ladder.sh ] || { echo "run from the repository root" >&2; exit 2; }
token_file=${HF_TOKEN_FILE:-$HOME/.hf_token}
if [ -r "$token_file" ]; then
  HF_TOKEN=$(<"$token_file")
fi
: "${HF_TOKEN:?no Hugging Face token: write it to ~/.hf_token (chmod 600)}"
export HF_TOKEN
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
if [ -z "${RESULTS_REPO:-}" ]; then
  RESULTS_REPO=$(bash -c 'source configs/shift_ladder/smoke_cluster.env; printf %s "${RESULTS_REPO:?}"')
fi
export RESULTS_REPO
py="$PWD/.venv/bin/python"
[ -x "$py" ] || { echo "no .venv: run scripts/stage_offline.sh first" >&2; exit 2; }

if (( $# )); then
  ids=("$@")
else
  ids=()
  for dir in run_outputs/*/train; do
    [ -d "$dir" ] && ids+=("$(basename "$(dirname "$dir")")")
  done
fi
(( ${#ids[@]} )) || { echo "no run_outputs/*/train to upload" >&2; exit 1; }

uploaded=() failed=()
for id in "${ids[@]}"; do
  folder="run_outputs/$id/train"
  if [ ! -d "$folder" ]; then
    echo "skip $id: no $folder"
    failed+=("$id")
    continue
  fi
  if [ -f "run_outputs/$id/run.log" ]; then
    cp "run_outputs/$id/run.log" "$folder/run.log"  # the job's full log, as online runs upload it
  fi
  if "$py" - "$folder" "$id" <<'PY'
import os, sys
from huggingface_hub import HfApi
folder, path = sys.argv[1], sys.argv[2]
api = HfApi()
repo = os.environ["RESULTS_REPO"]
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
info = api.upload_folder(repo_id=repo, repo_type="model", folder_path=folder, path_in_repo=path,
                         commit_message=f"run {path}", ignore_patterns=["**/checkpoints/**", "**/*.pt"])
print(f"uploaded {folder} to {repo}/{path} at revision {info.oid}")
PY
  then
    uploaded+=("$id")
  else
    failed+=("$id")
  fi
done
printf 'uploaded: %s\n' "${uploaded[*]:-none}"
printf 'not uploaded: %s\n' "${failed[*]:-none}"
(( ${#failed[@]} == 0 ))
