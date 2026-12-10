#!/usr/bin/env bash
# Prepare a checkout for shift-ladder jobs on compute nodes without internet
# (runbook: assets/runs/run_shift_ladder_slurm.md). Run once on the login node
# from the repository root; re-running it is safe. It
#   1. installs the locked environment (.venv) with uv;
#   2. downloads the private dataset at the pinned DATA_REVISION into
#      staged/data-<revision>/ and verifies its checksums;
#   3. fetches the foundation model into src/mlpdft/outputs/<model>/.
# Jobs then run with OFFLINE=1 (the SLURM script's default) and copy the
# staged dataset instead of downloading it. The Hugging Face token is read
# from ~/.hf_token (or HF_TOKEN_FILE, or HF_TOKEN) and never printed.
set -euo pipefail
[ -f scripts/run_shift_ladder.sh ] || { echo "run from the repository root" >&2; exit 2; }
token_file=${HF_TOKEN_FILE:-$HOME/.hf_token}
if [ -r "$token_file" ]; then
  HF_TOKEN=$(<"$token_file")
fi
: "${HF_TOKEN:?no Hugging Face token: write it to ~/.hf_token (chmod 600)}"
export HF_TOKEN
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
if ! command -v uv >/dev/null && [ -x "$HOME/.local/bin/uv" ]; then
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null || { echo "uv not found: install it first (see the runbook)" >&2; exit 2; }

# Every settings file a cluster job may use must pin the same dataset.
envs=(configs/shift_ladder/nodes/*.env configs/shift_ladder/smoke_cluster.env)
pins=$(for f in "${envs[@]}"; do
  bash -c 'set -a; source "$1"; printf "%s %s\n" "${DATA_REPO:?}" "${DATA_REVISION:?}"' _ "$f"
done | sort -u)
if [ "$(wc -l <<< "$pins")" -ne 1 ]; then
  printf 'the settings files pin different datasets:\n%s\n' "$pins" >&2
  exit 1
fi
read -r data_repo data_revision <<< "$pins"
staged="$PWD/staged/data-$data_revision"

echo "== install (uv sync --locked --no-dev)"
uv sync --locked --no-dev
py="$PWD/.venv/bin/python"

echo "== dataset $data_repo @ ${data_revision:0:10} -> ${staged#"$PWD"/}"
mkdir -p "$staged"
"$py" - "$data_repo" "$data_revision" "$staged" <<'EOF'
import hashlib, json, os, sys
from huggingface_hub import snapshot_download
repo, revision, folder = sys.argv[1:4]
snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, local_dir=folder)
manifest = json.load(open(os.path.join(folder, "manifest.json")))
for name, meta in manifest["sets"].items():
    digest = hashlib.sha256(open(os.path.join(folder, f"{name}.extxyz"), "rb").read()).hexdigest()
    if digest != meta["sha256"]:
        raise SystemExit(f"{name}: checksum mismatch")
with open(os.path.join(folder, "STAGED_REVISION"), "w") as handle:
    handle.write(f"{repo} {revision}\n")
print(f"dataset {revision[:10]}: {len(manifest['sets'])} sets verified")
EOF

echo "== foundation model"
"$py" - <<'EOF'
from huggingface_hub import snapshot_download
from mlpdft.constants import MODEL_REGISTRY, OUTPUTS_DIR
key = "mace_omat_medium"  # uq_compare's default --model-key
spec = MODEL_REGISTRY[key]
if not spec.path.is_file():
    snapshot_download(repo_id=spec.hf_id, repo_type="model", local_dir=str(OUTPUTS_DIR / key))
if not spec.path.is_file() or spec.path.stat().st_size == 0:
    raise SystemExit(f"foundation model missing after download: {spec.path}")
print(f"model {key}: {spec.path.stat().st_size / 2**20:.0f} MiB at {spec.path}")
EOF

echo "OK: environment synced, dataset ${data_revision:0:10} staged and verified, foundation model present; submit jobs with OFFLINE=1 (the default of scripts/slurm_shift_ladder.sbatch)"
