#!/usr/bin/env bash
# The whole GPU campaign on a SLURM cluster, run from the login node
# (runbook: assets/runs/run_shift_ladder_slurm.md):
#
#   bash scripts/cluster_run.sh           # first time: asks for the account,
#                                         # partition and two tokens, stages,
#                                         # submits; later: uploads and reports
#   bash scripts/cluster_run.sh --watch   # the same every 30 min until all end
#   bash scripts/cluster_run.sh --restart # after a failed smoke check: stage and
#                                         # submit everything again
#
# First run: cancel the jobs that an earlier version of this script left in the
# queue (they trained with a weight penalty that outweighed the loss; ADR-0009,
# 2027-01-01), stage the environment, dataset and model (scripts/stage_offline.sh
# with the read token), submit the smoke check, and submit the 12 nodes so that
# they start only if the smoke check passes (SLURM cancels them otherwise). If
# staging fails nothing is submitted, and the next run stages again.
# Every run: upload each job that has ended (scripts/upload_results.sh with the
# upload token), resubmit a node that stopped before its end (it resumes; at
# most 3 attempts), and print a table. Repeating it is always safe.
# Settings may come from the environment instead of the prompts: ACCOUNT,
# PARTITION, GPU (SLURM GPU type, or "any"), HF_READ_TOKEN, HF_UPLOAD_TOKEN.
# State: run_outputs/cluster_run/. Tokens go to ~/.hf_token_read and
# ~/.hf_token (mode 600) and are never printed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f scripts/slurm_shift_ladder.sbatch ] || { echo "cannot find the repository root" >&2; exit 2; }

# Run ids: the node, and -wd0 for its recipe without weight decay. The suffix keeps
# the earlier version's folders in run_outputs/ from being taken for finished work.
NODES=(L1000-s1-wd0 L250-s1-wd0 L500-s1-wd0 L1536-s1-wd0 L250-s2-wd0 L500-s2-wd0 L1000-s2-wd0 L1536-s2-wd0
       L250-s3-wd0 L500-s3-wd0 L1000-s3-wd0 L1536-s3-wd0)
SMOKE=smoke-cluster-wd0
MAX_ATTEMPTS=3
state=run_outputs/cluster_run
jobs_file=$state/jobs-wd0.tsv   # run id, job id, attempt, log size at submission (tab-separated)
earlier_jobs=$state/jobs.tsv    # the same list of the earlier version
mkdir -p "$state/uploaded"
touch "$jobs_file"

watch=0 restart=0
case "${1:-}" in
  --watch) watch=1 ;;
  --restart) restart=1 ;;
  "") ;;
  *) echo "usage: bash scripts/cluster_run.sh [--watch | --restart]" >&2; exit 2 ;;
esac

# ---------- jobs of the earlier version ----------
if [ -s "$earlier_jobs" ]; then
  held=$(squeue -h -u "$(id -un)" -o "%i") || { echo "squeue failed; try again later" >&2; exit 1; }
  stale=$(cut -f2 "$earlier_jobs" | sort -u | grep -xF -f - <(printf '%s\n' "$held") || true)
  if [ -n "$stale" ]; then
    echo "== cancelling $(wc -l <<< "$stale") training jobs of the earlier version: $(xargs <<< "$stale")"
    # shellcheck disable=SC2086  # one argument per job
    scancel $stale || { echo "scancel failed; try again later" >&2; exit 1; }
  fi
  mv "$earlier_jobs" "$earlier_jobs.replaced"
fi

# ---------- settings, asked once and remembered ----------
settings=$state/settings.env
if [ -f "$settings" ]; then
  # shellcheck disable=SC1090
  source "$settings"
else
  [ -n "${ACCOUNT+x}" ] || read -rp "SLURM account (Enter if none): " ACCOUNT
  [ -n "${PARTITION+x}" ] || read -rp "SLURM partition with A40 GPUs (Enter for the default): " PARTITION
  if [ -z "${GPU:-}" ]; then
    gres=$(sinfo -h ${PARTITION:+-p "$PARTITION"} -o "%G" 2>/dev/null || true)
    for want in a40 a100; do
      GPU=$(grep -oiE "gpu:[^:,( ]*${want}[^:,( ]*" <<< "$gres" | head -n1 | cut -d: -f2 || true)
      [ -n "$GPU" ] && break
    done
    if [ -z "$GPU" ]; then
      printf 'GPU resources in this partition: %s\n' "${gres:-unknown}"
      read -rp "GPU type name of the A40 (the <name> in gpu:<name>:N; \"any\" if untyped): " GPU
    fi
  fi
  printf 'ACCOUNT=%q\nPARTITION=%q\nGPU=%q\n' "$ACCOUNT" "$PARTITION" "$GPU" > "$settings"
fi

save_token() {  # save_token <file> <variable> <prompt>
  local file=$1 var=$2 prompt=$3 value
  value=${!var-}
  if [ -z "$value" ] && [ -s "$file" ]; then
    return 0
  fi
  if [ -z "$value" ]; then
    read -rsp "$prompt: " value
    echo
  fi
  [[ $value == hf_* ]] || { echo "not a Hugging Face token (they start with hf_)" >&2; exit 2; }
  (umask 077 && printf '%s' "$value" > "$file")
}
save_token "$HOME/.hf_token_read" HF_READ_TOKEN "Read token (hf_..., not shown)"
save_token "$HOME/.hf_token" HF_UPLOAD_TOKEN "Upload token (hf_..., not shown)"

if [ "$GPU" = any ]; then gres_opt=--gres=gpu:1; else gres_opt="--gres=gpu:$GPU:1"; fi
sb=(sbatch --parsable "$gres_opt")
[ -n "$ACCOUNT" ] && sb+=(--account="$ACCOUNT")
[ -n "$PARTITION" ] && sb+=(--partition="$PARTITION")

# ---------- helpers ----------
latest() {  # latest <run id>: "<job id> <attempt> <log offset>" of its last submission, or nothing
  awk -F'\t' -v id="$1" '$1 == id {j = $2; a = $3; o = $4} END {if (j != "") print j, a, o + 0}' "$jobs_file"
}
submit() {  # submit <run id> <attempt> [sbatch options]: record and print the job id
  local id=$1 attempt=$2 env time job
  shift 2
  if [ "$id" = "$SMOKE" ]; then
    env=configs/shift_ladder/smoke_cluster.env time=01:00:00
  else
    env=configs/shift_ladder/nodes/${id%-wd0}.env time=12:00:00   # about 5.5 h on an A40
  fi
  job=$("${sb[@]}" --time="$time" "$@" --export="ALL,NODE_ENV=$env,RUN_ID=$id" \
    scripts/slurm_shift_ladder.sbatch)
  job=${job%%;*}
  [[ $job =~ ^[0-9]+$ ]] || { echo "sbatch did not return a job id for $id: $job" >&2; exit 1; }
  # The job appends to run_outputs/<id>/run.log; only what it writes counts.
  printf '%s\t%s\t%s\t%s\n' "$id" "$job" "$attempt" \
    "$(stat -c %s "run_outputs/$id/run.log" 2>/dev/null || echo 0)" >> "$jobs_file"
  echo "$job"
}
final_line() {  # final_line <run id> <prefix>: last line with that prefix written by its latest job
  local log=run_outputs/$1/run.log offset
  [ -f "$log" ] || return 0
  offset=$(latest "$1" | cut -d' ' -f3)
  tail -c +"$(( ${offset:-0} + 1 ))" "$log" | grep "^$2 " | tail -n1 \
    | cut -d' ' -f"$(( $(wc -w <<< "$2") + 1 ))"- || true
}
outcome() {  # outcome <run id>: done | failed: ... | stopped, for a job that has ended
  local failed notrun
  failed=$(final_line "$1" "failed:")
  notrun=$(final_line "$1" "not run:")
  if [ "$failed" = none ] && [ "$notrun" = none ]; then
    echo done
  elif [ -n "$failed" ] && [ "$failed" != none ]; then
    echo "failed: $failed"
  else
    echo stopped
  fi
}
upload() {  # upload <run id>: once per run id; prints yes, no or FAILED
  local id=$1
  if [ -f "$state/uploaded/$id" ]; then echo yes; return; fi
  if [ ! -d "run_outputs/$id/train" ]; then echo no; return; fi
  if bash scripts/upload_results.sh "$id" > "$state/upload-$id.log" 2>&1; then
    touch "$state/uploaded/$id"
    echo yes
  else
    echo "FAILED, see $state/upload-$id.log"
  fi
}

# ---------- one pass: submit what is missing, then report ----------
pass() {  # returns 0 once every job has a final state
  local active pending=0 id job new_job attempt sstate verdict up smoke smoke_job smoke_attempt
  # Jobs SLURM still holds, as "<job id> <state>"; asked again after every
  # submission, and a failed query stops the pass before anything is resubmitted.
  refresh() { active=$(squeue -h -u "$(id -un)" -o "%i %T") || { echo "squeue failed; try again later" >&2; exit 1; }; }
  slurm_state() { awk -v j="$1" '$1 == j && $2 !~ /^(COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE|PREEMPTED)$/ {print $2}' <<< "$active"; }

  # Smoke check
  if [ -z "$(latest "$SMOKE")" ]; then
    echo "== staging on the login node (a few minutes)"
    if ! command -v uv > /dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
      curl -LsSf https://astral.sh/uv/install.sh | sh   # installs to ~/.local/bin
    fi
    # set -e is off inside pass() (it runs as an if condition): stop explicitly.
    if ! HF_TOKEN_FILE="$HOME/.hf_token_read" bash scripts/stage_offline.sh; then
      printf '\nThe preparation failed, and no job was submitted. Send the requester the lines above.\n' >&2
      printf 'The same command tries again.\n' >&2
      exit 1
    fi
    echo "== submitting from commit $(git rev-parse --short HEAD) on GPU type $GPU"
    submit "$SMOKE" 1 > /dev/null
  fi
  refresh
  read -r smoke_job smoke_attempt _ <<< "$(latest "$SMOKE")"
  if [ -n "$(slurm_state "$smoke_job")" ]; then
    smoke=running
  else
    smoke=$(outcome "$SMOKE")
  fi

  # Nodes not submitted yet: wait for the smoke check, or start now if it passed
  for id in "${NODES[@]}"; do
    [ -z "$(latest "$id")" ] || continue
    if [ "$smoke" = running ]; then
      submit "$id" 1 --dependency="afterok:$smoke_job" --kill-on-invalid-dep=yes > /dev/null
    elif [ "$smoke" = done ]; then
      submit "$id" 1 > /dev/null
    fi
  done
  refresh

  printf '\n%-17s %-9s %-4s %-38s %s\n' run job try state uploaded
  for id in "$SMOKE" "${NODES[@]}"; do
    job="" attempt=""
    read -r job attempt _ <<< "$(latest "$id")"
    up=no
    if [ -z "$job" ]; then
      verdict="not submitted: smoke check did not pass"
    elif sstate=$(slurm_state "$job") && [ -n "$sstate" ]; then
      verdict=$(tr '[:upper:]' '[:lower:]' <<< "$sstate")
      [ "$id" != "$SMOKE" ] && [ "$smoke" = running ] && verdict="$verdict (waits for the smoke check)"
      pending=1
    else
      verdict=$(outcome "$id")
      if [ "$verdict" = stopped ] && [ "$id" != "$SMOKE" ] && [ "$smoke" = done ] \
          && (( attempt < MAX_ATTEMPTS )); then
        if new_job=$(submit "$id" $((attempt + 1))); then
          job=$new_job attempt=$((attempt + 1))
          verdict="stopped early, resubmitted"
        else
          verdict="stopped early, SLURM refused a new job"
        fi
        pending=1
      else
        [ "$verdict" = stopped ] && verdict="stopped, not resubmitted"
        if [ "$id" != "$SMOKE" ] && [ ! -f "run_outputs/$id/run.log" ] && [ "$smoke" != done ]; then
          verdict="cancelled: smoke check did not pass"
        fi
        up=$(upload "$id")
      fi
    fi
    printf '%-17s %-9s %-4s %-38s %s\n' "$id" "${job:--}" "${attempt:--}" "$verdict" "$up"
  done
  if [ "$smoke" != running ] && [ "$smoke" != done ]; then
    printf '\nThe smoke check did not pass: send the requester slurm-shift-ladder-%s.out\n' "$smoke_job"
  fi
  return "$pending"
}

if (( restart )) && [ -s "$jobs_file" ]; then
  held=$(squeue -h -u "$(id -un)" -o "%i") || { echo "squeue failed; try again later" >&2; exit 1; }
  if [ "$(outcome "$SMOKE")" = done ] || grep -qxFf <(cut -f2 "$jobs_file") <<< "$held"; then
    echo "nothing to restart: the smoke check passed, or jobs are still in the queue" >&2
    exit 1
  fi
  mv "$jobs_file" "$jobs_file.$(date +%Y%m%d-%H%M%S)"
  rm -f "$state/uploaded/$SMOKE"
  touch "$jobs_file"
fi

while true; do
  if pass; then
    printf '\nEvery job has ended. Send the requester this table.\n'
    exit 0
  fi
  if (( ! watch )); then
    printf '\nJobs are still queued or running. Run this again later; repeating it is safe.\n'
    exit 0
  fi
  sleep 1800
done
