# shellcheck shell=bash
# Eval-only steps of scripts/run_shift_ladder.sh (sourced; the logic is in
# src/mlpdft/eval_only.py). Both are off unless the node settings name them:
#   EVAL_FROM_RUN       earlier run whose trained groups are evaluated again
#                       (folder in RESULTS_REPO); nothing is trained
#   EVAL_FROM_REVISION  optional RESULTS_REPO revision to download from
#   FOUNDATION_MODEL_SHA256  optional check of the zero-shot foundation model
#   EXTRA_SET_FILE, EXTRA_SET_NAME, EXTRA_SET_ROLE, EXTRA_SET_SHA256
#                       a set staged on the host, added to the dataset as
#                       <name>.extxyz with a shift role after its SHA-256 check

eval_only_enabled() { [[ -n ${EVAL_FROM_RUN:-} ]]; }

stage_extra_set() {  # stage_extra_set <python> <dataset folder>
  local py=$1 data=$2
  if [[ -z ${EXTRA_SET_FILE:-} ]]; then
    if [[ -n ${EXTRA_SET_NAME:-}${EXTRA_SET_ROLE:-}${EXTRA_SET_SHA256:-} ]]; then
      printf 'eval-only: EXTRA_SET_NAME/ROLE/SHA256 are set but EXTRA_SET_FILE is not\n' >&2
      return 3
    fi
    return 0
  fi
  local var
  for var in EXTRA_SET_NAME EXTRA_SET_ROLE EXTRA_SET_SHA256; do
    if [[ -z ${!var:-} ]]; then
      printf 'eval-only: EXTRA_SET_FILE is set but %s is not\n' "$var" >&2
      return 3
    fi
  done
  "$py" -m mlpdft.eval_only stage-extra-set --data-dir "$data" --file "$EXTRA_SET_FILE" \
    --name "$EXTRA_SET_NAME" --role "$EXTRA_SET_ROLE" --sha256 "$EXTRA_SET_SHA256"
}

prepare_eval_only() {  # prepare_eval_only <python> <train folder> <offline 0|1> <arm group...>
  local py=$1 train=$2 offline=$3 group
  shift 3
  local fetch=() foundation=()
  if [[ $offline == 1 ]]; then foundation+=(--offline); fi
  if [[ -n ${FOUNDATION_MODEL_SHA256:-} ]]; then foundation+=(--sha256 "$FOUNDATION_MODEL_SHA256"); fi
  "$py" -m mlpdft.eval_only foundation "${foundation[@]}" || return $?
  local gids=()
  for group in "$@"; do
    gids+=("${group//,/+}")  # the folder name run_shift_ladder.sh gives a group
    if [[ $group == zero-shot ]]; then
      "$py" -m mlpdft.eval_only zero-shot-group --train-dir "$train" || return $?
    else
      fetch+=("${group//,/+}")
    fi
  done
  if (( ${#fetch[@]} )); then
    if [[ $offline == 1 ]]; then
      "$py" -m mlpdft.eval_only check-groups --train-dir "$train" "${fetch[@]}" || return $?
    else
      "$py" -m mlpdft.eval_only fetch-run --run "$EVAL_FROM_RUN" ${EVAL_FROM_REVISION:+--revision "$EVAL_FROM_REVISION"} \
        --train-dir "$train" "${fetch[@]}" || return $?
    fi
  fi
  "$py" -m mlpdft.eval_only check-groups --train-dir "$train" "${gids[@]}"
}
