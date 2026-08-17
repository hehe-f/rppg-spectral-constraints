#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SKIP_DONE="${SKIP_DONE:-1}"
LOG_DIR="${LOG_DIR:-logs/buaa_improve_final_v3_test}"

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

run_python() {
  conda run --no-capture-output -n "$CONDA_ENV" python "$@"
}

log_line() {
  mkdir -p "$LOG_DIR"
  echo "$1" | tee -a "$LOG_DIR/_run.log"
}

run_python tools/prepare_buaa_improve_final_v3_test.py --check-only
mapfile -t CONFIGS < <(
  find configs/train_configs/buaa_improve_final_v3_test -maxdepth 1 \
    -type f -name 'FINAL_*_TEST_seed[012].yaml' -print | sort
)
if [[ "${#CONFIGS[@]}" -ne 6 ]]; then
  echo "Expected 6 frozen held-out configs, found ${#CONFIGS[@]}" >&2
  exit 1
fi

nvidia-smi -L >/dev/null
run_python -c 'import torch; assert torch.cuda.is_available(); print("CUDA preflight:", torch.cuda.get_device_name(0))'

log_line "==== $(date '+%F %T') BUAA IMPROVE FINAL V3 HELDOUT START ===="
for cfg in "${CONFIGS[@]}"; do
  run_id="$(basename "$cfg" .yaml)"
  seed="${run_id##*seed}"
  log="$LOG_DIR/${run_id}.log"
  if [[ "$SKIP_DONE" == "1" ]] && grep -q "DONE ${run_id}" "$LOG_DIR/_run.log" 2>/dev/null; then
    log_line "SKIP ${run_id}"
    continue
  fi
  log_line "==== $(date '+%F %T') RUN ${run_id} cfg=${cfg} ===="
  run_python main.py --config_file "$cfg" --seed "$seed" 2>&1 \
    | tee -a "$log" \
    | tee -a "$LOG_DIR/_run.log"
  log_line "==== $(date '+%F %T') DONE ${run_id} ===="
done
log_line "==== $(date '+%F %T') BUAA IMPROVE FINAL V3 HELDOUT FINISHED ===="
log_line "No further hyperparameter tuning is permitted from these results."
