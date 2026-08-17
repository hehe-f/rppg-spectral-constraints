#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
SEEDS="${SEEDS:-0 1 2}"
DRY_RUN="${DRY_RUN:-1}"
SKIP_DONE="${SKIP_DONE:-1}"
LOG_DIR="${LOG_DIR:-logs/buaa_audit_20260808/sensitivity}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

mkdir -p "$LOG_DIR"
log_line() { echo "$1" | tee -a "$LOG_DIR/_run.log"; }

"$PYTHON" tools/prepare_buaa_sensitivity_v1.py --check-only
mapfile -t CONFIGS < <(find configs/train_configs/buaa_audit_20260808/sensitivity -maxdepth 1 -type f -name '*.yaml' -print | sort)
if [[ "${#CONFIGS[@]}" -ne 10 ]]; then
  echo "Expected 10 configs, found ${#CONFIGS[@]}" >&2
  exit 1
fi

if [[ "$DRY_RUN" != "1" ]]; then
  nvidia-smi -L
  "$PYTHON" -c 'import torch; assert torch.cuda.is_available(); print("CUDA:", torch.cuda.get_device_name(0))'
fi

log_line "==== $(date '+%F %T') BUAA SENSITIVITY START dry_run=$DRY_RUN seeds=$SEEDS ===="
for seed in $SEEDS; do
  for cfg in "${CONFIGS[@]}"; do
    run_id="$(basename "$cfg" .yaml)_seed${seed}"
    log="$LOG_DIR/${run_id}.log"
    if [[ "$SKIP_DONE" == "1" ]] && grep -q "DONE ${run_id}" "$LOG_DIR/_run.log" 2>/dev/null; then
      log_line "SKIP ${run_id}"
      continue
    fi
    if [[ "$DRY_RUN" == "1" ]]; then
      log_line "DRY_RUN $PYTHON main.py --config_file $cfg --seed $seed"
      continue
    fi
    log_line "==== $(date '+%F %T') RUN ${run_id} ===="
    "$PYTHON" main.py --config_file "$cfg" --seed "$seed" 2>&1 | tee "$log"
    log_line "==== $(date '+%F %T') DONE ${run_id} ===="
  done
done
log_line "==== $(date '+%F %T') BUAA SENSITIVITY FINISHED ===="
