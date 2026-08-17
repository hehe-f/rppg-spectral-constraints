#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SEEDS="${SEEDS:-0 1 2}"
DRY_RUN="${DRY_RUN:-1}"
SKIP_DONE="${SKIP_DONE:-1}"
LOG_DIR="${LOG_DIR:-logs/buaa_improve_final_v3_train}"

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

run_python tools/prepare_buaa_improve_final_v3.py --check-only
mapfile -t CONFIGS < <(
  find configs/train_configs/buaa_improve_final_v3 -maxdepth 1 \
    -type f -name 'FINAL_*.yaml' -print | sort
)
if [[ "${#CONFIGS[@]}" -ne 2 ]]; then
  echo "Expected 2 frozen final configs, found ${#CONFIGS[@]}" >&2
  exit 1
fi

if [[ "$DRY_RUN" != "1" ]]; then
  nvidia-smi -L >/dev/null
  run_python -c 'import torch; assert torch.cuda.is_available(); print("CUDA preflight:", torch.cuda.get_device_name(0))'
fi

log_line "==== $(date '+%F %T') BUAA IMPROVE FINAL V3 TRAINVALID START dry_run=$DRY_RUN seeds=$SEEDS ===="
for seed in $SEEDS; do
  for cfg in "${CONFIGS[@]}"; do
    run_id="$(basename "$cfg" .yaml)_seed${seed}"
    log="$LOG_DIR/${run_id}.log"
    if [[ "$SKIP_DONE" == "1" ]] && grep -q "DONE ${run_id}" "$LOG_DIR/_run.log" 2>/dev/null; then
      log_line "SKIP ${run_id}"
      continue
    fi
    if [[ "$DRY_RUN" == "1" ]]; then
      log_line "DRY_RUN python main.py --config_file $cfg --seed $seed"
      continue
    fi
    log_line "==== $(date '+%F %T') RUN ${run_id} cfg=$cfg ===="
    run_python main.py --config_file "$cfg" --seed "$seed" 2>&1 \
      | tee -a "$log" \
      | tee -a "$LOG_DIR/_run.log"
    log_line "==== $(date '+%F %T') DONE ${run_id} ===="
  done
done
log_line "==== $(date '+%F %T') BUAA IMPROVE FINAL V3 TRAINVALID FINISHED ===="
log_line "Held-out subjects 10--13 were not evaluated during training."
