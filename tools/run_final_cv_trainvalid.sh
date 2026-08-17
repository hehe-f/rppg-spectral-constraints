#!/usr/bin/env bash
set -euo pipefail

# Locked final subject-wise CV Train/Valid runner.
# The generated configs all set RUN_TEST_AFTER_TRAIN=False, so no Test loader is
# constructed. Default behavior is a CPU-safe dry-run:
#   bash tools/run_final_cv_trainvalid.sh
# Actual GPU training requires:
#   DRY_RUN=0 SEEDS="0 1 2" bash tools/run_final_cv_trainvalid.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DRY_RUN="${DRY_RUN:-1}"
SKIP_DONE="${SKIP_DONE:-1}"
SEEDS="${SEEDS:-0}"
LOG_DIR="${LOG_DIR:-logs/final_subjectwise_cv_trainvalid}"

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

run_python() {
  if command -v conda >/dev/null 2>&1; then
    conda run --no-capture-output -n "$CONDA_ENV" python "$@"
  else
    python "$@"
  fi
}

log_line() {
  mkdir -p "$LOG_DIR"
  echo "$1" | tee -a "$LOG_DIR/_run.log"
}

python tools/prepare_final_subjectwise_cv.py --check-only
run_python tools/validate_final_cv_configs.py

mapfile -t CONFIGS < <(find configs/train_configs/final_cv -maxdepth 1 -type f -name '*.yaml' -print | sort)
if [[ "${#CONFIGS[@]}" -ne 39 ]]; then
  echo "Expected 39 final-CV configs, found ${#CONFIGS[@]}" >&2
  exit 1
fi

if [[ "$DRY_RUN" != "1" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "No NVIDIA GPU detected. Refusing to start training." >&2
    exit 2
  fi
  run_python -c 'import torch; assert torch.cuda.is_available(), "torch.cuda.is_available() is False"; print("CUDA preflight:", torch.cuda.get_device_name(0))'
fi

log_line "==== $(date '+%F %T') FINAL CV TRAINVALID START dry_run=$DRY_RUN seeds=$SEEDS ===="

for seed in $SEEDS; do
  for cfg in "${CONFIGS[@]}"; do
    run_id="$(basename "$cfg" .yaml)_seed${seed}"
    log="$LOG_DIR/${run_id}.log"

    if [[ "$SKIP_DONE" == "1" ]] && grep -q "DONE ${run_id}" "$LOG_DIR/_run.log" 2>/dev/null; then
      log_line "SKIP ${run_id}"
      continue
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
      log_line "DRY_RUN python main.py --config_file ${cfg} --seed ${seed}"
      continue
    fi

    log_line "==== $(date '+%F %T') RUN ${run_id} cfg=${cfg} ===="
    run_python main.py --config_file "$cfg" --seed "$seed" 2>&1 \
      | tee -a "$log" \
      | tee -a "$LOG_DIR/_run.log"
    log_line "==== $(date '+%F %T') DONE ${run_id} ===="
  done
done

log_line "==== $(date '+%F %T') FINAL CV TRAINVALID FINISHED ===="
log_line "Test evaluation was not run; every config has RUN_TEST_AFTER_TRAIN=False."
