#!/usr/bin/env bash
set -euo pipefail

# One-shot Test evaluation for checkpoints frozen by validation HR-MAE.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SEED="${SEED:-0}"
SKIP_DONE="${SKIP_DONE:-1}"
LOG_DIR="${LOG_DIR:-logs/final_subjectwise_cv_test}"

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

run_python tools/prepare_final_cv_test.py --seed "$SEED" --check-only

mapfile -t CONFIGS < <(find configs/train_configs/final_cv_test -maxdepth 1 -type f -name "*_seed${SEED}.yaml" -print | sort)
if [[ "${#CONFIGS[@]}" -ne 39 ]]; then
  echo "Expected 39 frozen Test configs, found ${#CONFIGS[@]}" >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "No NVIDIA GPU detected. Refusing to start final Test evaluation." >&2
  exit 2
fi
run_python -c 'import torch; assert torch.cuda.is_available(); print("CUDA preflight:", torch.cuda.get_device_name(0))'

log_line "==== $(date '+%F %T') FINAL CV TEST START seed=$SEED ===="
for cfg in "${CONFIGS[@]}"; do
  run_id="$(basename "$cfg" .yaml)"
  log="$LOG_DIR/${run_id}.log"
  if [[ "$SKIP_DONE" == "1" ]] && grep -q "DONE ${run_id}" "$LOG_DIR/_run.log" 2>/dev/null; then
    log_line "SKIP ${run_id}"
    continue
  fi
  log_line "==== $(date '+%F %T') RUN ${run_id} cfg=${cfg} ===="
  run_python main.py --config_file "$cfg" --seed "$SEED" 2>&1 \
    | tee -a "$log" \
    | tee -a "$LOG_DIR/_run.log"
  log_line "==== $(date '+%F %T') DONE ${run_id} ===="
done
log_line "==== $(date '+%F %T') FINAL CV TEST FINISHED ===="

