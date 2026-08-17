#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SEEDS="${SEEDS:-0 1 2}"
SKIP_DONE="${SKIP_DONE:-1}"
LOG_DIR="${LOG_DIR:-logs/buaa_improve_final_v3_ablation_train}"

export CUDA_VISIBLE_DEVICES PYTHONUNBUFFERED=1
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

mapfile -t CONFIGS < <(find configs/train_configs/buaa_improve_final_v3_ablation -maxdepth 1 -type f -name 'FINAL_*_ONLY.yaml' -print | sort)
if [[ "${#CONFIGS[@]}" -ne 2 ]]; then
  echo "Expected two BUAA V3 ablation configs, found ${#CONFIGS[@]}" >&2
  exit 1
fi

nvidia-smi -L >/dev/null
run_python -c 'import torch; assert torch.cuda.is_available(); print("CUDA preflight:", torch.cuda.get_device_name(0))'

log_line "==== $(date '+%F %T') BUAA V3 COMPONENT ABLATION TRAIN START seeds=$SEEDS ===="
for seed in $SEEDS; do
  for cfg in "${CONFIGS[@]}"; do
    run_id="$(basename "$cfg" .yaml)_seed${seed}"
    log="$LOG_DIR/${run_id}.log"
    if [[ "$SKIP_DONE" == "1" ]] && grep -q "DONE ${run_id}" "$LOG_DIR/_run.log" 2>/dev/null; then
      log_line "SKIP ${run_id}"
      continue
    fi
    log_line "==== $(date '+%F %T') RUN ${run_id} cfg=${cfg} ===="
    run_python main.py --config_file "$cfg" --seed "$seed" 2>&1 | tee -a "$log" | tee -a "$LOG_DIR/_run.log"
    log_line "==== $(date '+%F %T') DONE ${run_id} ===="
  done
done
log_line "==== $(date '+%F %T') BUAA V3 COMPONENT ABLATION TRAIN FINISHED ===="
log_line "All weights, epochs, seeds and file lists were frozen before this run."
