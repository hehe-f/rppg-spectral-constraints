#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOG_DIR="${LOG_DIR:-logs/cohface_checkpoint_selection_audit}"
mkdir -p "$LOG_DIR"

export CUDA_VISIBLE_DEVICES PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

run_one() {
  local variant="$1"
  local seed="$2"
  local cfg="$3"
  local log="$LOG_DIR/${variant}_seed${seed}_loss.csv.log"
  if grep -q ',loss,4,' "$log" 2>/dev/null; then
    echo "SKIP ${variant} seed${seed}"
    return
  fi
  echo "RUN ${variant} seed${seed}"
  conda run --no-capture-output -n "$CONDA_ENV" python tools/evaluate_valid_checkpoints.py \
    --config-file "$cfg" --seed "$seed" --metric loss 2>&1 | tee "$log"
  grep -q ',loss,4,' "$log"
}

run_one baseline 0 configs/train_configs/rhythmformer_crossdataset_seed0/COHFACE_RHYTHMFORMER_BASELINE.yaml
run_one style 0 configs/train_configs/rhythmformer_cohface_style_v1/COHFACE_RHYTHMFORMER_FREQPSD_LIGHTAUG_P025_E5.yaml
for seed in 1 2; do
  run_one baseline "$seed" configs/train_configs/rhythmformer_cohface_style_v1_multiseed/COHFACE_RHYTHMFORMER_BASELINE_E5.yaml
  run_one style "$seed" configs/train_configs/rhythmformer_cohface_style_v1_multiseed/COHFACE_RHYTHMFORMER_FREQPSD_LIGHTAUG_P025_E5.yaml
done

echo "COHFACE checkpoint-selection loss audit complete."
