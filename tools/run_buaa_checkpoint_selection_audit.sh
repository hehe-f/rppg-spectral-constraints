#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOG_DIR="${LOG_DIR:-logs/buaa_checkpoint_selection_audit}"
mkdir -p "$LOG_DIR"

export CUDA_VISIBLE_DEVICES PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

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

for seed in 0 1 2; do
  run_one baseline "$seed" configs/train_configs/rhythmformer_buaa_seed0/BUAA_RHYTHMFORMER_BASELINE_CACHED.yaml
  run_one freq_psd "$seed" configs/train_configs/rhythmformer_buaa_seed0/BUAA_RHYTHMFORMER_FREQ_PSD.yaml
done

echo "BUAA checkpoint-selection loss audit complete."
