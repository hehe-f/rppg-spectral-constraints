#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOG_DIR="${LOG_DIR:-logs/rhythmformer_cohface_style_ablation_test}"
mkdir -p "$LOG_DIR"

export CUDA_VISIBLE_DEVICES PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

for cfg in configs/infer_configs/rhythmformer_cohface_style_ablation/*_TEST.yaml; do
  run_id="$(basename "$cfg" .yaml)"
  seed="$(sed -n 's/.*SEED\([0-9]\)_TEST/\1/p' <<< "$run_id")"
  log="$LOG_DIR/${run_id}.log"
  if grep -q 'FFT MAE' "$log" 2>/dev/null; then
    echo "SKIP ${run_id}"
    continue
  fi
  echo "RUN ${run_id}"
  conda run --no-capture-output -n "$CONDA_ENV" python main.py --config_file "$cfg" --seed "$seed" 2>&1 \
    | tee "$log"
  grep -q 'FFT MAE' "$log"
done

echo "COHFACE Freq+PSD no-style frozen Test complete."
