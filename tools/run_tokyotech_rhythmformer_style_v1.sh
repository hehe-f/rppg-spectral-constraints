#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SEED="${SEED:-0}"
SKIP_DONE="${SKIP_DONE:-1}"
LOG_DIR="${LOG_DIR:-logs/rhythmformer_tokyotech_style_v1}"

export CUDA_VISIBLE_DEVICES PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

run_python() { conda run --no-capture-output -n "$CONDA_ENV" python "$@"; }
log_line() { mkdir -p "$LOG_DIR"; echo "$1" | tee -a "$LOG_DIR/_run.log"; }

run_python tools/prepare_rhythmformer_crossdataset_seed0.py --dataset TokyoTech --check-only

CONFIGS=(
  configs/train_configs/rhythmformer_tokyotech_style_v1/TOKYOTECH_RHYTHMFORMER_FREQPSD_LIGHTAUG_P025_E10.yaml
  configs/train_configs/rhythmformer_tokyotech_style_v1/TOKYOTECH_RHYTHMFORMER_FREQPSD_LIGHTAUG_P050_E10.yaml
)

log_line "==== $(date '+%F %T') TOKYOTECH RHYTHMFORMER LIGHT STYLE TRAIN/VALID START seed=${SEED} ===="
for cfg in "${CONFIGS[@]}"; do
  run_id="$(basename "$cfg" .yaml)_seed${SEED}"
  log="$LOG_DIR/${run_id}.log"
  if [[ "$SKIP_DONE" == "1" ]] && grep -q "DONE ${run_id}" "$LOG_DIR/_run.log" 2>/dev/null; then
    log_line "SKIP ${run_id}"
    continue
  fi
  log_line "==== $(date '+%F %T') RUN ${run_id} cfg=${cfg} ===="
  run_python main.py --config_file "$cfg" --seed "$SEED" 2>&1 \
    | tee -a "$log" \
    | tee -a "$LOG_DIR/_run.log"
  grep -q "STYLE_AUG:" "$log" || exit 3
  grep -q "PROB: 0.25\|PROB: 0.5" "$log" || exit 4
  grep -q "best trained epoch:" "$log" || exit 5
  grep -q "Train/Valid-only run complete; test evaluation was intentionally skipped." "$log" || exit 6
  if grep -q "===Testing===\|FFT MAE" "$log"; then
    echo "Unexpected Test evaluation in $run_id" >&2
    exit 7
  fi
  log_line "==== $(date '+%F %T') DONE ${run_id} ===="
done
log_line "==== $(date '+%F %T') TOKYOTECH RHYTHMFORMER LIGHT STYLE TRAIN/VALID FINISHED seed=${SEED} ===="

