#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SEEDS="${SEEDS:-1 2}"
SKIP_DONE="${SKIP_DONE:-1}"
LOG_DIR="${LOG_DIR:-logs/rhythmformer_tokyotech_tune_v1_multiseed}"

export CUDA_VISIBLE_DEVICES PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

run_python() { conda run --no-capture-output -n "$CONDA_ENV" python "$@"; }
log_line() { mkdir -p "$LOG_DIR"; echo "$1" | tee -a "$LOG_DIR/_run.log"; }

CHECKPOINT="final_model_release/PURE_cross_RhythmFormer.pth"
EXPECTED_BLOB="64a2218d1dae31d79a7c149ad6d59443c728d679"
[[ -f "$CHECKPOINT" ]] || { echo "Missing $CHECKPOINT" >&2; exit 2; }
[[ "$(git hash-object "$CHECKPOINT")" == "$EXPECTED_BLOB" ]] || exit 3
run_python tools/prepare_rhythmformer_crossdataset_seed0.py --dataset TokyoTech --check-only

CONFIGS=(
  configs/train_configs/rhythmformer_tokyotech_tune_v1/TOKYOTECH_RHYTHMFORMER_BASELINE_E10.yaml
  configs/train_configs/rhythmformer_tokyotech_tune_v1/TOKYOTECH_RHYTHMFORMER_FREQ010_PSD100_E10.yaml
)

log_line "==== $(date '+%F %T') TOKYOTECH RHYTHMFORMER LOCKED MULTISEED TRAIN/VALID START seeds=${SEEDS} ===="
for seed in $SEEDS; do
  for cfg in "${CONFIGS[@]}"; do
    run_id="$(basename "$cfg" .yaml)_seed${seed}"
    log="$LOG_DIR/${run_id}.log"
    if [[ "$SKIP_DONE" == "1" ]] && grep -q "DONE ${run_id}" "$LOG_DIR/_run.log" 2>/dev/null; then
      log_line "SKIP ${run_id}"
      continue
    fi
    log_line "==== $(date '+%F %T') RUN ${run_id} cfg=${cfg} ===="
    run_python main.py --config_file "$cfg" --seed "$seed" 2>&1 \
      | tee -a "$log" \
      | tee -a "$LOG_DIR/_run.log"
    grep -q "Loaded RhythmFormer initialization checkpoint" "$log" || exit 4
    grep -q "best trained epoch:" "$log" || exit 5
    grep -q "Train/Valid-only run complete; test evaluation was intentionally skipped." "$log" || exit 6
    if grep -q "===Testing===\|FFT MAE" "$log"; then
      echo "Unexpected Test evaluation in $run_id" >&2
      exit 7
    fi
    log_line "==== $(date '+%F %T') DONE ${run_id} ===="
  done
done
log_line "==== $(date '+%F %T') TOKYOTECH RHYTHMFORMER LOCKED MULTISEED TRAIN/VALID FINISHED seeds=${SEEDS} ===="

