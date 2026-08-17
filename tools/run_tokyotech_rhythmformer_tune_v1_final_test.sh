#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOG_DIR="${LOG_DIR:-logs/rhythmformer_tokyotech_tune_v1_final_test}"

export CUDA_VISIBLE_DEVICES PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

run_python() { conda run --no-capture-output -n "$CONDA_ENV" python "$@"; }
log_line() { mkdir -p "$LOG_DIR"; echo "$1" | tee -a "$LOG_DIR/_run.log"; }

TEST_LIST="PreprocessedData/DataFileLists/rhythmformer_crossdataset_seed0/TOKYOTECH_RHYTHMFORMER_STD160_128_FP16_fold01_test.csv"
CONFIGS=(configs/infer_configs/rhythmformer_tokyotech_tune_v1_test/*_TEST.yaml)
[[ -s "$TEST_LIST" ]] || { echo "Missing Test list: $TEST_LIST" >&2; exit 2; }

log_line "==== $(date '+%F %T') TOKYOTECH RHYTHMFORMER LOCKED FINAL TEST START ===="
for cfg in "${CONFIGS[@]}"; do
  run_id="$(basename "$cfg" .yaml)"
  seed="$(sed -n 's/.*SEED\([0-9]\)_TEST/\1/p' <<< "$run_id")"
  log="$LOG_DIR/${run_id}.log"
  log_line "==== $(date '+%F %T') RUN ${run_id} cfg=${cfg} ===="
  run_python main.py --config_file "$cfg" --seed "$seed" 2>&1 \
    | tee "$log" \
    | tee -a "$LOG_DIR/_run.log"
  grep -q "File List Path ${TEST_LIST}" "$log" || exit 3
  grep -q "FFT MAE" "$log" || exit 4
  log_line "==== $(date '+%F %T') DONE ${run_id} ===="
done
log_line "==== $(date '+%F %T') TOKYOTECH RHYTHMFORMER LOCKED FINAL TEST FINISHED ===="

