#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOG_DIR="${LOG_DIR:-logs/rhythmformer_cohface_style_v1_valid_eval}"
VALID_LIST="PreprocessedData/DataFileLists/rhythmformer_crossdataset_seed0/COHFACE_RHYTHMFORMER_STD160_128_FP16_fold01_valid.csv"

export CUDA_VISIBLE_DEVICES PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

run_python() { conda run --no-capture-output -n "$CONDA_ENV" python "$@"; }
log_line() { mkdir -p "$LOG_DIR"; echo "$1" | tee -a "$LOG_DIR/_run.log"; }

CONFIGS=(configs/infer_configs/rhythmformer_cohface_style_v1_valid/*_VALID.yaml)
log_line "==== $(date '+%F %T') COHFACE RHYTHMFORMER VALID-ONLY TIEBREAK START ===="
for cfg in "${CONFIGS[@]}"; do
  run_id="$(basename "$cfg" .yaml)"
  log="$LOG_DIR/${run_id}.log"
  log_line "==== $(date '+%F %T') RUN ${run_id} ===="
  run_python main.py --config_file "$cfg" --seed 0 2>&1 \
    | tee "$log" \
    | tee -a "$LOG_DIR/_run.log"
  grep -q "File List Path ${VALID_LIST}" "$log" || exit 3
  if grep -q "fold01_test.csv" "$log"; then exit 4; fi
  grep -q "FFT SNR" "$log" || exit 5
  log_line "==== $(date '+%F %T') DONE ${run_id} ===="
done
log_line "==== $(date '+%F %T') COHFACE RHYTHMFORMER VALID-ONLY TIEBREAK FINISHED ===="

