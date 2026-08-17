#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SEED="${SEED:-0}"
SKIP_DONE="${SKIP_DONE:-1}"
LOG_DIR="${LOG_DIR:-logs/rhythmformer_tokyotech_tune_v1}"

export CUDA_VISIBLE_DEVICES PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

run_python() { conda run --no-capture-output -n "$CONDA_ENV" python "$@"; }
log_line() { mkdir -p "$LOG_DIR"; echo "$1" | tee -a "$LOG_DIR/_run.log"; }

CHECKPOINT="final_model_release/PURE_cross_RhythmFormer.pth"
CACHE="PreprocessedData/TOKYOTECH_RHYTHMFORMER_STD160_128_FP16"
FILELIST_DIR="PreprocessedData/DataFileLists/rhythmformer_crossdataset_seed0"
EXPECTED_BLOB="64a2218d1dae31d79a7c149ad6d59443c728d679"

[[ -f "$CHECKPOINT" ]] || { echo "Missing $CHECKPOINT" >&2; exit 2; }
[[ "$(git hash-object "$CHECKPOINT")" == "$EXPECTED_BLOB" ]] || {
  echo "Official RhythmFormer checkpoint hash mismatch" >&2
  exit 3
}
[[ -d "$CACHE" ]] || { echo "Missing cached data: $CACHE" >&2; exit 7; }
for split in train valid test; do
  list="$FILELIST_DIR/TOKYOTECH_RHYTHMFORMER_STD160_128_FP16_fold01_${split}.csv"
  [[ -s "$list" ]] || { echo "Missing locked file list: $list" >&2; exit 8; }
done

run_python tools/prepare_rhythmformer_crossdataset_seed0.py --dataset TokyoTech --check-only
run_python -c 'import timm, torch; from neural_methods.model.RhythmFormer import RhythmFormer; assert torch.cuda.is_available(); print("RhythmFormer preflight:", timm.__version__, torch.cuda.get_device_name(0), sum(p.numel() for p in RhythmFormer().parameters()))'

CONFIGS=(
  configs/train_configs/rhythmformer_tokyotech_tune_v1/TOKYOTECH_RHYTHMFORMER_BASELINE_E10.yaml
  configs/train_configs/rhythmformer_tokyotech_tune_v1/TOKYOTECH_RHYTHMFORMER_FREQ010_PSD025_E10.yaml
  configs/train_configs/rhythmformer_tokyotech_tune_v1/TOKYOTECH_RHYTHMFORMER_FREQ010_PSD050_E10.yaml
  configs/train_configs/rhythmformer_tokyotech_tune_v1/TOKYOTECH_RHYTHMFORMER_FREQ005_PSD050_E10.yaml
  configs/train_configs/rhythmformer_tokyotech_tune_v1/TOKYOTECH_RHYTHMFORMER_FREQ010_PSD100_E10.yaml
)

log_line "==== $(date '+%F %T') TOKYOTECH RHYTHMFORMER TRAIN/VALID TUNE V1 START seed=${SEED} ===="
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
  grep -q "Loaded RhythmFormer initialization checkpoint" "$log" || exit 4
  grep -q "best trained epoch:" "$log" || exit 5
  grep -q "Train/Valid-only run complete; test evaluation was intentionally skipped." "$log" || exit 6
  if grep -q "===Testing===\|FFT MAE" "$log"; then
    echo "Unexpected Test evaluation in $run_id" >&2
    exit 9
  fi
  log_line "==== $(date '+%F %T') DONE ${run_id} ===="
done
log_line "==== $(date '+%F %T') TOKYOTECH RHYTHMFORMER TRAIN/VALID TUNE V1 FINISHED seed=${SEED} ===="

