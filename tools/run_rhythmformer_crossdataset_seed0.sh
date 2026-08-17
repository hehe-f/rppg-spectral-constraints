#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SEED="${SEED:-0}"
SKIP_DONE="${SKIP_DONE:-1}"
LOG_DIR="${LOG_DIR:-logs/rhythmformer_crossdataset_seed0}"
DATASETS="${DATASETS:-TokyoTech COHFACE}"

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
[[ "$(git hash-object "$CHECKPOINT")" == "$EXPECTED_BLOB" ]] || {
  echo "Official RhythmFormer checkpoint hash mismatch" >&2
  exit 3
}

run_python -c 'import timm, torch; from neural_methods.model.RhythmFormer import RhythmFormer; assert torch.cuda.is_available(); print("RhythmFormer preflight:", timm.__version__, torch.cuda.get_device_name(0), sum(p.numel() for p in RhythmFormer().parameters()))'

preprocess_and_prepare() {
  local dataset="$1"
  local exp cfg
  if [[ "$dataset" == "TokyoTech" ]]; then
    exp="TOKYOTECH_RHYTHMFORMER_STD160_128_FP16"
    cfg="configs/infer_configs/TOKYOTECH_RHYTHMFORMER_PREPROCESS_ONLY.yaml"
  else
    exp="COHFACE_RHYTHMFORMER_STD160_128_FP16"
    cfg="configs/infer_configs/COHFACE_RHYTHMFORMER_PREPROCESS_ONLY.yaml"
  fi
  local full_list="PreprocessedData/DataFileLists/rhythmformer_crossdataset_seed0/${exp}_0.0_1.0.csv"
  if [[ ! -s "$full_list" ]]; then
    log_line "==== $(date '+%F %T') PREPROCESS ${dataset} cfg=${cfg} ===="
    run_python main.py --config_file "$cfg" --seed "$SEED" 2>&1 \
      | tee -a "$LOG_DIR/${dataset}_preprocess.log" \
      | tee -a "$LOG_DIR/_run.log"
  else
    log_line "SKIP existing full cache list: ${full_list}"
  fi
  run_python tools/prepare_rhythmformer_crossdataset_seed0.py --dataset "$dataset"
  run_python tools/prepare_rhythmformer_crossdataset_seed0.py --dataset "$dataset" --check-only
}

run_dataset() {
  local dataset="$1"
  local tag
  tag="$(echo "$dataset" | tr '[:lower:]' '[:upper:]')"
  local configs=(
    "configs/train_configs/rhythmformer_crossdataset_seed0/${tag}_RHYTHMFORMER_BASELINE.yaml"
    "configs/train_configs/rhythmformer_crossdataset_seed0/${tag}_RHYTHMFORMER_FREQ_PSD.yaml"
  )
  for cfg in "${configs[@]}"; do
    local run_id log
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
    grep -q "FFT MAE" "$log" || exit 6
    log_line "==== $(date '+%F %T') DONE ${run_id} ===="
  done
}

log_line "==== $(date '+%F %T') RHYTHMFORMER CROSS-DATASET SEED${SEED} START datasets=${DATASETS} ===="
for dataset in $DATASETS; do
  preprocess_and_prepare "$dataset"
  run_dataset "$dataset"
done
log_line "==== $(date '+%F %T') RHYTHMFORMER CROSS-DATASET SEED${SEED} FINISHED datasets=${DATASETS} ===="
