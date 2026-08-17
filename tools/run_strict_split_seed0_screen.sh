#!/usr/bin/env bash
set -euo pipefail

# Nine-run seed0 screen for the subject-disjoint 60/20/20 protocol.
# This script refuses to train unless a usable CUDA device is detected.
# Safe no-GPU validation:
#   DRY_RUN=1 bash tools/run_strict_split_seed0_screen.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

CONDA_ENV="${CONDA_ENV:-rppg311}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_DONE="${SKIP_DONE:-1}"
SEED="${SEED:-0}"
LOG_DIR="${LOG_DIR:-logs/strict_split_seed0_screen}"

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

CONFIGS=(
  "configs/train_configs/strict_split/STRICT602020_BUAA_PHYSFORMER_BASELINE.yaml"
  "configs/train_configs/strict_split/STRICT602020_BUAA_PHYSFORMER_ORIGINAL_OURS.yaml"
  "configs/train_configs/strict_split/STRICT602020_BUAA_PHYSFORMER_FREQ_PSD.yaml"
  "configs/train_configs/strict_split/STRICT602020_BUAA_TSCAN_BASELINE.yaml"
  "configs/train_configs/strict_split/STRICT602020_BUAA_TSCAN_ORIGINAL_OURS.yaml"
  "configs/train_configs/strict_split/STRICT602020_BUAA_TSCAN_FREQ_PSD_MID.yaml"
  "configs/train_configs/strict_split/STRICT602020_TOKYOTECH_PHYSFORMER_BASELINE.yaml"
  "configs/train_configs/strict_split/STRICT602020_TOKYOTECH_PHYSFORMER_ORIGINAL_OURS.yaml"
  "configs/train_configs/strict_split/STRICT602020_TOKYOTECH_PHYSFORMER_FREQ_PSD.yaml"
)

run_python() {
  if command -v conda >/dev/null 2>&1; then
    conda run --no-capture-output -n "$CONDA_ENV" python "$@"
  else
    python "$@"
  fi
}

log_line() {
  mkdir -p "$LOG_DIR"
  echo "$1" | tee -a "$LOG_DIR/_run.log"
}

python tools/prepare_strict_split_filelists.py --check-only

for cfg in "${CONFIGS[@]}"; do
  if [[ ! -f "$cfg" ]]; then
    echo "Missing strict config: $cfg" >&2
    exit 1
  fi
done

if [[ "$DRY_RUN" != "1" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "No NVIDIA GPU detected. Refusing to start training." >&2
    echo "Use DRY_RUN=1 for a no-GPU configuration check." >&2
    exit 2
  fi
  run_python -c 'import torch; assert torch.cuda.is_available(), "torch.cuda.is_available() is False"; print("CUDA preflight:", torch.cuda.get_device_name(0))'
fi

log_line "==== $(date '+%F %T') STRICT 60/20/20 SEED${SEED} SCREEN START dry_run=${DRY_RUN} ===="

for cfg in "${CONFIGS[@]}"; do
  run_id="$(basename "$cfg" .yaml)_seed${SEED}"
  log="$LOG_DIR/${run_id}.log"

  if [[ "$SKIP_DONE" == "1" ]] && grep -q "DONE ${run_id}" "$LOG_DIR/_run.log" 2>/dev/null; then
    log_line "SKIP ${run_id}"
    continue
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    log_line "DRY_RUN python main.py --config_file ${cfg} --seed ${SEED}"
    continue
  fi

  log_line "==== $(date '+%F %T') RUN ${run_id} cfg=${cfg} ===="
  run_python main.py --config_file "$cfg" --seed "$SEED" 2>&1 \
    | tee -a "$log" \
    | tee -a "$LOG_DIR/_run.log"
  log_line "==== $(date '+%F %T') DONE ${run_id} ===="
done

log_line "==== $(date '+%F %T') STRICT 60/20/20 SEED${SEED} SCREEN FINISHED ===="
