#!/usr/bin/env bash
set -euo pipefail

# This script creates a new environment; it never removes an existing one.
ENV_NAME="${1:-rppg-spectral}"

conda create -n "$ENV_NAME" python=3.8 pytorch=1.12.1 torchvision=0.13.1 \
  torchaudio=0.12.1 cudatoolkit=10.2 -c pytorch -y
conda run -n "$ENV_NAME" python -m pip install -r requirements.txt

echo "Environment '$ENV_NAME' is ready. Activate it with: conda activate $ENV_NAME"
