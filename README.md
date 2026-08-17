# Physiological Spectral Constraints for rPPG

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21977650.svg)](https://doi.org/10.5281/zenodo.21977650)

This repository contains the implementation, experiment configurations, and tabular results for **Physiological Spectral Constraints and Objective Alignment for Heart Rate Estimation from Remote Photoplethysmography**.

The method extends waveform-prediction rPPG backbones with:

- an out-of-band spectral energy penalty;
- normalized in-band power spectral density alignment;
- checkpoint selection based on validation heart rate mean absolute error; and
- representation-aware style augmentation for raw RGB inputs.

The implementation is derived from [Xiaosa-Egg/rPPG-Toolbox](https://github.com/Xiaosa-Egg/rPPG-Toolbox). The original license is retained in [LICENSE](LICENSE); see [THIRD_PARTY.md](THIRD_PARTY.md) for attribution and third-party notices.

## What is included

- `dataset/`, `neural_methods/`, `evaluation/`, and `unsupervised_methods/`: toolbox code plus the spectral-loss, model-selection, augmentation, and dataset-loader changes used in this work.
- `configs/`: frozen configurations for the reported BUAA-MIHR, TokyoTech-IBI, and COHFACE experiments, ablations, cross-validation, and sensitivity analyses.
- `tools/`: scripts for preparing split file lists, executing experiment groups, calculating statistics, and generating plots.
- `results/`: small CSV and LaTeX-table artifacts underlying the reported numerical results. See [results/README.md](results/README.md).

## What is intentionally excluded

No raw or preprocessed data, facial videos, physiological labels, pretrained weights, checkpoints, training logs, manuscript files, or manuscript figures are included. These files are either governed by their original data licenses, contain identifiable recordings, or are too large for source control. Dataset caches and all standard training outputs are excluded by [`.gitignore`](.gitignore).

## Installation

The reported experiments were run with Python 3.8, PyTorch 1.12.1, and CUDA 10.2. A CUDA-capable GPU is required for practical training.

```bash
conda env create -f environment.yml
conda activate rppg-spectral
```

Alternatively, `bash setup.sh` creates an environment named `rppg-spectral`; supplying a first argument selects another name. The script does not remove existing environments.

## Data and preprocessing

Obtain BUAA-MIHR, TokyoTech-IBI, and COHFACE directly from their respective data providers and comply with every dataset license, consent condition, and citation requirement. Do not upload the datasets, extracted frames, labels, or preprocessing caches to this repository.

This work uses research-specific subsets and protocols rather than redistributing complete copies of BUAA or TokyoTech. The expected layouts, subsets, and subject-disjoint splits are documented in [DATASETS.md](DATASETS.md). Set each YAML file's `DATA_PATH` to your local dataset location. `PreprocessedData/` is created locally and remains untracked.

Several frozen finetuning configurations refer to an initial checkpoint under `final_model_release/`. That directory is deliberately excluded. Obtain compatible upstream pretrained weights yourself, or set `INIT_MODEL_PATH` to an available checkpoint before training.

## Reproducing an experiment

1. Obtain the datasets and arrange them as described in [DATASETS.md](DATASETS.md).
2. Update `DATA_PATH`, `CACHED_PATH`, and, when applicable, `INIT_MODEL_PATH` in the selected YAML configuration.
3. Run preprocessing once with `DO_PREPROCESS: true` to create local arrays and file lists, then set it to `false` for the frozen train/validation/test stage.
4. Run the configuration from the repository root. For example:

```bash
python main.py --config_file configs/train_configs/buaa_improve_final_v3/FINAL_FREQ010_PSD100.yaml --seed 0
```

The `configs/train_configs/buaa_audit_20260808/` directory contains the five-fold BUAA protocol and spectral-distance/band-sensitivity configurations. Shell launchers in `tools/` are convenience wrappers; read and adapt their paths and resource settings before use.

## Citation

Please cite the associated manuscript when using this code. A machine-readable citation record is available in [CITATION.cff](CITATION.cff).

## Responsible use

This repository processes physiological signals from facial videos. Use only data collected with appropriate consent and within applicable institutional, legal, and dataset-license requirements. It is not a medical device and must not be used for diagnosis or clinical decision making without appropriate oversight.
