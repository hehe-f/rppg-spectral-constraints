#!/usr/bin/env python3
"""Resolve and validate every locked final-CV YAML without loading any data."""

from __future__ import annotations

import csv
import sys
from argparse import Namespace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "results" / "final_cv_config_manifest.csv"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import get_config


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            "Run tools/prepare_final_subjectwise_cv.py before validation."
        )
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 39:
        raise RuntimeError(f"Expected 39 configs, found {len(rows)}")

    for row in rows:
        config_path = REPO_ROOT / row["config_path"]
        cfg = get_config(Namespace(config_file=str(config_path)))
        expected_freq = float(row["freq_prior_weight"])
        expected_style = float(row["style_aug_prob"])

        if cfg.TRAIN.MODEL_SELECTION_METRIC != "hr_mae":
            raise RuntimeError(f"Wrong selection metric: {config_path}")
        if bool(cfg.TRAIN.RUN_TEST_AFTER_TRAIN):
            raise RuntimeError(f"Test-after-train must be disabled: {config_path}")
        if float(cfg.TRAIN.LOSS.FREQ_PRIOR_WEIGHT) != expected_freq:
            raise RuntimeError(f"Wrong frequency weight: {config_path}")
        if float(cfg.TRAIN.LOSS.PSD_ALIGN_WEIGHT) != 0.0:
            raise RuntimeError(f"PSD must be disabled: {config_path}")
        if float(cfg.TRAIN.DATA.PREPROCESS.STYLE_AUG.PROB) != expected_style:
            raise RuntimeError(f"Wrong Train style probability: {config_path}")
        if float(cfg.VALID.DATA.PREPROCESS.STYLE_AUG.PROB) != 0.0:
            raise RuntimeError(f"Valid augmentation must be disabled: {config_path}")
        if float(cfg.TEST.DATA.PREPROCESS.STYLE_AUG.PROB) != 0.0:
            raise RuntimeError(f"Test augmentation must be disabled: {config_path}")
        if cfg.TRAIN.DATA.DO_PREPROCESS:
            raise RuntimeError(f"Train preprocessing must be disabled: {config_path}")
        if cfg.VALID.DATA.DO_PREPROCESS:
            raise RuntimeError(f"Valid preprocessing must be disabled: {config_path}")
        if cfg.TEST.DATA.DO_PREPROCESS:
            raise RuntimeError(f"Test preprocessing must be disabled: {config_path}")

        for split_name, cfg_data in (
            ("train", cfg.TRAIN.DATA),
            ("valid", cfg.VALID.DATA),
            ("test", cfg.TEST.DATA),
        ):
            list_path = Path(cfg_data.FILE_LIST_PATH)
            resolved = list_path if list_path.is_absolute() else REPO_ROOT / list_path
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"Missing {split_name} file list for {config_path}: {resolved}"
                )

        init_path = Path(cfg.TRAIN.INIT_MODEL_PATH)
        resolved_init = init_path if init_path.is_absolute() else REPO_ROOT / init_path
        if not resolved_init.is_file():
            raise FileNotFoundError(
                f"Missing PURE pretrained checkpoint for {config_path}: {resolved_init}"
            )

    print(f"Resolved configs: {len(rows)}")
    print("Model selection: hr_mae for all configs")
    print("PSD alignment: disabled for all configs")
    print("Valid/Test style augmentation: disabled for all configs")
    print("RUN_TEST_AFTER_TRAIN: false for all configs")
    print("Data loaders or Test outputs accessed: no")


if __name__ == "__main__":
    main()
