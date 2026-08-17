#!/usr/bin/env python3
"""Validate 3- and 6-channel on-the-fly style augmentation behavior."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config
from dataset.data_loader.BUAALoader import BUAALoader
from dataset.data_loader.BaseLoader import _apply_style_aug_clip


def first_input(file_list):
    table = pd.read_csv(file_list)
    return str(table.iloc[0]["input_files"])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-file",
        default="configs/train_configs/strict_split/STRICT602020_BUAA_TSCAN_ORIGINAL_OURS.yaml",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = get_config(SimpleNamespace(config_file=args.config_file))
    config.defrost()
    config.TRAIN.DATA.PREPROCESS.STYLE_AUG.PROB = 1.0
    config.freeze()

    tscan_path = first_input(config.TRAIN.DATA.FILE_LIST_PATH)
    tscan_clip = np.load(tscan_path)
    assert tscan_clip.ndim == 4 and tscan_clip.shape[-1] == 6, tscan_clip.shape

    np.random.seed(123)
    augmented = _apply_style_aug_clip(
        tscan_clip,
        config.TRAIN.DATA.PREPROCESS.STYLE_AUG,
    )
    group0_delta = float(np.mean(np.abs(augmented[..., :3] - tscan_clip[..., :3])))
    group1_delta = float(np.mean(np.abs(augmented[..., 3:] - tscan_clip[..., 3:])))
    assert augmented.shape == tscan_clip.shape
    assert np.isfinite(augmented).all()
    assert group0_delta > 0.0 and group1_delta > 0.0

    # Exercise the real Dataset.__getitem__ dispatch, including the 6-channel gate.
    dataset = BUAALoader(
        name="train",
        data_path=config.TRAIN.DATA.DATA_PATH,
        config_data=config.TRAIN.DATA,
    )
    np.random.seed(123)
    loaded_augmented = dataset[0][0]
    loaded_original = np.transpose(tscan_clip, (0, 3, 1, 2)).astype(np.float32)
    assert loaded_augmented.shape == loaded_original.shape
    loader_delta = float(np.mean(np.abs(loaded_augmented - loaded_original)))
    assert loader_delta > 0.0

    # PROB=0 must remain bit-exact, which protects validation and testing.
    np.random.seed(123)
    unchanged = _apply_style_aug_clip(
        tscan_clip,
        config.VALID.DATA.PREPROCESS.STYLE_AUG,
    )
    assert np.array_equal(unchanged, tscan_clip)
    assert float(config.VALID.DATA.PREPROCESS.STYLE_AUG.PROB) == 0.0
    assert float(config.TEST.DATA.PREPROCESS.STYLE_AUG.PROB) == 0.0

    physformer_list = (
        "PreprocessedData/DataFileLists/"
        "BUAA_PHYSFORMER_DN160_128_0.0_0.6.csv"
    )
    physformer_clip = np.load(first_input(physformer_list))
    assert physformer_clip.ndim == 4 and physformer_clip.shape[-1] == 3
    np.random.seed(123)
    physformer_augmented = _apply_style_aug_clip(
        physformer_clip,
        config.TRAIN.DATA.PREPROCESS.STYLE_AUG,
    )
    physformer_delta = float(
        np.mean(np.abs(physformer_augmented - physformer_clip))
    )
    assert physformer_delta > 0.0

    print(
        "style augmentation validation passed:",
        f"tscan_shape={tscan_clip.shape}",
        f"group_deltas=({group0_delta:.6g},{group1_delta:.6g})",
        f"loader_delta={loader_delta:.6g}",
        f"physformer_delta={physformer_delta:.6g}",
        "valid_prob=0 test_prob=0",
    )


if __name__ == "__main__":
    main()
