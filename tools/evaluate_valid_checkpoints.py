#!/usr/bin/env python3
"""Evaluate saved checkpoints on validation HR-MAE without touching test data."""

import argparse
import contextlib
import glob
import io
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config
from dataset import data_loader
from neural_methods import trainer


LOADER_BY_DATASET = {
    "BUAA": data_loader.BUAALoader.BUAALoader,
    "TokyoTech": data_loader.TokyoTechLoader.TokyoTechLoader,
    "COHFACE": data_loader.COHFACELoader.COHFACELoader,
}

TRAINER_BY_MODEL = {
    "PhysFormer": trainer.PhysFormerTrainer.PhysFormerTrainer,
    "Tscan": trainer.TscanTrainer.TscanTrainer,
    "EfficientPhys": trainer.EfficientPhysTrainer.EfficientPhysTrainer,
    "RhythmFormer": trainer.RhythmFormerTrainer.RhythmFormerTrainer,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--metric",
        choices=("record_hr_mae", "hr_mae", "loss"),
        default="record_hr_mae",
        help="Validation criterion evaluated for every saved epoch.",
    )
    return parser.parse_args()


def epoch_from_path(path):
    match = re.search(r"_Epoch(\d+)\.pth$", path)
    if match is None:
        raise ValueError(f"Cannot parse epoch from checkpoint: {path}")
    return int(match.group(1))


def main():
    args = parse_args()
    os.environ["RPPG_SEED"] = str(args.seed)

    config = get_config(SimpleNamespace(config_file=args.config_file))
    config.defrost()
    config.TRAIN.MODEL_SELECTION_METRIC = args.metric
    config.freeze()

    dataset_name = config.VALID.DATA.DATASET
    model_name = config.MODEL.NAME
    if dataset_name not in LOADER_BY_DATASET:
        raise ValueError(f"Unsupported validation dataset: {dataset_name}")
    if model_name not in TRAINER_BY_MODEL:
        raise ValueError(f"Unsupported model: {model_name}")

    valid_dataset = LOADER_BY_DATASET[dataset_name](
        name="valid",
        data_path=config.VALID.DATA.DATA_PATH,
        config_data=config.VALID.DATA,
    )
    valid_loader = DataLoader(
        dataset=valid_dataset,
        num_workers=args.num_workers,
        batch_size=config.TRAIN.BATCH_SIZE,
        shuffle=False,
        persistent_workers=args.num_workers > 0,
    )

    # The trainer constructors only need the training-loader length to build a
    # scheduler. No training batch is read by this diagnostic.
    loaders = {"train": [None], "valid": valid_loader, "test": None}
    model_trainer = TRAINER_BY_MODEL[model_name](config, loaders)

    pattern = os.path.join(
        model_trainer.model_dir,
        model_trainer.model_file_name + "_Epoch*.pth",
    )
    checkpoints = sorted(glob.glob(pattern), key=epoch_from_path)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints matched: {pattern}")

    print("config,metric,epoch,value,checkpoint")
    for checkpoint in checkpoints:
        if hasattr(model_trainer, "_load_state_compatible"):
            model_trainer._load_state_compatible(checkpoint)
        else:
            state = torch.load(checkpoint, map_location=model_trainer.device)
            model_trainer.model.load_state_dict(state)
        model_trainer.model.eval()
        # Trainer validation prints progress bars; keep diagnostic output as CSV.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            value = float(model_trainer.valid(loaders))
        print(
            f"{os.path.basename(args.config_file)},{args.metric},"
            f"{epoch_from_path(checkpoint)},{value:.12f},{checkpoint}"
        )


if __name__ == "__main__":
    main()
