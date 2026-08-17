#!/usr/bin/env python3
"""Freeze validation-selected checkpoints and generate one-shot CV test configs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_config


TRAIN_LOG_DIR = ROOT / "logs/final_subjectwise_cv_trainvalid"
SOURCE_MANIFEST = ROOT / "results/final_cv_config_manifest.csv"
LOCK_MANIFEST = ROOT / "results/final_cv_checkpoint_manifest_seed0.csv"
TEST_CONFIG_DIR = ROOT / "configs/train_configs/final_cv_test"
TEST_LOG_ROOT = "runs/final_subjectwise_cv_test"
BEST_RE = re.compile(
    r"best trained epoch:\s*(\d+)\s*,\s*min_val_loss:\s*([-+0-9.eE]+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate an existing lock manifest/config set without rewriting it.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def yaml_quote(value: str) -> str:
    return '"' + value.replace("\\", "/").replace('"', '\\"') + '"'


def build_rows(seed: int) -> list[dict[str, str]]:
    if not SOURCE_MANIFEST.exists():
        raise FileNotFoundError(SOURCE_MANIFEST)
    run_log = (TRAIN_LOG_DIR / "_run.log").read_text(
        encoding="utf-8", errors="replace"
    )

    with SOURCE_MANIFEST.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    if len(source_rows) != 39:
        raise ValueError(f"Expected 39 source configs, found {len(source_rows)}")

    locked: list[dict[str, str]] = []
    for row in source_rows:
        config_rel = Path(row["config_path"])
        config_path = ROOT / config_rel
        run_id = f"{config_path.stem}_seed{seed}"
        train_log_rel = Path("logs/final_subjectwise_cv_trainvalid") / f"{run_id}.log"
        train_log = ROOT / train_log_rel

        if f"DONE {run_id}" not in run_log:
            raise RuntimeError(f"Training is not marked DONE: {run_id}")
        if not train_log.exists():
            raise FileNotFoundError(train_log)
        matches = BEST_RE.findall(train_log.read_text(encoding="utf-8", errors="replace"))
        if not matches:
            raise RuntimeError(f"No final best epoch found in {train_log}")
        best_epoch, valid_hr_mae = matches[-1]

        cfg = get_config(SimpleNamespace(config_file=str(config_path)))
        if str(cfg.TRAIN.MODEL_SELECTION_METRIC).lower() != "hr_mae":
            raise ValueError(f"Unexpected model selection metric: {config_rel}")
        if bool(cfg.TRAIN.RUN_TEST_AFTER_TRAIN):
            raise ValueError(f"Training config was not Train/Valid-only: {config_rel}")
        if float(cfg.TEST.DATA.PREPROCESS.STYLE_AUG.PROB) != 0.0:
            raise ValueError(f"Test style augmentation is enabled: {config_rel}")
        if not str(cfg.TEST.DATA.FILE_LIST_PATH).endswith("_test.csv"):
            raise ValueError(f"Unexpected Test file list: {cfg.TEST.DATA.FILE_LIST_PATH}")

        checkpoint_rel = (
            Path(cfg.MODEL.MODEL_DIR)
            / f"{cfg.TRAIN.MODEL_FILE_NAME}_seed{seed}_Epoch{best_epoch}.pth"
        )
        checkpoint = ROOT / checkpoint_rel
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        # Loading on CPU catches truncated or invalid checkpoint files before Test is opened.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(state, dict) or not state:
            raise ValueError(f"Invalid checkpoint state dict: {checkpoint}")
        del state

        with (ROOT / cfg.TEST.DATA.FILE_LIST_PATH).open(
            newline="", encoding="utf-8"
        ) as handle:
            test_chunks = sum(1 for _ in csv.DictReader(handle))

        test_config_rel = (
            Path("configs/train_configs/final_cv_test")
            / f"{config_path.stem}_TEST_seed{seed}.yaml"
        )
        locked.append(
            {
                "protocol": row["protocol"],
                "dataset": row["dataset"],
                "model": row["model"],
                "fold": row["fold"],
                "variant": row["variant"],
                "seed": str(seed),
                "best_epoch": best_epoch,
                "valid_hr_mae": valid_hr_mae,
                "checkpoint": checkpoint_rel.as_posix(),
                "checkpoint_sha256": sha256_file(checkpoint),
                "train_log": train_log_rel.as_posix(),
                "source_config": config_rel.as_posix(),
                "test_config": test_config_rel.as_posix(),
                "test_file_list": str(cfg.TEST.DATA.FILE_LIST_PATH),
                "test_chunks": str(test_chunks),
            }
        )
    return locked


def write_test_config(row: dict[str, str]) -> None:
    source_name = Path(row["source_config"]).name
    path = ROOT / row["test_config"]
    text = f"""# Auto-generated by tools/prepare_final_cv_test.py
# One-shot Test config; checkpoint selected exclusively by validation HR-MAE.
BASE: ['../final_cv/{source_name}']

TOOLBOX_MODE: "only_test"

TEST:
  METRICS: ['MAE', 'RMSE', 'MAPE', 'Pearson', 'SNR']
  DATA:
    DO_PREPROCESS: False
    PREPROCESS:
      STYLE_AUG:
        PROB: 0.0

INFERENCE:
  MODEL_PATH: {yaml_quote(row['checkpoint'])}
  EVALUATION_METHOD: "FFT"

LOG:
  PATH: {yaml_quote(TEST_LOG_ROOT)}
"""
    path.write_text(text, encoding="utf-8")


def write_manifest(rows: list[dict[str, str]]) -> None:
    LOCK_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_existing(expected: list[dict[str, str]]) -> None:
    if not LOCK_MANIFEST.exists():
        raise FileNotFoundError(LOCK_MANIFEST)
    with LOCK_MANIFEST.open(newline="", encoding="utf-8") as handle:
        actual = list(csv.DictReader(handle))
    if actual != expected:
        raise RuntimeError(
            "Checkpoint lock manifest differs from current validation-selected state."
        )
    for row in actual:
        config_path = ROOT / row["test_config"]
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        cfg = get_config(SimpleNamespace(config_file=str(config_path)))
        if cfg.TOOLBOX_MODE != "only_test":
            raise ValueError(f"Not an only_test config: {config_path}")
        if Path(cfg.INFERENCE.MODEL_PATH).as_posix() != row["checkpoint"]:
            raise ValueError(f"Checkpoint mismatch in {config_path}")
        if str(cfg.TEST.DATA.FILE_LIST_PATH) != row["test_file_list"]:
            raise ValueError(f"Test file-list mismatch in {config_path}")
        if float(cfg.TEST.DATA.PREPROCESS.STYLE_AUG.PROB) != 0.0:
            raise ValueError(f"Test augmentation enabled in {config_path}")


def main() -> None:
    args = parse_args()
    rows = build_rows(args.seed)
    if args.check_only:
        check_existing(rows)
        print(f"Validated frozen Test manifest: {len(rows)} entries")
        print("Checkpoint hashes, Test file lists, and only_test configs all match.")
        return

    TEST_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for old in TEST_CONFIG_DIR.glob("*.yaml"):
        old.unlink()
    for row in rows:
        write_test_config(row)
    write_manifest(rows)
    check_existing(rows)
    print(f"Frozen checkpoints: {len(rows)}")
    print(f"Manifest: {LOCK_MANIFEST.relative_to(ROOT)}")
    print(f"Test configs: {TEST_CONFIG_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
