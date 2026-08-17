#!/usr/bin/env python3
"""Lock final V3 checkpoints and only-test configs after all training finishes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_config


TRAIN_LOCK = ROOT / "results/buaa_improve_final_v3_train_lock_manifest.csv"
TRAIN_RUN_LOG = ROOT / "logs/buaa_improve_final_v3_train/_run.log"
CONFIG_DIR = ROOT / "configs/train_configs/buaa_improve_final_v3_test"
TEST_MANIFEST = ROOT / "results/buaa_improve_final_v3_test_lock_manifest.csv"
TEST_RUN_LOG = ROOT / "logs/buaa_improve_final_v3_test/_run.log"
OUTPUT_DIR = (
    "runs/buaa_improve_final_v3_test/BUAA_PHYSFORMER_DN160_128/"
    "saved_test_outputs"
)
SEEDS = (0, 1, 2)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def yaml_quote(value: str) -> str:
    return '"' + value.replace("\\", "/").replace('"', '\\"') + '"'


def build_rows() -> list[dict[str, str]]:
    with TRAIN_LOCK.open(newline="", encoding="utf-8") as handle:
        locked = list(csv.DictReader(handle))
    if {row["variant"] for row in locked} != {"PRETRAINED_BASELINE", "FREQ010_PSD100"}:
        raise ValueError("Unexpected final train lock")
    run_log = TRAIN_RUN_LOG.read_text(encoding="utf-8", errors="replace")
    rows: list[dict[str, str]] = []
    for lock in sorted(locked, key=lambda row: row["variant"]):
        source_config = ROOT / lock["config_path"]
        cfg = get_config(SimpleNamespace(config_file=str(source_config)))
        if int(cfg.TRAIN.EPOCHS) != 2 or not bool(cfg.TEST.USE_LAST_EPOCH):
            raise ValueError(f"Final epoch rule changed: {source_config}")
        if bool(cfg.TRAIN.RUN_TEST_AFTER_TRAIN):
            raise ValueError(f"Training evaluated held-out data: {source_config}")
        for seed in SEEDS:
            run_id = f"{source_config.stem}_seed{seed}"
            if f"DONE {run_id}" not in run_log:
                raise RuntimeError(f"Final training is not marked DONE: {run_id}")
            model_name = str(cfg.TRAIN.MODEL_FILE_NAME)
            if "_seed" not in model_name.lower():
                model_name += f"_seed{seed}"
            checkpoint = (
                Path(str(cfg.MODEL.MODEL_DIR))
                / f"{model_name}_Epoch{int(cfg.TRAIN.EPOCHS) - 1}.pth"
            )
            checkpoint_abs = ROOT / checkpoint
            if not checkpoint_abs.exists():
                raise FileNotFoundError(checkpoint_abs)
            eval_config = (
                Path("configs/train_configs/buaa_improve_final_v3_test")
                / f"FINAL_{lock['variant']}_TEST_seed{seed}.yaml"
            )
            output_pickle = (
                f"{OUTPUT_DIR}/{checkpoint.stem}_BUAA_outputs.pickle"
            )
            rows.append(
                {
                    "protocol": "buaa_improve_final_v3_heldout_reevaluation",
                    "variant": lock["variant"],
                    "seed": str(seed),
                    "fixed_epochs": lock["fixed_epochs"],
                    "checkpoint": checkpoint.as_posix(),
                    "checkpoint_sha256": sha256(checkpoint_abs),
                    "source_config": source_config.relative_to(ROOT).as_posix(),
                    "source_config_sha256": sha256(source_config),
                    "test_config": eval_config.as_posix(),
                    "heldout_file_list": lock["heldout_file_list"],
                    "heldout_subjects": lock["heldout_subjects"],
                    "heldout_records": "24",
                    "heldout_chunks": "264",
                    "output_pickle": output_pickle,
                }
            )
    return rows


def write_config(row: dict[str, str]) -> None:
    source_name = Path(row["source_config"]).name
    path = ROOT / row["test_config"]
    text = f'''# Auto-generated and checkpoint-locked held-out reevaluation.
BASE: ['../buaa_improve_final_v3/{source_name}']

TOOLBOX_MODE: "only_test"

TEST:
  METRICS: ['MAE', 'RMSE', 'Pearson']
  OUTPUT_SAVE_DIR: {yaml_quote(OUTPUT_DIR)}
  DATA:
    FILE_LIST_PATH: {yaml_quote(row['heldout_file_list'])}
    DO_PREPROCESS: False
    PREPROCESS:
      STYLE_AUG:
        PROB: 0.0

INFERENCE:
  MODEL_PATH: {yaml_quote(row['checkpoint'])}
  EVALUATION_METHOD: "FFT"

LOG:
  PATH: "runs/buaa_improve_final_v3_test"
'''
    path.write_text(text, encoding="utf-8")


def write_manifest(rows: list[dict[str, str]]) -> None:
    enriched = []
    for row in rows:
        value = dict(row)
        value["test_config_sha256"] = sha256(ROOT / row["test_config"])
        enriched.append(value)
    with TEST_MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(enriched[0]))
        writer.writeheader()
        writer.writerows(enriched)


def validate(rows: list[dict[str, str]]) -> None:
    if len(rows) != 6:
        raise ValueError(f"Expected 6 frozen test rows, found {len(rows)}")
    with TEST_MANIFEST.open(newline="", encoding="utf-8") as handle:
        actual = list(csv.DictReader(handle))
    if len(actual) != 6:
        raise ValueError("Frozen test manifest must contain six rows")
    expected = {(row["variant"], row["seed"]): row for row in rows}
    for row in actual:
        key = (row["variant"], row["seed"])
        if key not in expected:
            raise ValueError(f"Unexpected frozen test row: {key}")
        if sha256(ROOT / row["checkpoint"]) != row["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint changed: {row['checkpoint']}")
        if sha256(ROOT / row["source_config"]) != row["source_config_sha256"]:
            raise RuntimeError(f"Source config changed: {row['source_config']}")
        if sha256(ROOT / row["test_config"]) != row["test_config_sha256"]:
            raise RuntimeError(f"Test config changed: {row['test_config']}")
        cfg = get_config(SimpleNamespace(config_file=str(ROOT / row["test_config"])))
        if cfg.TOOLBOX_MODE != "only_test":
            raise ValueError(f"Not only_test: {row['test_config']}")
        if str(cfg.INFERENCE.MODEL_PATH) != row["checkpoint"]:
            raise ValueError(f"Checkpoint mismatch: {row['test_config']}")
        if str(cfg.TEST.DATA.FILE_LIST_PATH) != row["heldout_file_list"]:
            raise ValueError(f"Held-out list mismatch: {row['test_config']}")
        if float(cfg.TEST.DATA.PREPROCESS.STYLE_AUG.PROB) != 0.0:
            raise ValueError(f"Test augmentation enabled: {row['test_config']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    rows = build_rows()
    if not args.check_only:
        if TEST_RUN_LOG.exists() and "BUAA IMPROVE FINAL V3 HELDOUT START" in TEST_RUN_LOG.read_text(
            encoding="utf-8", errors="replace"
        ):
            raise RuntimeError("Held-out reevaluation has already started; refusing to relock")
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        for old in CONFIG_DIR.glob("*.yaml"):
            old.unlink()
        for row in rows:
            write_config(row)
        write_manifest(rows)
    validate(rows)
    print("locked_checkpoints=6 variants=2 seeds=0,1,2 fixed_epoch_index=1")
    print("heldout=subjects10--13 records=24 chunks=264")
    print("historically_accessed=true current_v3_relocked=true")


if __name__ == "__main__":
    main()
