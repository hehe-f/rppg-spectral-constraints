#!/usr/bin/env python3
"""Freeze final BUAA V3 TrainValid training before held-out reevaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_config


TRAINVALID = Path(
    "PreprocessedData/DataFileLists/buaa_physllm_aligned_final_v1/"
    "BUAA_PHYSFORMER_DN160_128_trainvalid.csv"
)
TEST = Path(
    "PreprocessedData/DataFileLists/buaa_physllm_aligned_final_v1/"
    "BUAA_PHYSFORMER_DN160_128_test.csv"
)
METHOD_EVIDENCE = ROOT / "results/buaa_improve_dev_v3_multiseed_eval_manifest.csv"
BASELINE_EVIDENCE = ROOT / "results/buaa_improve_dev_v3_baseline_eval_manifest.csv"
CONFIG_DIR = ROOT / "configs/train_configs/buaa_improve_final_v3"
MANIFEST = ROOT / "results/buaa_improve_final_v3_train_lock_manifest.csv"
LOCK_DOC = ROOT / "docs/buaa_improve_final_v3_lock.md"
FIXED_EPOCHS = 2
VARIANTS = {
    "PRETRAINED_BASELINE": {"freq": 0.0, "psd": 0.0},
    "FREQ010_PSD100": {"freq": 0.10, "psd": 1.00},
}


def read_paths(path: Path) -> list[str]:
    with (ROOT / path).open(newline="", encoding="utf-8-sig") as handle:
        paths = [row["input_files"].strip() for row in csv.DictReader(handle)]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError(f"Invalid file list: {path}")
    return paths


def record_id(item: str) -> int:
    match = re.fullmatch(r"(\d+)_input\d+\.npy", Path(item).name)
    if match is None:
        raise ValueError(f"Unexpected BUAA chunk: {item}")
    return int(match.group(1))


def subjects(paths: list[str]) -> set[int]:
    return {record_id(item) // 100 for item in paths}


def evidence_epochs(path: Path) -> list[int]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 9:
        raise ValueError(f"Expected 9 CV evidence rows: {path}")
    return [int(row["best_epoch"]) for row in rows]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def yaml_text(variant: str, freq: float, psd: float) -> str:
    slug = variant.lower()
    return f'''# Auto-generated and frozen by tools/prepare_buaa_improve_final_v3.py
# TrainValid-only stage. Held-out evaluation is generated only after all models finish.
BASE: ['../BUAA_BUAA_PHYSFORMER_FINETUNE_FROM_PURE_BASELINE.yaml']

TRAIN:
  EPOCHS: {FIXED_EPOCHS}
  MODEL_FILE_NAME: buaa_improve_final_v3_{slug}
  MODEL_SELECTION_METRIC: record_hr_mae
  RUN_TEST_AFTER_TRAIN: False
  LOSS:
    FREQ_PRIOR_WEIGHT: {freq:.2f}
    FREQ_BAND_LOW: 0.75
    FREQ_BAND_HIGH: 2.50
    PSD_ALIGN_WEIGHT: {psd:.2f}
    PSD_LOSS_TYPE: mse
  DATA:
    DO_PREPROCESS: False
    FILE_LIST_PATH: "{TRAINVALID.as_posix()}"
    BEGIN: 0.0
    END: 1.0
    PREPROCESS:
      STYLE_AUG:
        PROB: 0.0

VALID:
  DATA:
    DO_PREPROCESS: False
    FILE_LIST_PATH: "{TRAINVALID.as_posix()}"
    BEGIN: 0.0
    END: 1.0
    PREPROCESS:
      STYLE_AUG:
        PROB: 0.0

TEST:
  USE_LAST_EPOCH: True
  DATA:
    DO_PREPROCESS: False
    FILE_LIST_PATH: "{TEST.as_posix()}"
    BEGIN: 0.0
    END: 1.0
    PREPROCESS:
      STYLE_AUG:
        PROB: 0.0

LOG:
  PATH: "runs/buaa_improve_final_v3"
'''


def build_rows() -> list[dict[str, str]]:
    method_epochs = evidence_epochs(METHOD_EVIDENCE)
    baseline_epochs = evidence_epochs(BASELINE_EVIDENCE)
    for name, values in (("method", method_epochs), ("baseline", baseline_epochs)):
        if int(statistics.median(values)) != 1 or statistics.mode(values) != 1:
            raise RuntimeError(f"{name} CV no longer supports fixed epoch index 1: {values}")

    train_paths = read_paths(TRAINVALID)
    test_paths = read_paths(TEST)
    if subjects(train_paths) != set(range(1, 10)):
        raise ValueError("TrainValid subjects must be 1--9")
    if subjects(test_paths) != set(range(10, 14)):
        raise ValueError("Held-out subjects must be 10--13")
    if set(train_paths) & set(test_paths) or subjects(train_paths) & subjects(test_paths):
        raise ValueError("TrainValid/Test leakage")
    if len(train_paths) != 593 or len({record_id(item) for item in train_paths}) != 54:
        raise ValueError("Unexpected TrainValid scale")
    if len(test_paths) != 264 or len({record_id(item) for item in test_paths}) != 24:
        raise ValueError("Unexpected held-out scale")
    if any(record_id(item) % 100 not in set(range(5, 11)) for item in train_paths + test_paths):
        raise ValueError("Recording outside locked lux indices 5--10")
    missing = [item for item in train_paths + test_paths if not (ROOT / item).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing cached chunks: {missing[:3]}")

    rows: list[dict[str, str]] = []
    for variant, values in VARIANTS.items():
        config_path = (
            Path("configs/train_configs/buaa_improve_final_v3")
            / f"FINAL_{variant}.yaml"
        )
        rows.append(
            {
                "protocol": "buaa_improve_final_v3",
                "variant": variant,
                "fixed_epochs": str(FIXED_EPOCHS),
                "fixed_last_epoch_index": str(FIXED_EPOCHS - 1),
                "epoch_rule": "median_and_mode_of_9_cv_best_epochs",
                "cv_best_epoch_indices": "|".join(
                    str(value)
                    for value in (baseline_epochs if variant == "PRETRAINED_BASELINE" else method_epochs)
                ),
                "freq_prior_weight": str(values["freq"]),
                "psd_align_weight": str(values["psd"]),
                "style_aug_prob": "0.0",
                "trainvalid_file_list": TRAINVALID.as_posix(),
                "heldout_file_list": TEST.as_posix(),
                "trainvalid_subjects": "1|2|3|4|5|6|7|8|9",
                "heldout_subjects": "10|11|12|13",
                "config_path": config_path.as_posix(),
            }
        )
    return rows


def validate_configs(rows: list[dict[str, str]]) -> None:
    for row in rows:
        path = ROOT / row["config_path"]
        cfg = get_config(SimpleNamespace(config_file=str(path)))
        if int(cfg.TRAIN.EPOCHS) != FIXED_EPOCHS or not bool(cfg.TEST.USE_LAST_EPOCH):
            raise ValueError(f"Unfrozen epoch rule: {path}")
        if bool(cfg.TRAIN.RUN_TEST_AFTER_TRAIN):
            raise ValueError(f"Test-after-train enabled: {path}")
        if str(cfg.TRAIN.DATA.FILE_LIST_PATH) != TRAINVALID.as_posix():
            raise ValueError(f"Wrong TrainValid list: {path}")
        if str(cfg.TEST.DATA.FILE_LIST_PATH) != TEST.as_posix():
            raise ValueError(f"Wrong held-out list: {path}")
        if float(cfg.TRAIN.DATA.PREPROCESS.STYLE_AUG.PROB) != 0.0:
            raise ValueError(f"Style augmentation enabled: {path}")
        if float(cfg.TRAIN.LOSS.FREQ_PRIOR_WEIGHT) != float(row["freq_prior_weight"]):
            raise ValueError(f"Frequency mismatch: {path}")
        if float(cfg.TRAIN.LOSS.PSD_ALIGN_WEIGHT) != float(row["psd_align_weight"]):
            raise ValueError(f"PSD mismatch: {path}")
        init_path = ROOT / str(cfg.TRAIN.INIT_MODEL_PATH)
        if not init_path.exists():
            raise FileNotFoundError(init_path)


def write_manifest(rows: list[dict[str, str]]) -> None:
    enriched = []
    for row in rows:
        value = dict(row)
        value["config_sha256"] = sha256(ROOT / row["config_path"])
        enriched.append(value)
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(enriched[0]))
        writer.writeheader()
        writer.writerows(enriched)


def write_lock_doc(rows: list[dict[str, str]]) -> None:
    lines = [
        "# BUAA PhysFormer V3 最终复评锁定",
        "",
        "## 锁定依据",
        "",
        "三折×三 seed 开发结果中，Baseline 与本文方法最佳 epoch 索引的中位数和众数均为 1，因此最终 TrainValid 训练统一固定为 2 epochs（epoch 0--1），使用最后一个 epoch。该规则在当前 V3 打开受试者10--13之前确定。",
        "",
        "## 固定协议",
        "",
        "- TrainValid：受试者1--9，54条记录，593个chunk；",
        "- held-out复评：受试者10--13，24条记录，264个chunk；",
        "- 照度索引5--10（不低于10 lux）；",
        "- 两种方法均从同一 PURE PhysFormer checkpoint 初始化；",
        "- Baseline关闭频域先验、PSD对齐和风格增强；",
        "- 本文方法固定频域权重0.10、PSD权重1.00、风格增强关闭；",
        "- seed固定为0、1、2；所有6个模型训练完毕后才生成only-test配置。",
        "",
        "## 解释边界",
        "",
        "受试者10--13在项目历史实验中曾被评价过，因此本轮只能称为当前V3方案冻结后的held-out复评，不能声称它们在整个研究过程中从未被访问。本轮禁止依据复评结果再次修改权重、epoch、seed或候选。",
        "",
        "## 配置",
        "",
    ]
    for row in rows:
        lines.append(
            f"- `{row['variant']}`：`{row['config_path']}`，固定{row['fixed_epochs']} epochs。"
        )
    LOCK_DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    rows = build_rows()
    if not args.check_only:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        for old in CONFIG_DIR.glob("*.yaml"):
            old.unlink()
        for row in rows:
            values = VARIANTS[row["variant"]]
            (ROOT / row["config_path"]).write_text(
                yaml_text(row["variant"], values["freq"], values["psd"]),
                encoding="utf-8",
            )
        validate_configs(rows)
        write_manifest(rows)
        write_lock_doc(rows)
    else:
        validate_configs(rows)
        if not MANIFEST.exists() or not LOCK_DOC.exists():
            raise FileNotFoundError("Final lock artifacts are missing")
        with MANIFEST.open(newline="", encoding="utf-8") as handle:
            actual = list(csv.DictReader(handle))
        if len(actual) != 2:
            raise ValueError("Final lock manifest must contain two variants")
        for row in actual:
            if sha256(ROOT / row["config_path"]) != row["config_sha256"]:
                raise RuntimeError(f"Frozen config hash changed: {row['config_path']}")
    print("final_train_configs=2 seeds=0,1,2 total_runs=6 fixed_epochs=2")
    print("TrainValid=9S/54R/593C heldout=4S/24R/264C overlap=0")
    print("training_stage_reads_heldout=false")


if __name__ == "__main__":
    main()
