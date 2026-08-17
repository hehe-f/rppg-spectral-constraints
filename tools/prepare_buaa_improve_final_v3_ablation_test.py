#!/usr/bin/env python3
"""Freeze BUAA V3 component-ablation checkpoints and only-test configs."""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_config


SOURCE_DIR = ROOT / "configs/train_configs/buaa_improve_final_v3_ablation"
TEST_DIR = ROOT / "configs/train_configs/buaa_improve_final_v3_ablation_test"
TRAIN_LOG = ROOT / "logs/buaa_improve_final_v3_ablation_train/_run.log"
MANIFEST = ROOT / "results/buaa_improve_final_v3_ablation_test_manifest.csv"
HELDOUT = "PreprocessedData/DataFileLists/buaa_physllm_aligned_final_v1/BUAA_PHYSFORMER_DN160_128_test.csv"
OUTPUT_DIR = "runs/buaa_improve_final_v3_ablation_test/BUAA_PHYSFORMER_DN160_128/saved_test_outputs"
SEEDS = (0, 1, 2)
VARIANTS = {
    "FREQ010_ONLY": "FINAL_FREQ010_ONLY.yaml",
    "PSD100_ONLY": "FINAL_PSD100_ONLY.yaml",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quote(value: str) -> str:
    return '"' + value.replace("\\", "/").replace('"', '\\"') + '"'


def build_rows() -> list[dict[str, str]]:
    text = TRAIN_LOG.read_text(encoding="utf-8", errors="replace")
    rows: list[dict[str, str]] = []
    for variant, filename in VARIANTS.items():
        source = SOURCE_DIR / filename
        cfg = get_config(SimpleNamespace(config_file=str(source)))
        if int(cfg.TRAIN.EPOCHS) != 2 or bool(cfg.TRAIN.RUN_TEST_AFTER_TRAIN):
            raise ValueError(f"Unexpected frozen training protocol: {source}")
        if str(cfg.TEST.DATA.FILE_LIST_PATH) != HELDOUT:
            raise ValueError(f"Unexpected held-out file list: {source}")
        for seed in SEEDS:
            run_id = f"{source.stem}_seed{seed}"
            if f"DONE {run_id}" not in text:
                raise RuntimeError(f"Training not marked DONE: {run_id}")
            model_name = str(cfg.TRAIN.MODEL_FILE_NAME)
            if "_seed" not in model_name.lower():
                model_name += f"_seed{seed}"
            checkpoint = Path(str(cfg.MODEL.MODEL_DIR)) / f"{model_name}_Epoch1.pth"
            checkpoint_abs = ROOT / checkpoint
            if not checkpoint_abs.is_file():
                raise FileNotFoundError(checkpoint_abs)
            test_config = Path("configs/train_configs/buaa_improve_final_v3_ablation_test") / f"FINAL_{variant}_TEST_seed{seed}.yaml"
            output_pickle = f"{OUTPUT_DIR}/{checkpoint.stem}_BUAA_outputs.pickle"
            rows.append(
                {
                    "protocol": "buaa_improve_final_v3_component_ablation",
                    "variant": variant,
                    "seed": str(seed),
                    "freq_prior_weight": str(float(cfg.TRAIN.LOSS.FREQ_PRIOR_WEIGHT)),
                    "psd_align_weight": str(float(cfg.TRAIN.LOSS.PSD_ALIGN_WEIGHT)),
                    "fixed_epochs": "2",
                    "checkpoint": checkpoint.as_posix(),
                    "checkpoint_sha256": sha256(checkpoint_abs),
                    "source_config": source.relative_to(ROOT).as_posix(),
                    "source_config_sha256": sha256(source),
                    "test_config": test_config.as_posix(),
                    "heldout_file_list": HELDOUT,
                    "heldout_subjects": "10|11|12|13",
                    "heldout_records": "24",
                    "heldout_chunks": "264",
                    "output_pickle": output_pickle,
                }
            )
    return rows


def write_config(row: dict[str, str]) -> None:
    source_name = Path(row["source_config"]).name
    target = ROOT / row["test_config"]
    target.write_text(
        f'''# Frozen BUAA V3 component-ablation held-out evaluation.
BASE: ['../buaa_improve_final_v3_ablation/{source_name}']

TOOLBOX_MODE: "only_test"

TEST:
  METRICS: ['MAE', 'RMSE', 'Pearson']
  OUTPUT_SAVE_DIR: {quote(OUTPUT_DIR)}
  DATA:
    FILE_LIST_PATH: {quote(HELDOUT)}
    DO_PREPROCESS: False
    PREPROCESS:
      STYLE_AUG:
        PROB: 0.0

INFERENCE:
  MODEL_PATH: {quote(row['checkpoint'])}
  EVALUATION_METHOD: "FFT"

LOG:
  PATH: "runs/buaa_improve_final_v3_ablation_test"
''',
        encoding="utf-8",
    )


def main() -> None:
    rows = build_rows()
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    for old in TEST_DIR.glob("*.yaml"):
        old.unlink()
    for row in rows:
        write_config(row)
    for row in rows:
        row["test_config_sha256"] = sha256(ROOT / row["test_config"])
        cfg = get_config(SimpleNamespace(config_file=str(ROOT / row["test_config"])))
        if cfg.TOOLBOX_MODE != "only_test" or str(cfg.INFERENCE.MODEL_PATH) != row["checkpoint"]:
            raise ValueError(f"Invalid test config: {row['test_config']}")
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("locked_ablation_checkpoints=6 variants=FREQ010_ONLY,PSD100_ONLY seeds=0,1,2")
    print("heldout=subjects10--13 records=24 chunks=264 fixed_epochs=2")


if __name__ == "__main__":
    main()
