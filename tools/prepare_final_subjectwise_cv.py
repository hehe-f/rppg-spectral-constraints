#!/usr/bin/env python3
"""Prepare the locked subject-wise CV protocol for the three core pipelines.

This utility is deliberately CPU-only. It reads existing model-specific full
cache lists, creates explicit Train/Valid/Test CSVs, writes Train/Valid-only
YAML configs, and audits subject/recording/chunk separation. It never reads
model outputs, loads tensors, starts training, or evaluates Test.

Protocol v1:
  * BUAA: 5 outer folds. Test is one shuffled subject group, Valid is the next
    group cyclically, and Train is the remaining three groups.
  * TokyoTech: 3 outer folds. Each fold has 3 Test, 2 Valid, and 4 Train
    subjects.
  * The subject permutation was frozen with seed 20260717 before final runs.
  * Every training config sets RUN_TEST_AFTER_TRAIN=False.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_LIST_DIR = REPO_ROOT / "PreprocessedData" / "DataFileLists"
OUTPUT_LIST_DIR = SOURCE_LIST_DIR / "final_subjectwise_cv"
CONFIG_DIR = REPO_ROOT / "configs" / "train_configs" / "final_cv"
SUMMARY_PATH = REPO_ROOT / "results" / "final_cv_protocol_summary.csv"
MANIFEST_PATH = REPO_ROOT / "results" / "final_cv_config_manifest.csv"
PROTOCOL_NAME = "final_subjectwise_cv_v1"
PERMUTATION_SEED = 20260717


@dataclass(frozen=True)
class Fold:
    index: int
    train_subjects: tuple[int, ...]
    valid_subjects: tuple[int, ...]
    test_subjects: tuple[int, ...]


@dataclass(frozen=True)
class Pipeline:
    dataset: str
    model: str
    exp_name: str
    subject_divisor: int
    base_config: str
    folds: tuple[Fold, ...]


@dataclass(frozen=True)
class Variant:
    name: str
    freq_weight: float
    style_prob: float


BUAA_GROUPS = (
    (2, 7, 11),
    (13, 8, 12),
    (1, 10, 4),
    (9, 3),
    (5, 6),
)


def make_buaa_folds() -> tuple[Fold, ...]:
    folds = []
    all_subjects = set().union(*(set(group) for group in BUAA_GROUPS))
    for index, test_group in enumerate(BUAA_GROUPS):
        valid_group = BUAA_GROUPS[(index + 1) % len(BUAA_GROUPS)]
        train_group = tuple(sorted(all_subjects - set(test_group) - set(valid_group)))
        folds.append(
            Fold(
                index=index + 1,
                train_subjects=train_group,
                valid_subjects=tuple(sorted(valid_group)),
                test_subjects=tuple(sorted(test_group)),
            )
        )
    return tuple(folds)


TOKYOTECH_FOLDS = (
    Fold(1, (2, 5, 6, 8), (7, 9), (1, 3, 4)),
    Fold(2, (1, 3, 4, 6), (2, 5), (7, 8, 9)),
    Fold(3, (1, 7, 8, 9), (3, 4), (2, 5, 6)),
)


PIPELINES = (
    Pipeline(
        "BUAA",
        "PhysFormer",
        "BUAA_PHYSFORMER_DN160_128",
        100,
        "BUAA_BUAA_PHYSFORMER_FINETUNE_FROM_PURE_BASELINE.yaml",
        make_buaa_folds(),
    ),
    Pipeline(
        "BUAA",
        "TSCAN",
        "BUAA_TSCAN_DNSTD180",
        100,
        "BUAA_BUAA_TSCAN_FINETUNE_FROM_PURE_BASELINE.yaml",
        make_buaa_folds(),
    ),
    Pipeline(
        "TokyoTech",
        "PhysFormer",
        "TOKYOTECH_PHYSFORMER_DN160_128",
        10000,
        "TOKYOTECH_TOKYOTECH_PHYSFORMER_FINETUNE_FROM_PURE_BASELINE.yaml",
        TOKYOTECH_FOLDS,
    ),
)


VARIANTS = (
    Variant("BASE", 0.0, 0.0),
    Variant("FREQ", 0.1, 0.0),
    Variant("FREQ_STYLE", 0.1, 0.5),
)


def read_paths(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Required full cache list not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    paths = [row.get("input_files", "").strip() for row in rows]
    if not paths or any(not item for item in paths):
        raise ValueError(f"Invalid or empty input_files column: {path}")
    if len(paths) != len(set(paths)):
        raise ValueError(f"Duplicate chunk paths found: {path}")
    return paths


def recording_id(item: str) -> int:
    match = re.fullmatch(r"(\d+)_input\d+\.npy", Path(item).name)
    if not match:
        raise ValueError(f"Cannot parse recording ID from: {item}")
    return int(match.group(1))


def subject_id(item: str, divisor: int) -> int:
    return recording_id(item) // divisor


def filter_subjects(
    paths: Iterable[str], subjects: Iterable[int], divisor: int
) -> list[str]:
    allowed = set(subjects)
    return sorted(item for item in paths if subject_id(item, divisor) in allowed)


def list_content(paths: list[str]) -> str:
    lines = [",input_files"]
    lines.extend(f"{index},{item}" for index, item in enumerate(paths))
    return "\n".join(lines) + "\n"


def write_new_or_verify(path: Path, content: str, check_only: bool) -> str:
    if path.exists():
        current = path.read_text(encoding="utf-8-sig")
        if current != content:
            raise RuntimeError(f"Refusing to overwrite a different locked file: {path}")
        return "verified"
    if check_only:
        raise FileNotFoundError(f"Locked file has not been prepared: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return "created"


def csv_content(rows: list[dict[str, object]], fields: list[str]) -> str:
    lines = [",".join(fields)]
    for row in rows:
        values = []
        for field in fields:
            value = str(row[field])
            if any(char in value for char in [",", '"', "\n"]):
                value = '"' + value.replace('"', '""') + '"'
            values.append(value)
        lines.append(",".join(values))
    return "\n".join(lines) + "\n"


def validate_chunks(paths: Iterable[str]) -> None:
    missing = []
    for item in paths:
        path = Path(item)
        resolved = path if path.is_absolute() else REPO_ROOT / path
        if not resolved.is_file():
            missing.append(item)
            if len(missing) >= 5:
                break
    if missing:
        raise FileNotFoundError(
            "CV file list references missing cached chunks; first entries: "
            + ", ".join(missing)
        )


def ids_text(values: Iterable[int]) -> str:
    return "|".join(str(value) for value in sorted(values))


def unique_recordings(paths: Iterable[str]) -> set[int]:
    return {recording_id(item) for item in paths}


def config_content(
    pipe: Pipeline,
    fold: Fold,
    variant: Variant,
    train_list: Path,
    valid_list: Path,
    test_list: Path,
) -> str:
    dataset_tag = pipe.dataset.upper()
    model_tag = pipe.model.upper()
    model_file_name = (
        f"finalcv_{dataset_tag}_{model_tag}_F{fold.index:02d}_{variant.name}"
    )
    relative_train = train_list.relative_to(REPO_ROOT).as_posix()
    relative_valid = valid_list.relative_to(REPO_ROOT).as_posix()
    relative_test = test_list.relative_to(REPO_ROOT).as_posix()
    return (
        f"# Auto-generated by tools/prepare_final_subjectwise_cv.py\n"
        f"# Protocol: {PROTOCOL_NAME}; permutation seed: {PERMUTATION_SEED}\n"
        f"# Safety: Train/Valid only. Test loader is not constructed.\n"
        f"BASE: ['../{pipe.base_config}']\n\n"
        f"TRAIN:\n"
        f"  MODEL_FILE_NAME: {model_file_name}\n"
        f"  MODEL_SELECTION_METRIC: hr_mae\n"
        f"  RUN_TEST_AFTER_TRAIN: False\n"
        f"  LOSS:\n"
        f"    FREQ_PRIOR_WEIGHT: {variant.freq_weight:.1f}\n"
        f"    FREQ_BAND_LOW: 0.7\n"
        f"    FREQ_BAND_HIGH: 3.0\n"
        f"    PSD_ALIGN_WEIGHT: 0.0\n"
        f"  DATA:\n"
        f"    DO_PREPROCESS: False\n"
        f"    FILE_LIST_PATH: \"{relative_train}\"\n"
        f"    BEGIN: 0.0\n"
        f"    END: 1.0\n"
        f"    PREPROCESS:\n"
        f"      STYLE_AUG:\n"
        f"        PROB: {variant.style_prob:.1f}\n\n"
        f"VALID:\n"
        f"  DATA:\n"
        f"    DO_PREPROCESS: False\n"
        f"    FILE_LIST_PATH: \"{relative_valid}\"\n"
        f"    BEGIN: 0.0\n"
        f"    END: 1.0\n"
        f"    PREPROCESS:\n"
        f"      STYLE_AUG:\n"
        f"        PROB: 0.0\n\n"
        f"TEST:\n"
        f"  USE_LAST_EPOCH: False\n"
        f"  DATA:\n"
        f"    DO_PREPROCESS: False\n"
        f"    FILE_LIST_PATH: \"{relative_test}\"\n"
        f"    BEGIN: 0.0\n"
        f"    END: 1.0\n"
        f"    PREPROCESS:\n"
        f"      STYLE_AUG:\n"
        f"        PROB: 0.0\n\n"
        f"LOG:\n"
        f"  PATH: \"runs/final_subjectwise_cv_trainvalid\"\n"
    )


def verify_protocol_definition() -> None:
    for pipe in PIPELINES:
        test_counts: dict[int, int] = {}
        for fold in pipe.folds:
            train = set(fold.train_subjects)
            valid = set(fold.valid_subjects)
            test = set(fold.test_subjects)
            if train & valid or train & test or valid & test:
                raise RuntimeError(f"Subject overlap in {pipe.dataset} fold {fold.index}")
            for subject in test:
                test_counts[subject] = test_counts.get(subject, 0) + 1
        if not test_counts or any(count != 1 for count in test_counts.values()):
            raise RuntimeError(
                f"Each {pipe.dataset} subject must appear in Test exactly once: {test_counts}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify all generated files without creating or changing them.",
    )
    args = parser.parse_args()

    verify_protocol_definition()
    summary_rows: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []

    for pipe in PIPELINES:
        full_list = SOURCE_LIST_DIR / f"{pipe.exp_name}_0.0_1.0.csv"
        full = read_paths(full_list)
        validate_chunks(full)
        full_subjects = {subject_id(item, pipe.subject_divisor) for item in full}

        expected_subjects = set().union(
            *(
                set(fold.train_subjects)
                | set(fold.valid_subjects)
                | set(fold.test_subjects)
                for fold in pipe.folds
            )
        )
        if full_subjects != expected_subjects:
            raise RuntimeError(
                f"Unexpected full subject set for {pipe.dataset}/{pipe.model}: "
                f"actual={sorted(full_subjects)} expected={sorted(expected_subjects)}"
            )

        for fold in pipe.folds:
            split_paths = {
                "train": filter_subjects(
                    full, fold.train_subjects, pipe.subject_divisor
                ),
                "valid": filter_subjects(
                    full, fold.valid_subjects, pipe.subject_divisor
                ),
                "test": filter_subjects(full, fold.test_subjects, pipe.subject_divisor),
            }
            split_subjects = {
                "train": set(fold.train_subjects),
                "valid": set(fold.valid_subjects),
                "test": set(fold.test_subjects),
            }
            split_records = {
                name: unique_recordings(paths)
                for name, paths in split_paths.items()
            }
            split_chunks = {
                name: set(paths) for name, paths in split_paths.items()
            }

            for level_name, sets in (
                ("subject", split_subjects),
                ("recording", split_records),
                ("chunk", split_chunks),
            ):
                if (
                    sets["train"] & sets["valid"]
                    or sets["train"] & sets["test"]
                    or sets["valid"] & sets["test"]
                ):
                    raise RuntimeError(
                        f"{level_name} overlap in {pipe.dataset}/{pipe.model} "
                        f"fold {fold.index}"
                    )
            if set().union(*split_chunks.values()) != set(full):
                raise RuntimeError(
                    f"Fold does not cover full cache: {pipe.dataset}/{pipe.model} "
                    f"fold {fold.index}"
                )

            file_lists = {}
            for split_name, paths in split_paths.items():
                path = OUTPUT_LIST_DIR / (
                    f"{pipe.exp_name}_fold{fold.index:02d}_{split_name}.csv"
                )
                write_new_or_verify(path, list_content(paths), args.check_only)
                file_lists[split_name] = path

            config_paths = {}
            for variant in VARIANTS:
                config_path = CONFIG_DIR / (
                    f"FINALCV_{pipe.dataset.upper()}_{pipe.model.upper()}_"
                    f"F{fold.index:02d}_{variant.name}.yaml"
                )
                write_new_or_verify(
                    config_path,
                    config_content(
                        pipe,
                        fold,
                        variant,
                        file_lists["train"],
                        file_lists["valid"],
                        file_lists["test"],
                    ),
                    args.check_only,
                )
                config_paths[variant.name] = config_path
                manifest_rows.append(
                    {
                        "protocol": PROTOCOL_NAME,
                        "dataset": pipe.dataset,
                        "model": pipe.model,
                        "fold": fold.index,
                        "variant": variant.name,
                        "freq_prior_weight": f"{variant.freq_weight:.1f}",
                        "style_aug_prob": f"{variant.style_prob:.1f}",
                        "psd_align_weight": "0.0",
                        "model_selection_metric": "hr_mae",
                        "run_test_after_train": "false",
                        "config_path": config_path.relative_to(REPO_ROOT).as_posix(),
                    }
                )

            summary_rows.append(
                {
                    "protocol": PROTOCOL_NAME,
                    "permutation_seed": PERMUTATION_SEED,
                    "dataset": pipe.dataset,
                    "model": pipe.model,
                    "fold": fold.index,
                    "train_subject_ids": ids_text(fold.train_subjects),
                    "valid_subject_ids": ids_text(fold.valid_subjects),
                    "test_subject_ids": ids_text(fold.test_subjects),
                    "train_subjects": len(split_subjects["train"]),
                    "valid_subjects": len(split_subjects["valid"]),
                    "test_subjects": len(split_subjects["test"]),
                    "train_recordings": len(split_records["train"]),
                    "valid_recordings": len(split_records["valid"]),
                    "test_recordings": len(split_records["test"]),
                    "train_chunks": len(split_paths["train"]),
                    "valid_chunks": len(split_paths["valid"]),
                    "test_chunks": len(split_paths["test"]),
                    "train_valid_subject_overlap": 0,
                    "train_test_subject_overlap": 0,
                    "valid_test_subject_overlap": 0,
                    "train_valid_recording_overlap": 0,
                    "train_test_recording_overlap": 0,
                    "valid_test_recording_overlap": 0,
                    "train_valid_chunk_overlap": 0,
                    "train_test_chunk_overlap": 0,
                    "valid_test_chunk_overlap": 0,
                    "all_cached_chunks_exist": "true",
                    "test_seen_in_earlier_development": "true",
                    "test_evaluated_by_preparation": "false",
                    "train_filelist": file_lists["train"].relative_to(REPO_ROOT).as_posix(),
                    "valid_filelist": file_lists["valid"].relative_to(REPO_ROOT).as_posix(),
                    "test_filelist": file_lists["test"].relative_to(REPO_ROOT).as_posix(),
                    "base_config": config_paths["BASE"].relative_to(REPO_ROOT).as_posix(),
                    "freq_config": config_paths["FREQ"].relative_to(REPO_ROOT).as_posix(),
                    "freq_style_config": config_paths["FREQ_STYLE"].relative_to(REPO_ROOT).as_posix(),
                }
            )

    summary_fields = list(summary_rows[0].keys())
    manifest_fields = list(manifest_rows[0].keys())
    write_new_or_verify(
        SUMMARY_PATH,
        csv_content(summary_rows, summary_fields),
        args.check_only,
    )
    write_new_or_verify(
        MANIFEST_PATH,
        csv_content(manifest_rows, manifest_fields),
        args.check_only,
    )

    mode = "validated" if args.check_only else "prepared"
    for row in summary_rows:
        print(
            f"{mode}: {row['dataset']}/{row['model']} fold={row['fold']} "
            f"subjects={row['train_subjects']}/{row['valid_subjects']}/{row['test_subjects']} "
            f"recordings={row['train_recordings']}/{row['valid_recordings']}/{row['test_recordings']} "
            f"chunks={row['train_chunks']}/{row['valid_chunks']}/{row['test_chunks']}"
        )
    print(f"configs: {len(manifest_rows)}")
    print(f"summary: {SUMMARY_PATH.relative_to(REPO_ROOT)}")
    print(f"manifest: {MANIFEST_PATH.relative_to(REPO_ROOT)}")
    print("Test outputs read/evaluated: no")


if __name__ == "__main__":
    main()
