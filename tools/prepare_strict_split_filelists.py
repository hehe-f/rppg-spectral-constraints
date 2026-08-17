#!/usr/bin/env python3
"""Prepare and validate subject-disjoint 60/20/20 file lists for core runs.

This script reuses existing, model-specific full-cache file lists. It does not
read tensors, preprocess videos, import torch, or start training. Existing old
protocol lists are never overwritten. The already-existing 0.8-1.0 list is
validated as the strict test list; only 0.0-0.6 and 0.6-0.8 lists are added.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
LIST_DIR = REPO_ROOT / "PreprocessedData" / "DataFileLists"
SUMMARY_PATH = REPO_ROOT / "results" / "strict_split_seed0_filelist_summary.csv"


@dataclass(frozen=True)
class Pipeline:
    dataset: str
    model: str
    exp_name: str
    subject_divisor: int
    train_subjects: tuple[int, ...]
    valid_subjects: tuple[int, ...]
    test_subjects: tuple[int, ...]


PIPELINES = (
    Pipeline("BUAA", "PhysFormer", "BUAA_PHYSFORMER_DN160_128", 100,
             tuple(range(1, 8)), tuple(range(8, 11)), tuple(range(11, 14))),
    Pipeline("BUAA", "TSCAN", "BUAA_TSCAN_DNSTD180", 100,
             tuple(range(1, 8)), tuple(range(8, 11)), tuple(range(11, 14))),
    Pipeline("TokyoTech", "PhysFormer", "TOKYOTECH_PHYSFORMER_DN160_128", 10000,
             tuple(range(1, 6)), tuple(range(6, 8)), tuple(range(8, 10))),
)


def read_paths(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file list not found: {path}")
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


def filter_subjects(paths: Iterable[str], subjects: Iterable[int], divisor: int) -> list[str]:
    allowed = set(subjects)
    return sorted(item for item in paths if subject_id(item, divisor) in allowed)


def expected_text(paths: list[str]) -> str:
    lines = [",input_files"]
    lines.extend(f"{index},{item}" for index, item in enumerate(paths))
    return "\n".join(lines) + "\n"


def write_new_or_verify(path: Path, paths: list[str], check_only: bool) -> str:
    content = expected_text(paths)
    if path.exists():
        current = path.read_text(encoding="utf-8-sig")
        if current != content:
            raise RuntimeError(
                f"Refusing to overwrite a different existing strict file list: {path}"
            )
        return "verified_existing"
    if check_only:
        raise FileNotFoundError(f"Strict file list has not been prepared: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return "created"


def unique_count(paths: Iterable[str], fn) -> int:
    return len({fn(item) for item in paths})


def validate_existing_chunks(paths: Iterable[str]) -> None:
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
            "Strict split references missing cached chunks; first entries: " + ", ".join(missing)
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate prepared lists without creating files.",
    )
    args = parser.parse_args()

    summary_rows = []
    for pipe in PIPELINES:
        full_path = LIST_DIR / f"{pipe.exp_name}_0.0_1.0.csv"
        train_path = LIST_DIR / f"{pipe.exp_name}_0.0_0.6.csv"
        valid_path = LIST_DIR / f"{pipe.exp_name}_0.6_0.8.csv"
        test_path = LIST_DIR / f"{pipe.exp_name}_0.8_1.0.csv"

        full = read_paths(full_path)
        train = filter_subjects(full, pipe.train_subjects, pipe.subject_divisor)
        valid = filter_subjects(full, pipe.valid_subjects, pipe.subject_divisor)
        expected_test = filter_subjects(full, pipe.test_subjects, pipe.subject_divisor)
        test = read_paths(test_path)

        if set(test) != set(expected_test):
            raise RuntimeError(f"Existing test list does not match expected subjects: {test_path}")
        if set(train) & set(valid) or set(train) & set(test) or set(valid) & set(test):
            raise RuntimeError(f"Chunk overlap detected for {pipe.dataset}/{pipe.model}")
        if set(train) | set(valid) | set(test) != set(full):
            raise RuntimeError(f"Strict splits do not cover full list for {pipe.dataset}/{pipe.model}")

        expected_subjects = (
            set(pipe.train_subjects) | set(pipe.valid_subjects) | set(pipe.test_subjects)
        )
        actual_subjects = {subject_id(item, pipe.subject_divisor) for item in full}
        if actual_subjects != expected_subjects:
            raise RuntimeError(
                f"Unexpected subjects for {pipe.dataset}/{pipe.model}: {sorted(actual_subjects)}"
            )

        validate_existing_chunks(full)
        train_write_status = write_new_or_verify(train_path, train, args.check_only)
        valid_write_status = write_new_or_verify(valid_path, valid, args.check_only)

        summary_rows.append(
            {
                "dataset": pipe.dataset,
                "model": pipe.model,
                "exp_data_name": pipe.exp_name,
                "split_scheme": "subject_disjoint_60_20_20",
                "train_filelist": str(train_path.relative_to(REPO_ROOT)),
                "valid_filelist": str(valid_path.relative_to(REPO_ROOT)),
                "test_filelist": str(test_path.relative_to(REPO_ROOT)),
                "train_status": "ready",
                "valid_status": "ready",
                "test_status": "ready",
                "train_subjects": unique_count(train, lambda x: subject_id(x, pipe.subject_divisor)),
                "valid_subjects": unique_count(valid, lambda x: subject_id(x, pipe.subject_divisor)),
                "test_subjects": unique_count(test, lambda x: subject_id(x, pipe.subject_divisor)),
                "train_recordings": unique_count(train, recording_id),
                "valid_recordings": unique_count(valid, recording_id),
                "test_recordings": unique_count(test, recording_id),
                "train_chunks": len(train),
                "valid_chunks": len(valid),
                "test_chunks": len(test),
                "train_valid_chunk_overlap": len(set(train) & set(valid)),
                "train_test_chunk_overlap": len(set(train) & set(test)),
                "valid_test_chunk_overlap": len(set(valid) & set(test)),
                "all_cached_chunks_exist": "true",
                "strict_disjoint": "true",
                "preparation_action": f"train:{train_write_status};valid:{valid_write_status}",
            }
        )

    fieldnames = list(summary_rows[0].keys())
    if args.check_only:
        if not SUMMARY_PATH.is_file():
            raise FileNotFoundError(f"Strict summary has not been prepared: {SUMMARY_PATH}")
        with SUMMARY_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
            existing = list(csv.DictReader(handle))
        normalized = [{key: str(value) for key, value in row.items()} for row in summary_rows]
        for row in existing:
            row["preparation_action"] = "train:verified_existing;valid:verified_existing"
        if existing != normalized:
            raise RuntimeError(f"Strict summary does not match prepared lists: {SUMMARY_PATH}")
    else:
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SUMMARY_PATH.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

    mode = "validated" if args.check_only else "prepared"
    for row in summary_rows:
        print(
            f"{mode}: {row['dataset']}/{row['model']} "
            f"subjects={row['train_subjects']}/{row['valid_subjects']}/{row['test_subjects']} "
            f"recordings={row['train_recordings']}/{row['valid_recordings']}/{row['test_recordings']} "
            f"chunks={row['train_chunks']}/{row['valid_chunks']}/{row['test_chunks']}"
        )
    print(f"summary: {SUMMARY_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
