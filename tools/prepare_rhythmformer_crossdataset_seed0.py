#!/usr/bin/env python3
"""Materialize locked fold-1 file lists for RhythmFormer seed0 screening."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LIST_DIR = ROOT / "PreprocessedData/DataFileLists/rhythmformer_crossdataset_seed0"
SUMMARY = ROOT / "results/rhythmformer_crossdataset_seed0_protocol.csv"


@dataclass(frozen=True)
class Spec:
    dataset: str
    exp: str
    divisor: int
    subjects: tuple[int, ...]
    train: tuple[int, ...]
    valid: tuple[int, ...]
    test: tuple[int, ...]
    records: int
    chunks: int


SPECS = {
    "TokyoTech": Spec(
        "TokyoTech", "TOKYOTECH_RHYTHMFORMER_STD160_128_FP16", 10000,
        tuple(range(1, 10)), (2, 5, 6, 8), (7, 9), (1, 3, 4), 81, 243,
    ),
    "COHFACE": Spec(
        "COHFACE", "COHFACE_RHYTHMFORMER_STD160_128_FP16", 100,
        tuple(range(1, 41)),
        (2, 5, 6, 7, 9, 10, 11, 12, 15, 16, 19, 20, 21, 24, 25, 27, 29, 30, 31, 34, 36, 37, 38, 39),
        (3, 8, 13, 17, 18, 22, 33, 35),
        (1, 4, 14, 23, 26, 28, 32, 40),
        164, 1159,
    ),
}


def read_full(spec: Spec) -> list[str]:
    path = LIST_DIR / f"{spec.exp}_0.0_1.0.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        paths = [row["input_files"].strip() for row in csv.DictReader(handle)]
    if len(paths) != spec.chunks or len(paths) != len(set(paths)):
        raise RuntimeError(f"{spec.dataset}: expected {spec.chunks} unique chunks, found {len(paths)}")
    return paths


def record_id(item: str) -> int:
    match = re.fullmatch(r"(\d+)_input\d+\.npy", Path(item).name)
    if not match:
        raise ValueError(item)
    return int(match.group(1))


def validate_full(spec: Spec, paths: list[str]) -> None:
    records = {record_id(item) for item in paths}
    subjects = {value // spec.divisor for value in records}
    if len(records) != spec.records or subjects != set(spec.subjects):
        raise RuntimeError(
            f"{spec.dataset}: records/subjects mismatch: {len(records)}, {sorted(subjects)}"
        )
    for item in paths:
        input_path = Path(item) if Path(item).is_absolute() else ROOT / item
        label_path = Path(str(input_path).replace("_input", "_label"))
        if not input_path.is_file() or not label_path.is_file():
            raise FileNotFoundError(item)


def csv_text(paths: list[str]) -> str:
    lines = [",input_files"]
    lines.extend(f"{index},{item}" for index, item in enumerate(paths))
    return "\n".join(lines) + "\n"


def write_or_verify(path: Path, text: str, check_only: bool) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8-sig") != text:
            raise RuntimeError(f"Refusing to overwrite different locked list: {path}")
    elif check_only:
        raise FileNotFoundError(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def process(spec: Spec, check_only: bool) -> list[dict[str, object]]:
    paths = read_full(spec)
    validate_full(spec, paths)
    sets = {"train": set(spec.train), "valid": set(spec.valid), "test": set(spec.test)}
    if sets["train"] & sets["valid"] or sets["train"] & sets["test"] or sets["valid"] & sets["test"]:
        raise RuntimeError(f"{spec.dataset}: subject overlap")
    if set().union(*sets.values()) != set(spec.subjects):
        raise RuntimeError(f"{spec.dataset}: incomplete subject coverage")

    rows = []
    selected: dict[str, list[str]] = {}
    for split, subjects in sets.items():
        subset = sorted(item for item in paths if record_id(item) // spec.divisor in subjects)
        selected[split] = subset
        out = LIST_DIR / f"{spec.exp}_fold01_{split}.csv"
        write_or_verify(out, csv_text(subset), check_only)
        rows.append({
            "dataset": spec.dataset,
            "model": "RhythmFormer",
            "fold": 1,
            "split": split,
            "subject_ids": "|".join(str(x) for x in sorted(subjects)),
            "subjects": len(subjects),
            "records": len({record_id(item) for item in subset}),
            "chunks": len(subset),
            "subject_overlap": 0,
            "protocol": "locked_existing_fold01",
        })
    if set(selected["train"]) & set(selected["valid"]) or set(selected["train"]) & set(selected["test"]) or set(selected["valid"]) & set(selected["test"]):
        raise RuntimeError(f"{spec.dataset}: chunk overlap")
    return rows


def write_summary(new_rows: list[dict[str, object]], datasets: set[str]) -> None:
    old = []
    if SUMMARY.exists():
        with SUMMARY.open(encoding="utf-8-sig", newline="") as handle:
            old = list(csv.DictReader(handle))
    rows = [row for row in old if row.get("dataset") not in datasets] + new_rows
    fields = ["dataset", "model", "fold", "split", "subject_ids", "subjects", "records", "chunks", "subject_overlap", "protocol"]
    lines = [",".join(fields)]
    lines.extend(",".join(str(row[field]) for field in fields) for row in rows)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["TokyoTech", "COHFACE", "all"], default="all")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    names = list(SPECS) if args.dataset == "all" else [args.dataset]
    rows = []
    for name in names:
        rows.extend(process(SPECS[name], args.check_only))
    if not args.check_only:
        write_summary(rows, set(names))
    print(f"RhythmFormer fold-1 protocol verified: {', '.join(names)}")


if __name__ == "__main__":
    main()

