#!/usr/bin/env python3
"""Aggregate all five BUAA folds into one 78-record result per seed."""

from __future__ import annotations

import csv
import pickle
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy import signal, sparse
from scipy.linalg import cho_factor, cho_solve

from evaluation.post_process import _calculate_SNR, _calculate_fft_hr


PICKLE_DIR = (
    ROOT
    / "runs"
    / "buaa_audit_20260808"
    / "finalcv"
    / "BUAA_PHYSFORMER_DN160_128"
    / "saved_test_outputs"
)
OUT_DIR = ROOT / "results" / "buaa_audit_20260808"


def reform(chunks: dict) -> np.ndarray:
    values = []
    for index in sorted(chunks, key=lambda value: int(value)):
        item = chunks[index]
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().numpy()
        values.append(np.asarray(item).reshape(-1))
    return np.concatenate(values)


def preprocess_batch(values: list[np.ndarray], fs: float = 30.0) -> list[np.ndarray]:
    """Match the standard cumsum/detrend/bandpass path with one factorization per length."""
    outputs: list[np.ndarray | None] = [None] * len(values)
    groups: dict[int, list[int]] = {}
    for index, value in enumerate(values):
        groups.setdefault(len(value), []).append(index)

    b, a = signal.butter(1, [0.75 / fs * 2, 2.5 / fs * 2], btype="bandpass")
    for length, indices in groups.items():
        batch = np.stack([values[index] for index in indices]).astype(np.float64)
        batch = np.cumsum(batch, axis=1)

        ones = np.ones(length)
        diagonals = np.array([ones, -2 * ones, ones])
        d = sparse.spdiags(diagonals, np.array([0, 1, 2]), length - 2, length).toarray()
        system = np.eye(length) + (100.0 ** 2) * np.dot(d.T, d)
        factor = cho_factor(system, lower=True, check_finite=False)
        trend = cho_solve(factor, batch.T, check_finite=False).T
        detrended = batch - trend
        filtered = signal.filtfilt(b, a, detrended, axis=1)
        for row, index in enumerate(indices):
            outputs[index] = filtered[row]

    if any(output is None for output in outputs):
        raise RuntimeError("Failed to preprocess one or more signals")
    return [np.asarray(output) for output in outputs]


def load_variant(seed: int, variant: str) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for fold in range(1, 6):
        path = PICKLE_DIR / f"buaa_audit_finalcv_f{fold:02d}_{variant}_seed{seed}_outputs.pickle"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if payload["label_type"] != "DiffNormalized" or float(payload["fs"]) != 30.0:
            raise ValueError(f"Unexpected evaluation metadata: {path}")
        for record_id, prediction in payload["predictions"].items():
            key = str(record_id)
            if key in records:
                raise ValueError(f"Record appears in multiple folds: {key}")
            records[key] = {
                "prediction": prediction,
                "label": payload["labels"][record_id],
                "fold": fold,
            }
    if len(records) != 78:
        raise ValueError(f"Expected 78 records for seed={seed} variant={variant}, found {len(records)}")
    return records


def metrics(rows: list[dict[str, object]]) -> dict[str, float]:
    gt = np.asarray([row["gt_hr"] for row in rows], dtype=float)
    pred = np.asarray([row["pred_hr"] for row in rows], dtype=float)
    snr = np.asarray([row["snr"] for row in rows], dtype=float)
    return {
        "mae": float(np.mean(np.abs(pred - gt))),
        "rmse": float(np.sqrt(np.mean(np.square(pred - gt)))),
        "pearson": float(np.corrcoef(pred, gt)[0, 1]),
        "snr": float(np.mean(snr)),
    }


def main() -> None:
    cases: list[dict[str, object]] = []
    raw_signals: list[np.ndarray] = []
    for seed in range(3):
        by_variant = {
            variant: load_variant(seed, variant)
            for variant in ("base", "freqpsd")
        }
        if set(by_variant["base"]) != set(by_variant["freqpsd"]):
            raise ValueError(f"Record mismatch between variants for seed {seed}")
        for variant, records in by_variant.items():
            for record_id in sorted(records, key=lambda value: int(value)):
                item = records[record_id]
                prediction = reform(item["prediction"])
                label = reform(item["label"])
                pred_index = len(raw_signals)
                raw_signals.append(prediction)
                label_index = len(raw_signals)
                raw_signals.append(label)
                cases.append({
                    "seed": seed,
                    "variant": variant.upper(),
                    "fold": item["fold"],
                    "record_id": record_id,
                    "subject": int(record_id) // 100,
                    "illumination": int(record_id) % 100,
                    "pred_index": pred_index,
                    "label_index": label_index,
                })

    processed = preprocess_batch(raw_signals)
    detail_rows: list[dict[str, object]] = []
    for case in cases:
        prediction = processed[int(case.pop("pred_index"))]
        label = processed[int(case.pop("label_index"))]
        gt_hr = _calculate_fft_hr(label, fs=30)
        pred_hr = _calculate_fft_hr(prediction, fs=30)
        snr = _calculate_SNR(prediction, gt_hr, fs=30)
        detail_rows.append(
            {
                **case,
                "gt_hr": float(gt_hr),
                "pred_hr": float(pred_hr),
                "abs_error": abs(float(pred_hr) - float(gt_hr)),
                "snr": float(snr),
            }
        )

    seed_rows: list[dict[str, object]] = []
    for seed in range(3):
        for variant in ("BASE", "FREQPSD"):
            current = [
                row for row in detail_rows
                if row["seed"] == seed and row["variant"] == variant
            ]
            if len(current) != 78:
                raise ValueError(f"Expected 78 records for seed={seed} variant={variant}")
            seed_rows.append({"seed": seed, "variant": variant, **metrics(current)})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detail_path = OUT_DIR / "finalcv_record_metrics.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail_rows[0]))
        writer.writeheader()
        writer.writerows(detail_rows)

    seed_path = OUT_DIR / "finalcv_seed_metrics.csv"
    with seed_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(seed_rows[0]))
        writer.writeheader()
        writer.writerows(seed_rows)

    aggregate_rows = []
    for variant in ("BASE", "FREQPSD"):
        selected = [row for row in seed_rows if row["variant"] == variant]
        out: dict[str, object] = {"variant": variant, "seeds": len(selected), "records_per_seed": 78}
        for name in ("mae", "rmse", "pearson", "snr"):
            values = [float(row[name]) for row in selected]
            out[f"{name}_mean"] = statistics.mean(values)
            out[f"{name}_sd"] = statistics.stdev(values)
        aggregate_rows.append(out)

    aggregate_path = OUT_DIR / "finalcv_aggregate.csv"
    with aggregate_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    for row in aggregate_rows:
        print(row)
    print(detail_path.relative_to(ROOT))
    print(seed_path.relative_to(ROOT))
    print(aggregate_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
