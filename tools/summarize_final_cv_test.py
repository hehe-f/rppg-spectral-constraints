#!/usr/bin/env python3
"""Summarize frozen subject-wise CV Test outputs by fold and pooled folds."""

from __future__ import annotations

import argparse
import csv
import math
import os
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.post_process import calculate_metric_per_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def reform(chunks: dict) -> np.ndarray:
    ordered = [value for _, value in sorted(chunks.items(), key=lambda item: item[0])]
    return torch.cat(ordered, dim=0).detach().cpu().numpy().reshape(-1)


def summarize(gt: np.ndarray, pred: np.ndarray, snr: np.ndarray) -> dict[str, float]:
    n = len(pred)
    abs_err = np.abs(pred - gt)
    sq_err = np.square(pred - gt)
    with np.errstate(divide="ignore", invalid="ignore"):
        ape = np.abs((pred - gt) / gt) * 100.0
    pearson = float(np.corrcoef(pred, gt)[0, 1]) if n > 1 else float("nan")
    return {
        "n_recordings": n,
        "mae": float(np.mean(abs_err)),
        "mae_se": float(np.std(abs_err) / math.sqrt(n)),
        "rmse": float(np.sqrt(np.mean(sq_err))),
        "rmse_se": float(np.std(sq_err) / math.sqrt(n)),
        "mape": float(np.nanmean(ape)),
        "mape_se": float(np.nanstd(ape) / math.sqrt(n)),
        "pearson": pearson,
        "pearson_se": (
            float(math.sqrt(max(0.0, 1.0 - pearson**2) / (n - 2)))
            if n > 2 and math.isfinite(pearson)
            else float("nan")
        ),
        "snr": float(np.mean(snr)),
        "snr_se": float(np.std(snr) / math.sqrt(n)),
    }


def compute_record_metrics(payload: tuple[np.ndarray, np.ndarray, float, bool]) -> tuple[float, float, float]:
    pred_signal, label_signal, fs, diff_flag = payload
    gt_hr, pred_hr, snr, _ = calculate_metric_per_video(
        pred_signal,
        label_signal,
        fs=fs,
        diff_flag=diff_flag,
        use_bandpass=True,
        hr_method="FFT",
    )
    return float(gt_hr), float(pred_hr), float(snr)


def metrics_from_pickle(
    path: Path, executor: ProcessPoolExecutor
) -> tuple[dict[str, np.ndarray], set[str]]:
    with path.open("rb") as handle:
        saved = pickle.load(handle)
    fs = float(saved["fs"])
    diff_flag = str(saved["label_type"]) == "DiffNormalized"
    record_ids: set[str] = set()
    payloads: list[tuple[np.ndarray, np.ndarray, float, bool]] = []
    for original_id, pred_chunks in saved["predictions"].items():
        record_id = str(original_id)
        if record_id in record_ids:
            raise ValueError(f"Duplicate record in {path}: {record_id}")
        record_ids.add(record_id)
        pred_signal = reform(pred_chunks)
        label_signal = reform(saved["labels"][original_id])
        payloads.append((pred_signal, label_signal, fs, diff_flag))
    values = list(executor.map(compute_record_metrics, payloads, chunksize=1))
    arrays = {
        "gt": np.asarray([value[0] for value in values], dtype=np.float64),
        "pred": np.asarray([value[1] for value in values], dtype=np.float64),
        "snr_values": np.asarray([value[2] for value in values], dtype=np.float64),
    }
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError(f"Non-finite metric input from {path}")
    return arrays, record_ids


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object) -> str:
    return f"{float(value):.3f}"


def main() -> None:
    args = parse_args()
    manifest_path = ROOT / f"results/final_cv_checkpoint_manifest_seed{args.seed}.csv"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    if len(manifest) != 39:
        raise ValueError(f"Expected 39 frozen Test entries, found {len(manifest)}")

    fold_rows: list[dict] = []
    pooled: dict[tuple[str, str, str], dict[str, list[np.ndarray]]] = defaultdict(
        lambda: {"gt": [], "pred": [], "snr_values": []}
    )
    pooled_ids: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    max_workers = min(8, max(1, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for row in manifest:
            checkpoint_stem = Path(row["checkpoint"]).stem
            output_name = f"{checkpoint_stem}_{row['dataset']}_outputs.pickle"
            candidates = list(
                (ROOT / "runs/final_subjectwise_cv_test").glob(
                    f"**/saved_test_outputs/{output_name}"
                )
            )
            if len(candidates) != 1:
                raise FileNotFoundError(
                    f"Expected one output for {row['source_config']}, found {len(candidates)}"
                )
            arrays, record_ids = metrics_from_pickle(candidates[0], executor)
            metrics = summarize(arrays["gt"], arrays["pred"], arrays["snr_values"])
            fold_rows.append(
                {
                    "dataset": row["dataset"],
                    "model": row["model"],
                    "variant": row["variant"],
                    "fold": row["fold"],
                    "seed": row["seed"],
                    "best_epoch": row["best_epoch"],
                    "valid_hr_mae": row["valid_hr_mae"],
                    **metrics,
                    "output_pickle": candidates[0].relative_to(ROOT).as_posix(),
                }
            )
            key = (row["dataset"], row["model"], row["variant"])
            overlap = pooled_ids[key] & record_ids
            if overlap:
                raise ValueError(f"Cross-fold Test record overlap for {key}: {sorted(overlap)}")
            pooled_ids[key].update(record_ids)
            for name, values in arrays.items():
                pooled[key][name].append(values)

    fold_rows.sort(key=lambda r: (r["dataset"], r["model"], int(r["fold"]), r["variant"]))
    aggregate_rows: list[dict] = []
    for key, arrays in sorted(pooled.items()):
        joined = {name: np.concatenate(parts) for name, parts in arrays.items()}
        metrics = summarize(joined["gt"], joined["pred"], joined["snr_values"])
        aggregate_rows.append(
            {
                "dataset": key[0],
                "model": key[1],
                "variant": key[2],
                "seed": str(args.seed),
                "folds": 5 if key[0] == "BUAA" else 3,
                **metrics,
            }
        )

    base_by_pipeline = {
        (row["dataset"], row["model"]): row
        for row in aggregate_rows
        if row["variant"] == "BASE"
    }
    for row in aggregate_rows:
        base = base_by_pipeline[(row["dataset"], row["model"])]
        row["delta_mae_vs_base"] = float(row["mae"]) - float(base["mae"])
        row["delta_rmse_vs_base"] = float(row["rmse"]) - float(base["rmse"])
        row["delta_pearson_vs_base"] = float(row["pearson"]) - float(base["pearson"])

    fold_csv = ROOT / f"results/final_cv_fold_metrics_seed{args.seed}.csv"
    aggregate_csv = ROOT / f"results/final_cv_aggregate_metrics_seed{args.seed}.csv"
    write_csv(fold_csv, fold_rows)
    write_csv(aggregate_csv, aggregate_rows)

    md_path = ROOT / "docs/final_cv_test_results.md"
    lines = [
        "# 最终 Subject-wise CV Test 结果",
        "",
        f"本页汇总 seed{args.seed} 的一次性冻结 Test 评价。checkpoint 仅由 Valid HR-MAE 选择；所有指标在互斥 Test folds 的记录级输出上合并计算，而不是简单平均各 fold 指标。",
        "",
        "| 数据集 | Backbone | 方法 | 记录数 | MAE | RMSE | Pearson | SNR | ΔMAE vs Base |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    variant_names = {
        "BASE": "Base",
        "FREQ": "Base + Freq",
        "FREQ_STYLE": "本文方法（Freq + Style）",
    }
    for row in aggregate_rows:
        lines.append(
            "| {dataset} | {model} | {variant} | {n} | {mae} | {rmse} | {pearson} | {snr} | {delta} |".format(
                dataset=row["dataset"],
                model=row["model"],
                variant=variant_names[row["variant"]],
                n=row["n_recordings"],
                mae=fmt(row["mae"]),
                rmse=fmt(row["rmse"]),
                pearson=fmt(row["pearson"]),
                snr=fmt(row["snr"]),
                delta=fmt(row["delta_mae_vs_base"]),
            )
        )
    lines.extend(
        [
            "",
            "## 协议边界",
            "",
            "- BUAA 使用 5-fold，TokyoTech 使用 3-fold；每名受试者只进入一次 Test。",
            "- 同一 pipeline/fold 的三个方法使用完全相同的 Train、Valid 与 Test file list。",
            "- Test 未参与 checkpoint 选择，且 Test 阶段未启用风格增强。",
            "- 当前结果为 seed0 的 subject-wise CV；不能表述为多 seed 稳定性结论。",
            "",
            f"逐 fold 明细：`{fold_csv.relative_to(ROOT)}`。",
            f"聚合数据：`{aggregate_csv.relative_to(ROOT)}`。",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Fold rows: {len(fold_rows)} -> {fold_csv.relative_to(ROOT)}")
    print(f"Aggregate rows: {len(aggregate_rows)} -> {aggregate_csv.relative_to(ROOT)}")
    print(f"Report: {md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
