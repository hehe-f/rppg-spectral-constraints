#!/usr/bin/env python3
"""Summarize the locked four-way BUAA PhysFormer component ablation."""

from __future__ import annotations

import csv
import math
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.post_process import calculate_metric_per_video


NEW_MANIFEST = ROOT / "results/buaa_improve_final_v3_ablation_test_manifest.csv"
OLD_MANIFEST = ROOT / "results/buaa_improve_final_v3_test_lock_manifest.csv"
SEED_OUT = ROOT / "results/buaa_improve_final_v3_ablation_seed_metrics.csv"
AGG_OUT = ROOT / "results/buaa_improve_final_v3_ablation_aggregate.csv"
RECORD_OUT = ROOT / "results/buaa_improve_final_v3_ablation_record_metrics.csv"
REPORT_OUT = ROOT / "docs/buaa_improve_final_v3_ablation_assessment.md"

VARIANTS = (
    "PRETRAINED_BASELINE",
    "FREQ010_ONLY",
    "PSD100_ONLY",
    "FREQ010_PSD100",
)
LABELS = {
    "PRETRAINED_BASELINE": "Baseline",
    "FREQ010_ONLY": "仅频带外先验",
    "PSD100_ONLY": "仅频带内 PSD 对齐",
    "FREQ010_PSD100": "完整方法（Freq+PSD）",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reform(chunks: dict) -> np.ndarray:
    ordered = [value for _, value in sorted(chunks.items(), key=lambda item: item[0])]
    return torch.cat(ordered, dim=0).detach().cpu().numpy().reshape(-1)


def compute_record(payload: tuple[str, np.ndarray, np.ndarray, float, bool]) -> dict:
    record_id, pred, label, fs, diff_flag = payload
    gt_hr, pred_hr, snr, _ = calculate_metric_per_video(
        pred,
        label,
        fs=fs,
        diff_flag=diff_flag,
        use_bandpass=True,
        hr_method="FFT",
    )
    error = float(pred_hr) - float(gt_hr)
    return {
        "record_id": record_id,
        "gt_hr": float(gt_hr),
        "pred_hr": float(pred_hr),
        "error": error,
        "absolute_error": abs(error),
        "squared_error": error**2,
        "snr": float(snr),
    }


def evaluate_pickle(path: Path, executor: ProcessPoolExecutor) -> list[dict]:
    with path.open("rb") as handle:
        saved = pickle.load(handle)
    fs = float(saved["fs"])
    diff_flag = str(saved["label_type"]) == "DiffNormalized"
    payloads = []
    for original_id, pred_chunks in saved["predictions"].items():
        pred = reform(pred_chunks)
        label = reform(saved["labels"][original_id])
        payloads.append((str(original_id), pred, label, fs, diff_flag))
    rows = list(executor.map(compute_record, payloads, chunksize=1))
    return sorted(rows, key=lambda row: row["record_id"])


def summarize(rows: list[dict]) -> dict[str, float | int]:
    gt = np.asarray([row["gt_hr"] for row in rows], dtype=np.float64)
    pred = np.asarray([row["pred_hr"] for row in rows], dtype=np.float64)
    errors = pred - gt
    return {
        "n_recordings": len(rows),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "pearson": float(np.corrcoef(pred, gt)[0, 1]),
        "snr": float(np.mean([row["snr"] for row in rows])),
    }


def mean_std(values: list[float]) -> tuple[float, float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(array))
    std = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    half = 4.3026527299 * std / math.sqrt(3) if len(array) == 3 else float("nan")
    return mean, std, mean - half, mean + half


def manifest_rows() -> list[dict[str, str]]:
    old = [
        row
        for row in read_csv(OLD_MANIFEST)
        if row["variant"] in {"PRETRAINED_BASELINE", "FREQ010_PSD100"}
    ]
    new = read_csv(NEW_MANIFEST)
    rows = old + new
    keys = {(row["variant"], int(row["seed"])) for row in rows}
    expected = {(variant, seed) for variant in VARIANTS for seed in range(3)}
    if keys != expected:
        raise ValueError(f"Unexpected ablation entries: {sorted(keys)}")
    return rows


def main() -> None:
    seed_rows: list[dict] = []
    record_rows: list[dict] = []
    reference_ids: set[str] | None = None
    with ProcessPoolExecutor(max_workers=8) as executor:
        for entry in sorted(manifest_rows(), key=lambda row: (VARIANTS.index(row["variant"]), int(row["seed"]))):
            output = ROOT / entry["output_pickle"]
            if not output.is_file():
                raise FileNotFoundError(output)
            records = evaluate_pickle(output, executor)
            ids = {row["record_id"] for row in records}
            if len(records) != 24:
                raise ValueError(f"Expected 24 records in {output}, got {len(records)}")
            if reference_ids is None:
                reference_ids = ids
            elif ids != reference_ids:
                raise ValueError(f"Held-out record mismatch in {output}")
            variant = entry["variant"]
            seed = int(entry["seed"])
            seed_rows.append(
                {
                    "protocol": "buaa_improve_final_v3_component_ablation",
                    "variant": variant,
                    "seed": seed,
                    **summarize(records),
                    "output_pickle": entry["output_pickle"],
                }
            )
            for row in records:
                record_rows.append(
                    {
                        "protocol": "buaa_improve_final_v3_component_ablation",
                        "variant": variant,
                        "seed": seed,
                        **row,
                        "output_pickle": entry["output_pickle"],
                    }
                )

    aggregate_rows: list[dict] = []
    for variant in VARIANTS:
        selected = [row for row in seed_rows if row["variant"] == variant]
        aggregate: dict[str, object] = {
            "protocol": "buaa_improve_final_v3_component_ablation",
            "variant": variant,
            "n_seeds": len(selected),
            "n_recordings_per_seed": 24,
        }
        for metric in ("mae", "rmse", "pearson", "snr"):
            mean, std, low, high = mean_std([float(row[metric]) for row in selected])
            aggregate[f"{metric}_mean"] = mean
            aggregate[f"{metric}_std"] = std
            aggregate[f"{metric}_95ci_low"] = low
            aggregate[f"{metric}_95ci_high"] = high
        aggregate_rows.append(aggregate)

    write_csv(SEED_OUT, seed_rows)
    write_csv(AGG_OUT, aggregate_rows)
    write_csv(RECORD_OUT, record_rows)

    lines = [
        "# BUAA PhysFormer V3 核心组件消融",
        "",
        "四组实验使用相同 PURE 初始化、相同训练/测试记录、固定 2 epochs 和三个随机种子；测试集为受试者 10--13 的 24 条记录。风格增强在四组中均关闭，因此消融只检验两个频谱约束组件。",
        "",
        "| 训练目标 | MAE↓ | RMSE↓ | Pearson R↑ |",
        "|---|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            f"| {LABELS[str(row['variant'])]} | {float(row['mae_mean']):.3f}±{float(row['mae_std']):.3f} | "
            f"{float(row['rmse_mean']):.3f}±{float(row['rmse_std']):.3f} | "
            f"{float(row['pearson_mean']):.3f}±{float(row['pearson_std']):.3f} |"
        )
    lines.extend(
        [
            "",
            "## 写作解释边界",
            "",
            "- 若完整方法优于两个单组件，可表述两个约束具有互补作用。",
            "- 若单组件已达到或超过完整方法，应按实际结果表述各组件贡献，不强行声称协同增益。",
            "- 本消融不用于证明风格增强有效；风格增强维持为可选探索组件。",
            "",
            "## 机器可读结果",
            "",
            f"- 按 seed：`{SEED_OUT.relative_to(ROOT)}`",
            f"- 跨 seed：`{AGG_OUT.relative_to(ROOT)}`",
            f"- 逐记录：`{RECORD_OUT.relative_to(ROOT)}`",
        ]
    )
    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for row in aggregate_rows:
        print(
            f"{row['variant']}: MAE={float(row['mae_mean']):.3f}+/-{float(row['mae_std']):.3f} "
            f"RMSE={float(row['rmse_mean']):.3f}+/-{float(row['rmse_std']):.3f} "
            f"R={float(row['pearson_mean']):.3f}+/-{float(row['pearson_std']):.3f}"
        )
    print(f"report={REPORT_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
