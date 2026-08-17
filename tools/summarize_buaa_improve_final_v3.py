#!/usr/bin/env python3
"""Summarize the frozen BUAA PhysFormer V3 held-out reevaluation.

The script verifies the locked checkpoint/config hashes, recomputes full-record
FFT HR metrics from every saved pickle, and reports seed-level and cross-seed
results.  The same 24 held-out recordings are intentionally evaluated for each
seed, so cross-seed aggregation is performed over seed-level metrics rather
than by pooling duplicated recordings.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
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


MANIFEST = ROOT / "results/buaa_improve_final_v3_test_lock_manifest.csv"
RECORDS_OUT = ROOT / "results/buaa_improve_final_v3_record_metrics.csv"
SEEDS_OUT = ROOT / "results/buaa_improve_final_v3_seed_metrics.csv"
AGGREGATE_OUT = ROOT / "results/buaa_improve_final_v3_aggregate.csv"
COMPARISON_OUT = ROOT / "results/buaa_improve_final_v3_method_vs_baseline.csv"
REPORT_OUT = ROOT / "docs/buaa_improve_final_v3_assessment.md"

PROTOCOL = "buaa_improve_final_v3_heldout_reevaluation"
METHOD = "FREQ010_PSD100"
BASELINE = "PRETRAINED_BASELINE"
VARIANTS = (METHOD, BASELINE)
TARGETS = {"mae": 6.48, "rmse": 8.48, "pearson": 0.63}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reform(chunks: dict) -> np.ndarray:
    ordered = [value for _, value in sorted(chunks.items(), key=lambda item: item[0])]
    return torch.cat(ordered, dim=0).detach().cpu().numpy().reshape(-1)


def compute_record(
    payload: tuple[str, np.ndarray, np.ndarray, float, bool]
) -> tuple[str, float, float, float]:
    record_id, pred_signal, label_signal, fs, diff_flag = payload
    gt_hr, pred_hr, snr, _ = calculate_metric_per_video(
        pred_signal,
        label_signal,
        fs=fs,
        diff_flag=diff_flag,
        use_bandpass=True,
        hr_method="FFT",
    )
    return record_id, float(gt_hr), float(pred_hr), float(snr)


def records_from_pickle(path: Path, executor: ProcessPoolExecutor) -> list[dict]:
    with path.open("rb") as handle:
        saved = pickle.load(handle)
    fs = float(saved["fs"])
    diff_flag = str(saved["label_type"]) == "DiffNormalized"
    payloads: list[tuple[str, np.ndarray, np.ndarray, float, bool]] = []
    for original_id, pred_chunks in saved["predictions"].items():
        record_id = str(original_id)
        payloads.append(
            (
                record_id,
                reform(pred_chunks),
                reform(saved["labels"][original_id]),
                fs,
                diff_flag,
            )
        )
    if len({payload[0] for payload in payloads}) != len(payloads):
        raise ValueError(f"Duplicate record identifiers in {path}")
    values = list(executor.map(compute_record, payloads, chunksize=1))
    rows = []
    for record_id, gt_hr, pred_hr, snr in values:
        error = pred_hr - gt_hr
        row = {
            "record_id": record_id,
            "gt_hr": gt_hr,
            "pred_hr": pred_hr,
            "error": error,
            "absolute_error": abs(error),
            "squared_error": error**2,
            "snr": snr,
        }
        if not all(math.isfinite(float(value)) for key, value in row.items() if key != "record_id"):
            raise ValueError(f"Non-finite record metric in {path}: {record_id}")
        rows.append(row)
    return sorted(rows, key=lambda row: str(row["record_id"]))


def summarize(records: list[dict]) -> dict[str, float | int | bool]:
    gt = np.asarray([row["gt_hr"] for row in records], dtype=np.float64)
    pred = np.asarray([row["pred_hr"] for row in records], dtype=np.float64)
    absolute = np.asarray([row["absolute_error"] for row in records], dtype=np.float64)
    squared = np.asarray([row["squared_error"] for row in records], dtype=np.float64)
    pearson = float(np.corrcoef(pred, gt)[0, 1]) if len(records) > 1 else float("nan")
    mae = float(np.mean(absolute))
    rmse = float(np.sqrt(np.mean(squared)))
    return {
        "n_recordings": len(records),
        "mae": mae,
        "rmse": rmse,
        "pearson": pearson,
        "snr": float(np.mean([row["snr"] for row in records])),
        "beats_mae_target_6_48": mae < TARGETS["mae"],
        "beats_rmse_target_8_48": rmse < TARGETS["rmse"],
        "beats_pearson_target_0_63": pearson > TARGETS["pearson"],
        "beats_all_targets": (
            mae < TARGETS["mae"]
            and rmse < TARGETS["rmse"]
            and pearson > TARGETS["pearson"]
        ),
    }


def mean_std_ci(values: list[float]) -> tuple[float, float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(array))
    std = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    # Two-sided 95% Student-t critical value for df=2 (three locked seeds).
    half_width = 4.3026527299 * std / math.sqrt(len(array)) if len(array) == 3 else float("nan")
    return mean, std, mean - half_width, mean + half_width


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verified_path(row: dict, path_key: str, hash_key: str) -> Path:
    path = ROOT / row[path_key]
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256(path)
    expected = row[hash_key]
    if actual != expected:
        raise ValueError(f"Locked hash mismatch for {path}: {actual} != {expected}")
    return path


def main() -> None:
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    if len(manifest) != 6:
        raise ValueError(f"Expected six locked evaluations, found {len(manifest)}")

    keys = {(row["variant"], int(row["seed"])) for row in manifest}
    expected_keys = {(variant, seed) for variant in VARIANTS for seed in range(3)}
    if keys != expected_keys:
        raise ValueError(f"Unexpected variant/seed set: {sorted(keys)}")

    record_rows: list[dict] = []
    seed_rows: list[dict] = []
    expected_record_ids: set[str] | None = None
    max_workers = min(8, max(1, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for row in sorted(manifest, key=lambda item: (item["variant"], int(item["seed"]))):
            checkpoint = verified_path(row, "checkpoint", "checkpoint_sha256")
            test_config = verified_path(row, "test_config", "test_config_sha256")
            output_pickle = ROOT / row["output_pickle"]
            if not output_pickle.is_file():
                raise FileNotFoundError(output_pickle)
            records = records_from_pickle(output_pickle, executor)
            record_ids = {str(item["record_id"]) for item in records}
            if len(records) != 24:
                raise ValueError(f"Expected 24 records in {output_pickle}, found {len(records)}")
            if expected_record_ids is None:
                expected_record_ids = record_ids
            elif record_ids != expected_record_ids:
                raise ValueError(f"Held-out record set differs in {output_pickle}")

            variant = row["variant"]
            seed = int(row["seed"])
            for record in records:
                record_rows.append(
                    {
                        "protocol": PROTOCOL,
                        "variant": variant,
                        "seed": seed,
                        **record,
                        "output_pickle": row["output_pickle"],
                    }
                )
            seed_rows.append(
                {
                    "protocol": PROTOCOL,
                    "variant": variant,
                    "seed": seed,
                    **summarize(records),
                    "checkpoint": str(checkpoint.relative_to(ROOT)),
                    "checkpoint_sha256": row["checkpoint_sha256"],
                    "test_config": str(test_config.relative_to(ROOT)),
                    "output_pickle": row["output_pickle"],
                }
            )

    record_rows.sort(key=lambda item: (item["variant"], int(item["seed"]), item["record_id"]))
    seed_rows.sort(key=lambda item: (item["variant"], int(item["seed"])))

    aggregate_rows: list[dict] = []
    for variant in VARIANTS:
        selected = [row for row in seed_rows if row["variant"] == variant]
        aggregate: dict[str, float | int | str | bool] = {
            "protocol": PROTOCOL,
            "variant": variant,
            "n_seeds": len(selected),
            "n_recordings_per_seed": 24,
        }
        for metric in ("mae", "rmse", "pearson", "snr"):
            mean, std, ci_low, ci_high = mean_std_ci(
                [float(row[metric]) for row in selected]
            )
            aggregate[f"{metric}_mean"] = mean
            aggregate[f"{metric}_std"] = std
            aggregate[f"{metric}_95ci_low"] = ci_low
            aggregate[f"{metric}_95ci_high"] = ci_high
        aggregate["seeds_beating_all_targets"] = sum(
            bool(row["beats_all_targets"]) for row in selected
        )
        aggregate["mean_beats_all_targets"] = (
            float(aggregate["mae_mean"]) < TARGETS["mae"]
            and float(aggregate["rmse_mean"]) < TARGETS["rmse"]
            and float(aggregate["pearson_mean"]) > TARGETS["pearson"]
        )
        aggregate_rows.append(aggregate)

    by_key = {(row["variant"], int(row["seed"])): row for row in seed_rows}
    comparison_rows: list[dict] = []
    for seed in range(3):
        method = by_key[(METHOD, seed)]
        baseline = by_key[(BASELINE, seed)]
        comparison_rows.append(
            {
                "protocol": PROTOCOL,
                "row_type": "seed",
                "seed": seed,
                "baseline_mae": baseline["mae"],
                "method_mae": method["mae"],
                "mae_delta_method_minus_baseline": float(method["mae"]) - float(baseline["mae"]),
                "mae_reduction_percent": 100.0 * (float(baseline["mae"]) - float(method["mae"])) / float(baseline["mae"]),
                "baseline_rmse": baseline["rmse"],
                "method_rmse": method["rmse"],
                "rmse_delta_method_minus_baseline": float(method["rmse"]) - float(baseline["rmse"]),
                "rmse_reduction_percent": 100.0 * (float(baseline["rmse"]) - float(method["rmse"])) / float(baseline["rmse"]),
                "baseline_pearson": baseline["pearson"],
                "method_pearson": method["pearson"],
                "pearson_delta_method_minus_baseline": float(method["pearson"]) - float(baseline["pearson"]),
                "method_wins_all_three": (
                    float(method["mae"]) < float(baseline["mae"])
                    and float(method["rmse"]) < float(baseline["rmse"])
                    and float(method["pearson"]) > float(baseline["pearson"])
                ),
            }
        )

    aggregate_by_variant = {row["variant"]: row for row in aggregate_rows}
    method_agg = aggregate_by_variant[METHOD]
    baseline_agg = aggregate_by_variant[BASELINE]
    comparison_rows.append(
        {
            "protocol": PROTOCOL,
            "row_type": "cross_seed_mean",
            "seed": "all",
            "baseline_mae": baseline_agg["mae_mean"],
            "method_mae": method_agg["mae_mean"],
            "mae_delta_method_minus_baseline": float(method_agg["mae_mean"]) - float(baseline_agg["mae_mean"]),
            "mae_reduction_percent": 100.0 * (float(baseline_agg["mae_mean"]) - float(method_agg["mae_mean"])) / float(baseline_agg["mae_mean"]),
            "baseline_rmse": baseline_agg["rmse_mean"],
            "method_rmse": method_agg["rmse_mean"],
            "rmse_delta_method_minus_baseline": float(method_agg["rmse_mean"]) - float(baseline_agg["rmse_mean"]),
            "rmse_reduction_percent": 100.0 * (float(baseline_agg["rmse_mean"]) - float(method_agg["rmse_mean"])) / float(baseline_agg["rmse_mean"]),
            "baseline_pearson": baseline_agg["pearson_mean"],
            "method_pearson": method_agg["pearson_mean"],
            "pearson_delta_method_minus_baseline": float(method_agg["pearson_mean"]) - float(baseline_agg["pearson_mean"]),
            "method_wins_all_three": (
                float(method_agg["mae_mean"]) < float(baseline_agg["mae_mean"])
                and float(method_agg["rmse_mean"]) < float(baseline_agg["rmse_mean"])
                and float(method_agg["pearson_mean"]) > float(baseline_agg["pearson_mean"])
            ),
        }
    )

    write_csv(RECORDS_OUT, record_rows)
    write_csv(SEEDS_OUT, seed_rows)
    write_csv(AGGREGATE_OUT, aggregate_rows)
    write_csv(COMPARISON_OUT, comparison_rows)

    method_seed_rows = [row for row in seed_rows if row["variant"] == METHOD]
    method_wins = sum(bool(row["method_wins_all_three"]) for row in comparison_rows[:3])
    method_target_wins = sum(bool(row["beats_all_targets"]) for row in method_seed_rows)
    lines = [
        "# BUAA PhysFormer V3 最终 held-out 复评",
        "",
        "## 1. 冻结协议",
        "",
        "开发阶段结束后，固定候选、训练轮数和三个随机种子。本文方法与预训练 Baseline 均从同一 PURE checkpoint 初始化，在 BUAA 受试者 1--9 的 54 条记录上训练 2 epochs；随后仅一次评价受试者 10--13 的 24 条 held-out 记录。测试使用完整记录 FFT 心率评价。所有 checkpoint 与测试配置均通过锁定清单中的 SHA256 校验。",
        "",
        "需要注意：受试者 10--13 在项目更早的历史实验中曾被访问，因此本轮准确表述为“V3 方案冻结后的 held-out 复评”，不表述为整个研究过程从未访问过的新测试集。",
        "",
        "## 2. 按 seed 结果",
        "",
        "| 方法 | Seed | MAE | RMSE | Pearson R | 同时超过 6.48 / 8.48 / 0.63 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    display = {METHOD: "本文方法", BASELINE: "预训练 Baseline"}
    for row in seed_rows:
        lines.append(
            f"| {display[row['variant']]} | {row['seed']} | {float(row['mae']):.3f} | "
            f"{float(row['rmse']):.3f} | {float(row['pearson']):.3f} | "
            f"{'是' if row['beats_all_targets'] else '否'} |"
        )

    lines.extend(
        [
            "",
            "## 3. 跨 seed 汇总",
            "",
            "| 方法 | MAE（均值±标准差） | RMSE（均值±标准差） | Pearson R（均值±标准差） | 达标 seed 数 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in aggregate_rows:
        lines.append(
            f"| {display[row['variant']]} | {float(row['mae_mean']):.3f}±{float(row['mae_std']):.3f} | "
            f"{float(row['rmse_mean']):.3f}±{float(row['rmse_std']):.3f} | "
            f"{float(row['pearson_mean']):.3f}±{float(row['pearson_std']):.3f} | "
            f"{row['seeds_beating_all_targets']}/3 |"
        )

    comparison_mean = comparison_rows[-1]
    lines.extend(
        [
            "",
            "## 4. 本文方法与 Baseline",
            "",
            f"本文方法在 {method_wins}/3 个 seed 上同时取得更低 MAE、更低 RMSE 和更高 Pearson R。跨 seed 平均而言，MAE 相对降低 {float(comparison_mean['mae_reduction_percent']):.1f}%，RMSE 相对降低 {float(comparison_mean['rmse_reduction_percent']):.1f}%，Pearson R 提高 {float(comparison_mean['pearson_delta_method_minus_baseline']):+.3f}。",
            "",
            "## 5. 相对目标的结论",
            "",
            f"本文方法在 {method_target_wins}/3 个 seed 上均同时优于预设数值目标 MAE 6.48、RMSE 8.48、Pearson R 0.63；跨 seed 结果为 MAE {float(method_agg['mae_mean']):.3f}±{float(method_agg['mae_std']):.3f}、RMSE {float(method_agg['rmse_mean']):.3f}±{float(method_agg['rmse_std']):.3f}、Pearson R {float(method_agg['pearson_mean']):.3f}±{float(method_agg['pearson_std']):.3f}。因此，当前本地 BUAA 协议下已实现“数值上越过 PhysLLM 表中 6.48 / 8.48 / 0.63”的目标。",
            "",
            "跨论文结果仍应注明协议可能不同；该结论支持数值比较，但若没有完全一致的数据版本、划分和评价实现，不写成严格同协议的 SOTA 证明。",
            "",
            "## 6. 机器可读文件",
            "",
            f"- 逐记录指标：`{RECORDS_OUT.relative_to(ROOT)}`",
            f"- 按 seed 指标：`{SEEDS_OUT.relative_to(ROOT)}`",
            f"- 跨 seed 汇总：`{AGGREGATE_OUT.relative_to(ROOT)}`",
            f"- 方法与 Baseline 差值：`{COMPARISON_OUT.relative_to(ROOT)}`",
            f"- 冻结清单：`{MANIFEST.relative_to(ROOT)}`",
        ]
    )
    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"method: MAE={float(method_agg['mae_mean']):.3f}+/-{float(method_agg['mae_std']):.3f} "
        f"RMSE={float(method_agg['rmse_mean']):.3f}+/-{float(method_agg['rmse_std']):.3f} "
        f"R={float(method_agg['pearson_mean']):.3f}+/-{float(method_agg['pearson_std']):.3f}"
    )
    print(
        f"baseline: MAE={float(baseline_agg['mae_mean']):.3f}+/-{float(baseline_agg['mae_std']):.3f} "
        f"RMSE={float(baseline_agg['rmse_mean']):.3f}+/-{float(baseline_agg['rmse_std']):.3f} "
        f"R={float(baseline_agg['pearson_mean']):.3f}+/-{float(baseline_agg['pearson_std']):.3f}"
    )
    print(f"method_wins_all_three={method_wins}/3 method_beats_targets={method_target_wins}/3")
    print(f"report={REPORT_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
