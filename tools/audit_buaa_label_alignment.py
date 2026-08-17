#!/usr/bin/env python3
"""Audit BUAA label timebase and metric sensitivity on development subjects.

The audit never reads model outputs for subjects 10--13. Raw duration metadata
is inventoried for all local records, while metric sensitivity is restricted to
the >=10-lux development records of subjects 1--9.
"""

from __future__ import annotations

import csv
import math
import os
import pickle
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal
import torch
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.post_process import _calculate_fft_hr, _detrend


RAW_ROOT = Path("./data/BUAA-MIHR_raw/Main")
CACHE_ROOT = ROOT / "PreprocessedData/BUAA_PHYSFORMER_DN160_128"
EVAL_MANIFEST = ROOT / "results/buaa_improve_dev_v1_valid_eval_manifest.csv"
RECORD_OUT = ROOT / "results/buaa_label_alignment_audit.csv"
SENSITIVITY_OUT = ROOT / "results/buaa_label_alignment_metric_sensitivity.csv"
REPORT_OUT = ROOT / "docs/buaa_label_alignment_audit.md"
VIDEO_FS = 30.0
FALLBACK_PPG_FS = 60.0
CHUNK_LENGTH = 160


def read_wave(path: Path) -> np.ndarray:
    try:
        value = np.loadtxt(path, delimiter=",")
    except Exception:
        value = np.loadtxt(path)
    return np.asarray(value, dtype=np.float64).reshape(-1)


def mat_ppg(path: Path) -> tuple[float, np.ndarray] | None:
    if not path.exists():
        return None
    value = loadmat(path, squeeze_me=True, struct_as_record=False).get("PPG")
    if value is None or not hasattr(value, "data"):
        return None
    fs = float(np.asarray(value.fs).reshape(-1)[0])
    data = np.asarray(value.data, dtype=np.float64).reshape(-1)
    return fs, data


def parse_recording(path: Path) -> tuple[int, int, int]:
    subject_match = re.fullmatch(r"Sub_(\d+)", path.parent.name)
    lux_match = re.search(r"\[(\d+)\]", path.name)
    if subject_match is None or lux_match is None:
        raise ValueError(path)
    subject = int(subject_match.group(1))
    lux_index = int(lux_match.group(1))
    return subject, lux_index, subject * 100 + lux_index


def final_fft_hr_from_diff(label: np.ndarray) -> float:
    value = np.asarray(label, dtype=np.float64).reshape(-1)
    value = _detrend(np.cumsum(value), 100)
    b, a = scipy.signal.butter(1, [0.75 / VIDEO_FS * 2, 2.5 / VIDEO_FS * 2], btype="bandpass")
    value = scipy.signal.filtfilt(b, a, value)
    return float(_calculate_fft_hr(value, fs=VIDEO_FS, low_pass=0.75, high_pass=2.5))


def diff_and_truncate(value: np.ndarray, n_frames: int) -> np.ndarray:
    diff = np.diff(value)
    std = float(np.std(diff))
    if std > 0:
        diff = diff / std
    diff = np.append(diff, 0.0)
    usable = (n_frames // CHUNK_LENGTH) * CHUNK_LENGTH
    return np.asarray(diff[:usable], dtype=np.float64)


def globally_stretched(wave: np.ndarray, n_frames: int) -> np.ndarray:
    return np.interp(
        np.linspace(1, wave.shape[0], n_frames),
        np.linspace(1, wave.shape[0], wave.shape[0]),
        wave,
    )


def timebase_sampled(
    wave: np.ndarray, n_frames: int, ppg_fs: float, position: str
) -> tuple[np.ndarray, float]:
    source_t = np.arange(wave.shape[0], dtype=np.float64) / ppg_fs
    frame_t = np.arange(n_frames, dtype=np.float64) / VIDEO_FS
    max_offset = max(0.0, float(source_t[-1] - frame_t[-1]))
    if position == "start":
        offset = 0.0
    elif position == "center":
        offset = max_offset / 2.0
    elif position == "end":
        offset = max_offset
    else:
        raise ValueError(position)
    return np.interp(frame_t + offset, source_t, wave), offset


def cached_label(record_id: int) -> np.ndarray:
    def chunk_id(path: Path) -> int:
        match = re.search(r"_label(\d+)\.npy$", path.name)
        if match is None:
            raise ValueError(path)
        return int(match.group(1))

    paths = sorted(CACHE_ROOT.glob(f"{record_id}_label*.npy"), key=chunk_id)
    if not paths:
        raise FileNotFoundError(f"No cached labels for {record_id}")
    return np.concatenate([np.load(path).reshape(-1) for path in paths])


def audit_record(path_text: str) -> dict[str, object]:
    path = Path(path_text)
    subject, lux_index, record_id = parse_recording(path)
    frame_dir = path / "frame"
    frame_count = sum(
        name.lower().endswith((".jpg", ".jpeg", ".png"))
        for name in os.listdir(frame_dir)
    )
    wave_paths = sorted(path.glob("*_wave.csv"))
    if len(wave_paths) != 1:
        raise ValueError(f"Expected one wave CSV: {path}")
    wave = read_wave(wave_paths[0])
    mat = mat_ppg(path / "PPGData.mat")
    ppg_fs = mat[0] if mat is not None else FALLBACK_PPG_FS
    mat_data = mat[1] if mat is not None else None
    corr = float("nan")
    if mat_data is not None and len(mat_data) == len(wave):
        corr = float(np.corrcoef(wave, mat_data)[0, 1])

    frame_duration = frame_count / VIDEO_FS
    label_duration = len(wave) / ppg_fs
    max_offset = max(
        0.0,
        (len(wave) - 1) / ppg_fs - (frame_count - 1) / VIDEO_FS,
    )
    is_development = subject <= 9 and lux_index >= 5
    row: dict[str, object] = {
        "subject": subject,
        "lux_index": lux_index,
        "record_id": record_id,
        "recording_dir": str(path),
        "frame_count": frame_count,
        "video_fs": VIDEO_FS,
        "video_duration_sec": frame_duration,
        "csv_samples": len(wave),
        "ppg_fs": ppg_fs,
        "label_duration_sec": label_duration,
        "extra_label_duration_sec": label_duration - frame_duration,
        "global_stretch_hr_scale": label_duration / frame_duration,
        "max_timebase_offset_sec": max_offset,
        "mat_available": mat is not None,
        "mat_samples": len(mat_data) if mat_data is not None else "",
        "csv_mat_corr": corr,
        "development_ge10lux_subject1_9": is_development,
        "cached_gt_hr": "",
        "global_gt_hr": "",
        "start_gt_hr": "",
        "center_gt_hr": "",
        "end_gt_hr": "",
    }
    if is_development:
        current = globally_stretched(wave, frame_count)
        start, _ = timebase_sampled(wave, frame_count, ppg_fs, "start")
        center, _ = timebase_sampled(wave, frame_count, ppg_fs, "center")
        end, _ = timebase_sampled(wave, frame_count, ppg_fs, "end")
        row.update(
            {
                "cached_gt_hr": final_fft_hr_from_diff(cached_label(record_id)),
                "global_gt_hr": final_fft_hr_from_diff(diff_and_truncate(current, frame_count)),
                "start_gt_hr": final_fft_hr_from_diff(diff_and_truncate(start, frame_count)),
                "center_gt_hr": final_fft_hr_from_diff(diff_and_truncate(center, frame_count)),
                "end_gt_hr": final_fft_hr_from_diff(diff_and_truncate(end, frame_count)),
            }
        )
    return row


def pred_hr_payload(payload: tuple[int, int, str, np.ndarray]) -> tuple[int, int, str, float]:
    seed, fold, record_id, signal = payload
    return seed, fold, record_id, final_fft_hr_from_diff(signal)


def reform(chunks: dict) -> np.ndarray:
    ordered = [value for _, value in sorted(chunks.items(), key=lambda item: item[0])]
    return torch.cat(ordered, dim=0).detach().cpu().numpy().reshape(-1)


def summarize_metric(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    mae = float(np.mean(np.abs(pred - gt)))
    rmse = float(np.sqrt(np.mean(np.square(pred - gt))))
    pearson = float(np.corrcoef(pred, gt)[0, 1])
    return mae, rmse, pearson


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    recording_dirs = sorted(
        path
        for subject_dir in RAW_ROOT.glob("Sub_*")
        for path in subject_dir.iterdir()
        if path.is_dir()
    )
    max_workers = min(8, max(1, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        record_rows = list(executor.map(audit_record, map(str, recording_dirs), chunksize=1))
    record_rows.sort(key=lambda row: (int(row["subject"]), int(row["lux_index"])))
    write_csv(RECORD_OUT, record_rows)

    development = [row for row in record_rows if row["development_ge10lux_subject1_9"]]
    gt_by_record = {
        str(row["record_id"]): {
            name: float(row[f"{name}_gt_hr"])
            for name in ("cached", "global", "start", "center", "end")
        }
        for row in development
    }

    with EVAL_MANIFEST.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    payloads: list[tuple[int, int, str, np.ndarray]] = []
    for row in manifest:
        with (ROOT / row["output_pickle"]).open("rb") as handle:
            saved = pickle.load(handle)
        for record_id, chunks in saved["predictions"].items():
            if str(record_id) not in gt_by_record:
                raise ValueError(f"Unexpected development output record: {record_id}")
            payloads.append(
                (int(row["seed"]), int(row["fold"]), str(record_id), reform(chunks))
            )
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        pred_values = list(executor.map(pred_hr_payload, payloads, chunksize=1))

    sensitivity_rows: list[dict[str, object]] = []
    for seed in range(3):
        selected = sorted(
            (item for item in pred_values if item[0] == seed), key=lambda item: item[2]
        )
        if len(selected) != 54 or len({item[2] for item in selected}) != 54:
            raise ValueError(f"Expected 54 unique development records for seed{seed}")
        pred = np.asarray([item[3] for item in selected], dtype=np.float64)
        ids = [item[2] for item in selected]
        for alignment in ("cached", "global", "start", "center", "end"):
            gt = np.asarray([gt_by_record[item][alignment] for item in ids], dtype=np.float64)
            mae, rmse, pearson = summarize_metric(gt, pred)
            sensitivity_rows.append(
                {
                    "protocol": "buaa_improve_dev_v1",
                    "variant": "FREQ010",
                    "seed": seed,
                    "alignment": alignment,
                    "n_recordings": len(ids),
                    "mae": mae,
                    "rmse": rmse,
                    "pearson": pearson,
                    "beats_all_targets": mae < 6.48 and rmse < 8.48 and pearson > 0.63,
                }
            )
    write_csv(SENSITIVITY_OUT, sensitivity_rows)

    extras = [float(row["extra_label_duration_sec"]) for row in record_rows]
    scales = [float(row["global_stretch_hr_scale"]) for row in record_rows]
    cache_global_diff = [
        abs(float(row["cached_gt_hr"]) - float(row["global_gt_hr"]))
        for row in development
    ]
    start_shift = [
        abs(float(row["cached_gt_hr"]) - float(row["start_gt_hr"]))
        for row in development
    ]
    metric_by_alignment: dict[str, list[dict[str, object]]] = {}
    for row in sensitivity_rows:
        metric_by_alignment.setdefault(str(row["alignment"]), []).append(row)

    lines = [
        "# BUAA 标签时间轴对齐审计",
        "",
        "## 1. 范围",
        "",
        "原始时长统计覆盖本地 13 名受试者的全部 143 条记录；指标敏感性只使用开发受试者 1--9 且照度不低于 10 lux 的 54 条记录。受试者 10--13 的模型输出未被读取。",
        "",
        "## 2. 时长与当前处理",
        "",
        f"视频按 30 fps 计时，PPGData.mat 中可用记录的采样率为 60 Hz。标签比视频多出的时长中位数为 {statistics.median(extras):.3f} 秒，范围为 {min(extras):.3f}--{max(extras):.3f} 秒。当前加载器把完整标签统一压缩到视频帧数，对应的心率时间缩放系数中位数为 {statistics.median(scales):.5f}。",
        "",
        f"开发集缓存标签与加载器全长重采样的 GT-HR 最大绝对差为 {max(cache_global_diff):.6f} bpm，说明本审计准确复现了现有缓存。若改为按 60 Hz 原始时间轴从视频起点采样，GT-HR 相对现有缓存的绝对变化中位数为 {statistics.median(start_shift):.3f} bpm，最大为 {max(start_shift):.3f} bpm。",
        "",
        "## 3. 既有 FREQ010 预测对标签对齐方式的敏感性",
        "",
        "| 对齐 | MAE（3 seed均值） | RMSE（3 seed均值） | Pearson R（3 seed均值） |",
        "|---|---:|---:|---:|",
    ]
    for alignment in ("cached", "start", "center", "end"):
        rows = metric_by_alignment[alignment]
        lines.append(
            f"| {alignment} | {statistics.mean(float(row['mae']) for row in rows):.3f} | "
            f"{statistics.mean(float(row['rmse']) for row in rows):.3f} | "
            f"{statistics.mean(float(row['pearson']) for row in rows):.3f} |"
        )
    any_target = any(bool(row["beats_all_targets"]) for row in sensitivity_rows)
    lines.extend(
        [
            "",
            "## 4. 结论",
            "",
            "当前全长压缩会把多出的 PPG 尾部时间一起压进约 60 秒视频，造成系统性时间缩放。按 PPG 的 60 Hz 时间轴采样更符合信号处理定义，但视频与设备的精确启动偏移没有独立时间戳，因此 start/center/end 只能作为敏感性分析，不能根据某个模型结果任意选择。",
            "",
            (
                "至少一种对齐方式在既有开发预测上同时达到三个目标。"
                if any_target
                else "仅改变标签对齐方式仍不足以让既有开发预测同时达到 6.48/8.48/0.63，说明模型选择和训练目标问题仍需处理。"
            ),
            "",
            f"逐记录审计：`{RECORD_OUT.relative_to(ROOT)}`。",
            f"指标敏感性：`{SENSITIVITY_OUT.relative_to(ROOT)}`。",
        ]
    )
    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"records={len(record_rows)} development_records={len(development)}")
    print(
        f"extra_duration_median={statistics.median(extras):.3f}s "
        f"stretch_scale_median={statistics.median(scales):.5f}"
    )
    for alignment in ("cached", "start", "center", "end"):
        rows = metric_by_alignment[alignment]
        print(
            f"{alignment}: mae={statistics.mean(float(row['mae']) for row in rows):.3f} "
            f"rmse={statistics.mean(float(row['rmse']) for row in rows):.3f} "
            f"r={statistics.mean(float(row['pearson']) for row in rows):.3f}"
        )
    print(f"report={REPORT_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
