#!/usr/bin/env python3
"""Create reproducible BUAA waveform, PSD, subject, and illumination analyses."""

from __future__ import annotations

import csv
import io
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.signal import butter, filtfilt
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
import torch

import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.post_process import _detrend

PICKLE_DIR = ROOT / "runs/buaa_improve_final_v3_test/BUAA_PHYSFORMER_DN160_128/saved_test_outputs"
RECORD_METRICS = ROOT / "results/buaa_improve_final_v3_record_metrics.csv"
OUT_DIR = ROOT / "assets/analysis"
RESULT_DIR = ROOT / "results"
REPORT = ROOT / "docs/buaa_improve_final_v3_qualitative_analysis.md"

COLORS = {"gt": "#24292f", "baseline": "#d55e00", "ours": "#0072b2"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def find_pickle(variant: str, seed: int) -> Path:
    token = {
        "PRETRAINED_BASELINE": "pretrained_baseline",
        "FREQ010_PSD100": "freq010_psd100",
    }[variant]
    matches = sorted(PICKLE_DIR.glob(f"*{token}_seed{seed}_*.pickle"))
    if len(matches) != 1:
        raise ValueError(f"Expected one pickle for {variant} seed{seed}, got {matches}")
    return matches[0]


def load_pickle(path: Path) -> dict:
    class CPUUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module == "torch.storage" and name == "_load_from_bytes":
                return lambda payload: torch.load(io.BytesIO(payload), map_location="cpu")
            return super().find_class(module, name)

    with path.open("rb") as handle:
        return CPUUnpickler(handle).load()


def reform(chunks: dict) -> np.ndarray:
    values = [value for _, value in sorted(chunks.items(), key=lambda item: item[0])]
    return torch.cat(values, dim=0).detach().cpu().numpy().reshape(-1).astype(np.float64)


def zscore(signal: np.ndarray) -> np.ndarray:
    signal = signal - np.mean(signal)
    std = float(np.std(signal))
    return signal / std if std > 1e-12 else signal


def reconstruct(signal: np.ndarray, diff_flag: bool, fs: float) -> np.ndarray:
    source = np.cumsum(signal) if diff_flag else signal
    try:
        signal = _detrend(source, 100)
    except np.linalg.LinAlgError:
        # Algebraically equivalent but numerically stable implementation of
        # H - inv(H + lambda^2 D^T D), used when a CPU BLAS build rejects the
        # dense inverse in the toolbox helper.
        length = len(source)
        d = diags(
            [np.ones(length - 2), -2 * np.ones(length - 2), np.ones(length - 2)],
            [0, 1, 2],
            shape=(length - 2, length),
            format="csc",
        )
        trend = spsolve(eye(length, format="csc") + (100.0 ** 2) * (d.T @ d), source)
        signal = source - trend
    b, a = butter(1, [0.75 / fs * 2, 2.5 / fs * 2], btype="bandpass")
    return zscore(filtfilt(b, a, np.asarray(signal, dtype=np.float64)))


def normalized_psd(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    signal = zscore(signal)
    window = np.hanning(len(signal))
    spectrum = np.fft.rfft(signal * window)
    power = np.abs(spectrum) ** 2
    freq = np.fft.rfftfreq(len(signal), d=1.0 / fs)
    keep = (freq >= 0.5) & (freq <= 3.5)
    power = power[keep]
    maximum = float(np.max(power)) if len(power) else 1.0
    return freq[keep], power / maximum if maximum > 0 else power


def select_representative_record(rows: list[dict[str, str]]) -> tuple[str, float]:
    selected = [row for row in rows if int(row["seed"]) == 0]
    by_key = {(row["variant"], row["record_id"]): float(row["absolute_error"]) for row in selected}
    record_ids = sorted({row["record_id"] for row in selected})
    improvements = [
        (
            record_id,
            by_key[("PRETRAINED_BASELINE", record_id)]
            - by_key[("FREQ010_PSD100", record_id)],
        )
        for record_id in record_ids
    ]
    positive = sorted((item for item in improvements if item[1] > 0), key=lambda item: item[1])
    if not positive:
        raise ValueError("No seed0 record improved over baseline")
    # A median positive case is reproducible and avoids selecting only the largest gain.
    return positive[len(positive) // 2]


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def waveform_and_psd(rows: list[dict[str, str]]) -> tuple[str, float]:
    record_id, improvement = select_representative_record(rows)
    baseline = load_pickle(find_pickle("PRETRAINED_BASELINE", 0))
    ours = load_pickle(find_pickle("FREQ010_PSD100", 0))
    if record_id not in baseline["predictions"] or record_id not in ours["predictions"]:
        raise KeyError(record_id)
    fs = float(ours["fs"])
    diff_flag = str(ours["label_type"]) == "DiffNormalized"
    gt = reconstruct(reform(ours["labels"][record_id]), diff_flag, fs)
    pred_baseline = reconstruct(reform(baseline["predictions"][record_id]), diff_flag, fs)
    pred_ours = reconstruct(reform(ours["predictions"][record_id]), diff_flag, fs)
    length = min(len(gt), len(pred_baseline), len(pred_ours))
    gt, pred_baseline, pred_ours = gt[:length], pred_baseline[:length], pred_ours[:length]

    seconds = min(20.0, length / fs)
    n = int(seconds * fs)
    time = np.arange(n) / fs
    fig, ax = plt.subplots(figsize=(7.1, 2.55))
    ax.plot(time, gt[:n], color=COLORS["gt"], lw=1.1, label="Ground truth")
    ax.plot(time, pred_baseline[:n], color=COLORS["baseline"], lw=0.9, alpha=0.82, label="Baseline")
    ax.plot(time, pred_ours[:n], color=COLORS["ours"], lw=1.0, alpha=0.9, label="Ours")
    ax.set(xlabel="Time (s)", ylabel="Normalized amplitude")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    save_both(fig, "buaa_waveform_comparison")

    spectra = {
        "Ground truth": (*normalized_psd(gt, fs), COLORS["gt"]),
        "Baseline": (*normalized_psd(pred_baseline, fs), COLORS["baseline"]),
        "Ours": (*normalized_psd(pred_ours, fs), COLORS["ours"]),
    }
    fig, ax = plt.subplots(figsize=(7.1, 2.55))
    ax.axvspan(0.75, 2.5, color="#c6e5f3", alpha=0.5, label="Physiological band")
    psd_rows: list[dict] = []
    for label, (freq, power, color) in spectra.items():
        ax.plot(freq, power, color=color, lw=1.35, label=label)
        psd_rows.extend(
            {"record_id": record_id, "series": label, "frequency_hz": f, "normalized_power": p}
            for f, p in zip(freq, power)
        )
    ax.set(xlabel="Frequency (Hz)", ylabel="Normalized power", xlim=(0.5, 3.5), ylim=(0, 1.05))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    save_both(fig, "buaa_psd_comparison")
    write_csv(RESULT_DIR / "buaa_improve_final_v3_psd_plot_data.csv", psd_rows)

    waveform_rows = [
        {
            "record_id": record_id,
            "time_sec": t,
            "ground_truth": g,
            "baseline": b,
            "ours": o,
        }
        for t, g, b, o in zip(time, gt[:n], pred_baseline[:n], pred_ours[:n])
    ]
    write_csv(RESULT_DIR / "buaa_improve_final_v3_waveform_plot_data.csv", waveform_rows)

    # Single-column paper panel: every axis contains exactly two curves.
    # This avoids the visual ambiguity of overlaying GT, Baseline, and Ours.
    short_n = min(int(8.0 * fs), n)
    short_time = time[:short_n]
    gt_freq, gt_power = normalized_psd(gt, fs)
    base_freq, base_power = normalized_psd(pred_baseline, fs)
    ours_freq, ours_power = normalized_psd(pred_ours, fs)

    with plt.rc_context({
        "font.size": 6.3,
        "axes.titlesize": 7.0,
        "axes.labelsize": 6.5,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.6,
        "lines.linewidth": 0.85,
    }):
        fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.25), sharex="row", sharey="row")
        waveform_specs = (
            (axes[0, 0], pred_baseline[:short_n], COLORS["baseline"], "(a) Baseline vs GT", "Baseline"),
            (axes[0, 1], pred_ours[:short_n], COLORS["ours"], "(b) Ours vs GT", "Ours"),
        )
        for ax, pred, color, title, label in waveform_specs:
            ax.plot(short_time, gt[:short_n], color=COLORS["gt"], lw=0.9, label="GT", zorder=3)
            ax.plot(short_time, pred, color=color, lw=0.85, alpha=0.95, label=label, zorder=2)
            ax.set_title(title, pad=2.0)
            ax.grid(alpha=0.16, linewidth=0.45)
            ax.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.4, columnspacing=0.7)
        axes[0, 0].set_ylabel("Normalized\namplitude")
        axes[0, 0].set_xlabel("Time (s)")
        axes[0, 1].set_xlabel("Time (s)")

        psd_specs = (
            (axes[1, 0], base_freq, base_power, COLORS["baseline"], "(c) Baseline PSD vs GT", "Baseline"),
            (axes[1, 1], ours_freq, ours_power, COLORS["ours"], "(d) Ours PSD vs GT", "Ours"),
        )
        for ax, freq, power, color, title, label in psd_specs:
            ax.axvspan(0.75, 2.5, color="#dceef6", alpha=0.75, lw=0)
            ax.plot(gt_freq, gt_power, color=COLORS["gt"], lw=0.95, label="GT", zorder=3)
            ax.plot(freq, power, color=color, lw=0.9, label=label, zorder=2)
            ax.set_title(title, pad=2.0)
            ax.set_xlim(0.5, 3.0)
            ax.set_ylim(-0.01, 1.05)
            ax.grid(alpha=0.16, linewidth=0.45)
            ax.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.4, columnspacing=0.7)
        axes[1, 0].set_ylabel("Normalized\npower")
        axes[1, 0].set_xlabel("Frequency (Hz)")
        axes[1, 1].set_xlabel("Frequency (Hz)")
        fig.subplots_adjust(left=0.14, right=0.99, bottom=0.12, top=0.95, wspace=0.10, hspace=0.42)
        save_both(fig, "buaa_waveform_psd_two_curve_singlecol")

    # Revised Figure 2: two single-column panels.  Each panel contains only
    # the proposed method and GT, as requested for a cleaner qualitative view.
    with plt.rc_context({
        "font.size": 7.0,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "legend.fontsize": 6.2,
        "lines.linewidth": 0.95,
    }):
        fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.85))

        axes[0].plot(short_time, gt[:short_n], color=COLORS["gt"], lw=1.05, label="GT", zorder=3)
        axes[0].plot(short_time, pred_ours[:short_n], color=COLORS["ours"], lw=0.95, label="Ours", zorder=2)
        axes[0].set_title("(a) Reconstructed waveform", pad=2.0)
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("Normalized amplitude")
        axes[0].grid(alpha=0.16, linewidth=0.45)
        axes[0].legend(frameon=False, ncol=2, loc="upper right", handlelength=1.5, columnspacing=0.8)

        axes[1].axvspan(0.75, 2.5, color="#dceef6", alpha=0.75, lw=0)
        axes[1].plot(gt_freq, gt_power, color=COLORS["gt"], lw=1.05, label="GT", zorder=3)
        axes[1].plot(ours_freq, ours_power, color=COLORS["ours"], lw=0.95, label="Ours", zorder=2)
        axes[1].set_title("(b) Normalized power spectrum", pad=2.0)
        axes[1].set_xlabel("Frequency (Hz)")
        axes[1].set_ylabel("Normalized power")
        axes[1].set_xlim(0.5, 3.0)
        axes[1].set_ylim(-0.01, 1.05)
        axes[1].grid(alpha=0.16, linewidth=0.45)
        axes[1].legend(frameon=False, ncol=2, loc="upper right", handlelength=1.5, columnspacing=0.8)

        fig.subplots_adjust(left=0.18, right=0.99, bottom=0.12, top=0.95, hspace=0.56)
        save_both(fig, "buaa_ours_gt_waveform_psd_singlecol")
    return record_id, improvement


def hr_scatter(rows: list[dict[str, str]]) -> None:
    """Plot GT-vs-predicted HR for Baseline and Ours in two compact panels."""
    specs = (
        ("PRETRAINED_BASELINE", "Baseline", COLORS["baseline"], 4.382),
        ("FREQ010_PSD100", "Ours", COLORS["ours"], 2.393),
    )
    all_gt = np.asarray([float(row["gt_hr"]) for row in rows], dtype=float)
    all_pred = np.asarray([float(row["pred_hr"]) for row in rows], dtype=float)
    lower = float(np.floor(min(np.min(all_gt), np.min(all_pred)) / 5.0) * 5.0)
    upper = float(np.ceil(max(np.max(all_gt), np.max(all_pred)) / 5.0) * 5.0)

    with plt.rc_context({
        "font.size": 6.3,
        "axes.titlesize": 7.0,
        "axes.labelsize": 6.5,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
    }):
        fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.78), sharex=True, sharey=True)
        for ax, (variant, label, color, mae) in zip(axes, specs):
            selected = [row for row in rows if row["variant"] == variant]
            gt = np.asarray([float(row["gt_hr"]) for row in selected], dtype=float)
            pred = np.asarray([float(row["pred_hr"]) for row in selected], dtype=float)
            ax.plot([lower, upper], [lower, upper], color="#6b7280", lw=0.8, ls="--", zorder=1)
            ax.scatter(gt, pred, s=10, facecolor=color, edgecolor="white", linewidth=0.25, alpha=0.58, zorder=2)
            ax.set_title(f"{label}  (MAE={mae:.3f})", pad=2.0)
            ax.set_xlim(lower, upper)
            ax.set_ylim(lower, upper)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.15, linewidth=0.45)
            ax.set_xlabel("GT HR (bpm)")
        axes[0].set_ylabel("Predicted HR (bpm)")
        fig.subplots_adjust(left=0.15, right=0.99, bottom=0.24, top=0.87, wspace=0.08)
        save_both(fig, "buaa_hr_scatter_singlecol")


def grouped_analysis(rows: list[dict[str, str]]) -> None:
    values = []
    for row in rows:
        record = int(row["record_id"])
        values.append(
            {
                "variant": row["variant"],
                "seed": int(row["seed"]),
                "record_id": record,
                "subject": record // 100,
                "illumination_index": record % 100,
                "absolute_error": float(row["absolute_error"]),
                "squared_error": float(row["squared_error"]),
            }
        )

    subject_rows: list[dict] = []
    for variant in ("PRETRAINED_BASELINE", "FREQ010_PSD100"):
        for subject in sorted({row["subject"] for row in values}):
            selected = [row for row in values if row["variant"] == variant and row["subject"] == subject]
            subject_rows.append(
                {
                    "variant": variant,
                    "subject": subject,
                    "n_seed_records": len(selected),
                    "mae": float(np.mean([row["absolute_error"] for row in selected])),
                    "rmse": float(np.sqrt(np.mean([row["squared_error"] for row in selected]))),
                }
            )
    write_csv(RESULT_DIR / "buaa_improve_final_v3_subject_analysis.csv", subject_rows)

    subjects = sorted({row["subject"] for row in subject_rows})
    x = np.arange(len(subjects))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for offset, variant, label, color in (
        (-width / 2, "PRETRAINED_BASELINE", "Baseline", COLORS["baseline"]),
        (width / 2, "FREQ010_PSD100", "Ours", COLORS["ours"]),
    ):
        metric = [next(row["mae"] for row in subject_rows if row["variant"] == variant and row["subject"] == s) for s in subjects]
        ax.bar(x + offset, metric, width, label=label, color=color)
    ax.set(xlabel="Held-out subject", ylabel="MAE (bpm)", xticks=x, xticklabels=[str(s) for s in subjects])
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_both(fig, "buaa_subject_mae")

    illumination_rows: list[dict] = []
    for variant in ("PRETRAINED_BASELINE", "FREQ010_PSD100"):
        for illumination in sorted({row["illumination_index"] for row in values}):
            selected = [
                row for row in values
                if row["variant"] == variant and row["illumination_index"] == illumination
            ]
            illumination_rows.append(
                {
                    "variant": variant,
                    "illumination_index": illumination,
                    "n_seed_records": len(selected),
                    "mae": float(np.mean([row["absolute_error"] for row in selected])),
                    "rmse": float(np.sqrt(np.mean([row["squared_error"] for row in selected]))),
                }
            )
    write_csv(RESULT_DIR / "buaa_improve_final_v3_illumination_analysis.csv", illumination_rows)

    illuminations = sorted({row["illumination_index"] for row in illumination_rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), sharex=True)
    for ax, metric, ylabel in zip(axes, ("mae", "rmse"), ("MAE (bpm)", "RMSE (bpm)")):
        for variant, label, color, marker in (
            ("PRETRAINED_BASELINE", "Baseline", COLORS["baseline"], "o"),
            ("FREQ010_PSD100", "Ours", COLORS["ours"], "s"),
        ):
            y = [next(row[metric] for row in illumination_rows if row["variant"] == variant and row["illumination_index"] == i) for i in illuminations]
            ax.plot(illuminations, y, marker=marker, color=color, lw=1.4, ms=4, label=label)
        ax.set(xlabel="Illumination index", ylabel=ylabel, xticks=illuminations)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_both(fig, "buaa_illumination_analysis")

    # Compact single-column version used in the manuscript after adding the
    # HR scatter plots. The top panel spans the column; the two illumination
    # panels share the lower row.
    with plt.rc_context({
        "font.size": 6.2,
        "axes.titlesize": 6.7,
        "axes.labelsize": 6.2,
        "xtick.labelsize": 5.6,
        "ytick.labelsize": 5.6,
        "legend.fontsize": 5.5,
    }):
        fig = plt.figure(figsize=(3.45, 2.70))
        grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.0), hspace=0.52, wspace=0.33)
        ax_subject = fig.add_subplot(grid[0, :])
        for offset, variant, item_label, color in (
            (-width / 2, "PRETRAINED_BASELINE", "Baseline", COLORS["baseline"]),
            (width / 2, "FREQ010_PSD100", "Ours", COLORS["ours"]),
        ):
            metric = [
                next(row["mae"] for row in subject_rows if row["variant"] == variant and row["subject"] == s)
                for s in subjects
            ]
            ax_subject.bar(x + offset, metric, width, label=item_label, color=color)
        ax_subject.set(
            xlabel="Held-out subject", ylabel="MAE (bpm)",
            xticks=x, xticklabels=[str(s) for s in subjects],
        )
        ax_subject.set_title("(a) Subject-wise MAE", pad=1.5)
        ax_subject.grid(axis="y", alpha=0.18, linewidth=0.45)
        # Keep the legend clear of both the right border and the tallest bar.
        # The upper-left empty area has enough vertical clearance for the
        # subject-wise bars while preserving the centered panel title.
        ax_subject.legend(
            frameon=False,
            ncol=2,
            loc="upper left",
            bbox_to_anchor=(0.02, 0.98),
            handlelength=1.15,
            handletextpad=0.45,
            columnspacing=0.8,
            borderaxespad=0.0,
        )

        for ax, metric, ylabel, title in (
            (fig.add_subplot(grid[1, 0]), "mae", "MAE (bpm)", "(b) Illumination MAE"),
            (fig.add_subplot(grid[1, 1]), "rmse", "RMSE (bpm)", "(c) Illumination RMSE"),
        ):
            for variant, item_label, color, marker in (
                ("PRETRAINED_BASELINE", "Baseline", COLORS["baseline"], "o"),
                ("FREQ010_PSD100", "Ours", COLORS["ours"], "s"),
            ):
                y = [
                    next(
                        row[metric] for row in illumination_rows
                        if row["variant"] == variant and row["illumination_index"] == i
                    )
                    for i in illuminations
                ]
                ax.plot(illuminations, y, marker=marker, color=color, lw=1.0, ms=2.6, label=item_label)
            ax.set(xlabel="Illumination index", ylabel=ylabel, xticks=illuminations)
            ax.set_title(title, pad=1.5)
            ax.grid(alpha=0.18, linewidth=0.45)
        fig.subplots_adjust(left=0.14, right=0.99, bottom=0.13, top=0.96)
        save_both(fig, "buaa_group_analysis_singlecol")


def compose_paper_panels() -> None:
    waveform = Image.open(OUT_DIR / "buaa_waveform_comparison.png").convert("RGB")
    psd = Image.open(OUT_DIR / "buaa_psd_comparison.png").convert("RGB")
    width = max(waveform.width, psd.width)
    canvas = Image.new("RGB", (width, waveform.height + psd.height), "white")
    canvas.paste(waveform, ((width - waveform.width) // 2, 0))
    canvas.paste(psd, ((width - psd.width) // 2, waveform.height))
    canvas.save(OUT_DIR / "buaa_spectrum_waveform_panel.png", dpi=(300, 300))

    subject = Image.open(OUT_DIR / "buaa_subject_mae.png").convert("RGB")
    illumination = Image.open(OUT_DIR / "buaa_illumination_analysis.png").convert("RGB")
    target_height = min(subject.height, illumination.height)
    subject = subject.resize((round(subject.width * target_height / subject.height), target_height), Image.Resampling.LANCZOS)
    illumination = illumination.resize((round(illumination.width * target_height / illumination.height), target_height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (subject.width + illumination.width, target_height), "white")
    canvas.paste(subject, (0, 0))
    canvas.paste(illumination, (subject.width, 0))
    canvas.save(OUT_DIR / "buaa_group_analysis_panel.png", dpi=(300, 300))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_csv(RECORD_METRICS)
    variants = {row["variant"] for row in rows}
    if not {"PRETRAINED_BASELINE", "FREQ010_PSD100"}.issubset(variants):
        raise ValueError(f"Missing variants in {RECORD_METRICS}: {variants}")
    record_id, improvement = waveform_and_psd(rows)
    hr_scatter(rows)
    grouped_analysis(rows)
    compose_paper_panels()
    REPORT.write_text(
        "\n".join(
            [
                "# BUAA PhysFormer V3 定性与分组分析",
                "",
                "## 分析原则",
                "",
                "所有受试者级与照度级指标均由三个冻结 seed 的逐记录结果汇总。波形与 PSD 图使用 seed0；代表记录不是按最大提升挑选，而是在所有正向改善记录中选择改善幅度的中位案例，以降低只展示极端样本的偏差。",
                "",
                f"代表记录为 `{record_id}`，其 seed0 绝对心率误差相对 Baseline 减少 {improvement:.3f} bpm。记录编号按项目 BUAA 加载协议解码为 `subject = record_id // 100`、`illumination_index = record_id % 100`。",
                "",
                "## 生成内容",
                "",
                "- `assets/analysis/buaa_waveform_comparison.(png|svg)`：重建并标准化后的短时波形。",
                "- `assets/analysis/buaa_psd_comparison.(png|svg)`：0.5--3.5 Hz 归一化功率谱及 0.75--2.5 Hz 生理频带。",
                "- `assets/analysis/buaa_waveform_psd_two_curve_singlecol.(png|svg)`：单栏四子图，每个子图仅比较 GT 与一种预测。",
                "- `assets/analysis/buaa_ours_gt_waveform_psd_singlecol.(png|svg)`：修订后的单栏图 2；波形与频谱均仅显示本文方法和 GT。",
                "- `assets/analysis/buaa_hr_scatter_singlecol.(png|svg)`：Baseline 与本文方法的 GT-HR/预测 HR 散点图。",
                "- `assets/analysis/buaa_subject_mae.(png|svg)`：四名 held-out 受试者的跨 seed MAE。",
                "- `assets/analysis/buaa_illumination_analysis.(png|svg)`：照度索引 5--10 的跨 seed MAE/RMSE。",
                "- `assets/analysis/buaa_group_analysis_singlecol.(png|svg)`：供单栏排版的受试者/照度三子图。",
                "- `assets/analysis/buaa_spectrum_waveform_panel.png` 与 `buaa_group_analysis_panel.png`：供双栏论文直接排版的组合图。",
                "",
                "对应绘图数据均保存在 `results/buaa_improve_final_v3_*_analysis.csv` 或 `*_plot_data.csv`，可在投稿排版时重新设定字体与尺寸。",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"representative_record={record_id} improvement={improvement:.3f}")
    print(f"figures={OUT_DIR.relative_to(ROOT)} report={REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
