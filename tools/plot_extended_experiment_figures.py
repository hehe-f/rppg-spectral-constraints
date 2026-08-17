#!/usr/bin/env python3
"""Generate the additional experiment figures without changing the manuscript."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "assets/analysis/extended"
RESULT_DIR = ROOT / "results"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural_methods.loss.FrequencyPriorLoss import (
    band_outside_energy_ratio,
    normalized_band_psd_loss,
)
from tools.plot_buaa_improve_final_v3_analysis import load_pickle


COLORS = {"Baseline": "#d55e00", "Ours": "#0072b2", "Freq+PSD": "#0072b2"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(ASSET_DIR / f"{stem}.{suffix}", dpi=350, bbox_inches="tight")
    plt.close(fig)


def spectral_diagnostics() -> None:
    root = ROOT / "runs/buaa_improve_final_v3_test/BUAA_PHYSFORMER_DN160_128/saved_test_outputs"
    rows = []
    for path in sorted(root.glob("*.pickle")):
        variant = "Baseline" if "pretrained_baseline" in path.name else "Ours"
        seed_match = re.search(r"seed(\d+)", path.name)
        if seed_match is None:
            raise ValueError(path)
        seed = int(seed_match.group(1))
        saved = load_pickle(path)
        fs = float(saved["fs"])
        for record_id in sorted(saved["predictions"]):
            outside = []
            psd = []
            pred_chunks = saved["predictions"][record_id]
            label_chunks = saved["labels"][record_id]
            for chunk_id in sorted(pred_chunks):
                prediction = pred_chunks[chunk_id].detach().cpu().reshape(-1).float()
                label = label_chunks[chunk_id].detach().cpu().reshape(-1).float()
                outside.append(float(band_outside_energy_ratio(prediction, fs, 0.75, 2.5)))
                psd.append(float(normalized_band_psd_loss(prediction, label, fs, 0.75, 2.5, "mse")))
            rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "record_id": record_id,
                    "chunks": len(outside),
                    "outside_energy_ratio": float(np.mean(outside)),
                    "inband_normalized_psd_mse": float(np.mean(psd)),
                }
            )
    write_csv(RESULT_DIR / "buaa_spectral_constraint_record_diagnostics.csv", rows)

    rng = np.random.default_rng(20260730)
    metrics = (
        ("outside_energy_ratio", "Out-of-band energy ratio", "(a) Physiological-band plausibility"),
        ("inband_normalized_psd_mse", "Normalized in-band PSD MSE", "(b) In-band spectral alignment"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65))
    for ax, (field, ylabel, title) in zip(axes, metrics):
        arrays = [np.asarray([float(r[field]) for r in rows if r["variant"] == name]) for name in ("Baseline", "Ours")]
        bp = ax.boxplot(arrays, positions=(1, 2), widths=0.48, patch_artist=True, showfliers=False)
        for patch, name in zip(bp["boxes"], ("Baseline", "Ours")):
            patch.set_facecolor(COLORS[name])
            patch.set_alpha(0.24)
            patch.set_edgecolor(COLORS[name])
        for index, (values, name) in enumerate(zip(arrays, ("Baseline", "Ours")), start=1):
            x = index + rng.normal(0, 0.045, size=len(values))
            ax.scatter(x, values, s=8, alpha=0.36, color=COLORS[name], linewidths=0)
            mean = float(np.mean(values))
            ax.scatter(index, mean, marker="D", s=30, color=COLORS[name], edgecolor="white", linewidth=0.6, zorder=5)
            ax.text(index, mean, f"  {mean:.3f}" if field == "outside_energy_ratio" else f"  {mean:.4f}", fontsize=7, va="center")
        ax.set_xticks((1, 2), ("Baseline", "Ours"))
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    save(fig, "buaa_aggregate_spectral_diagnostics")


def bland_altman() -> None:
    rows = read_csv(RESULT_DIR / "buaa_improve_final_v3_record_metrics.csv")
    names = (("PRETRAINED_BASELINE", "Baseline"), ("FREQ010_PSD100", "Ours"))
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.75), sharex=True, sharey=True)
    summary = []
    for ax, (variant, label) in zip(axes, names):
        selected = [row for row in rows if row["variant"] == variant]
        gt = np.asarray([float(row["gt_hr"]) for row in selected])
        pred = np.asarray([float(row["pred_hr"]) for row in selected])
        mean_hr = (gt + pred) / 2.0
        difference = pred - gt
        bias = float(np.mean(difference))
        sd = float(np.std(difference, ddof=1))
        low, high = bias - 1.96 * sd, bias + 1.96 * sd
        ax.scatter(mean_hr, difference, s=17, alpha=0.58, color=COLORS[label], edgecolor="white", linewidth=0.25)
        ax.axhline(bias, color="#24292f", lw=1.0, label=f"Bias {bias:.2f}")
        ax.axhline(low, color="#666666", lw=0.9, ls="--", label=f"95% LoA [{low:.2f}, {high:.2f}]")
        ax.axhline(high, color="#666666", lw=0.9, ls="--")
        ax.set_title(f"{'(a)' if label == 'Baseline' else '(b)'} {label}", fontsize=9)
        ax.set_xlabel("Mean of GT and predicted HR (bpm)")
        ax.grid(alpha=0.16)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        summary.append({"variant": label, "n": len(difference), "bias": bias, "sd": sd, "loa_low": low, "loa_high": high})
    axes[0].set_ylabel("Predicted HR - GT HR (bpm)")
    fig.tight_layout()
    save(fig, "buaa_bland_altman")
    write_csv(RESULT_DIR / "buaa_bland_altman_summary.csv", summary)


def parse_validation_curve(path: Path) -> list[float]:
    pattern = re.compile(r"validation record HR MAE:\s+([0-9.eE+-]+)")
    return [float(match.group(1)) for match in pattern.finditer(path.read_text(encoding="utf-8", errors="ignore"))]


def validation_curves() -> None:
    logs = []
    for seed in range(3):
        if seed == 0:
            baseline = ROOT / "logs/rhythmformer_crossdataset_seed0/COHFACE_RHYTHMFORMER_BASELINE_seed0.log"
            method = ROOT / "logs/rhythmformer_cohface_style_v1/COHFACE_RHYTHMFORMER_FREQPSD_LIGHTAUG_P025_E5_seed0.log"
        else:
            base_dir = ROOT / "logs/rhythmformer_cohface_style_v1_multiseed"
            baseline = base_dir / f"COHFACE_RHYTHMFORMER_BASELINE_E5_seed{seed}.log"
            method = base_dir / f"COHFACE_RHYTHMFORMER_FREQPSD_LIGHTAUG_P025_E5_seed{seed}.log"
        logs.extend((("Baseline", seed, baseline), ("Freq+PSD+LightStyle", seed, method)))

    rows = []
    curves = defaultdict(dict)
    for variant, seed, path in logs:
        values = parse_validation_curve(path)
        if len(values) != 5:
            raise RuntimeError(f"Expected five validation points in {path}, found {len(values)}")
        curves[variant][seed] = values
        best = int(np.argmin(values))
        for epoch, value in enumerate(values):
            rows.append({"variant": variant, "seed": seed, "epoch": epoch, "valid_record_hr_mae": value, "selected": int(epoch == best), "log": path.relative_to(ROOT).as_posix()})
    write_csv(RESULT_DIR / "cohface_hrmae_selection_curves.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65), sharey=True)
    variants = ("Baseline", "Freq+PSD+LightStyle")
    palette = ("#d55e00", "#0072b2")
    for ax, variant, color in zip(axes, variants, palette):
        values = []
        for seed in range(3):
            curve = np.asarray(curves[variant][seed])
            values.append(curve)
            ax.plot(range(5), curve, color=color, alpha=0.32, lw=1.0, marker="o", ms=3, label=f"seed {seed}")
            epoch = int(np.argmin(curve))
            ax.scatter(epoch, curve[epoch], marker="*", s=70, color=color, edgecolor="#24292f", linewidth=0.45, zorder=4)
        mean = np.mean(np.stack(values), axis=0)
        ax.plot(range(5), mean, color=color, lw=2.0, marker="o", ms=3.5, label="mean")
        ax.set_title(f"{'(a)' if variant == 'Baseline' else '(b)'} {variant}", fontsize=9)
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(5))
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, fontsize=6.8, ncol=2)
    axes[0].set_ylabel("Validation record-level HR-MAE (bpm)")
    fig.tight_layout()
    save(fig, "cohface_hrmae_checkpoint_selection")


def cross_dataset_pairs() -> None:
    specs = (
        ("BUAA-MIHR", RESULT_DIR / "buaa_rhythmformer_multiseed_results.csv", "Freq+PSD"),
        ("TokyoTech-IBI", RESULT_DIR / "tokyotech_rhythmformer_tune_v1_multiseed_results.csv", "Freq+PSD"),
        ("COHFACE", RESULT_DIR / "cohface_rhythmformer_style_v1_multiseed_results.csv", "Freq+PSD+LightStyle"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.5))
    for column, (dataset, path, method_name) in enumerate(specs):
        rows = read_csv(path)
        for row_index, (field, ylabel) in enumerate((("mae", "MAE (bpm)"), ("snr_db", "SNR (dB)"))):
            ax = axes[row_index, column]
            for seed in range(3):
                baseline = next(float(r[field]) for r in rows if int(r["seed"]) == seed and r["variant"] == "Baseline")
                method = next(float(r[field]) for r in rows if int(r["seed"]) == seed and r["variant"] == method_name)
                ax.plot((0, 1), (baseline, method), color="#777777", alpha=0.55, lw=0.8)
                ax.scatter(0, baseline, color=COLORS["Baseline"], s=24, zorder=3)
                ax.scatter(1, method, color=COLORS["Ours"], s=24, zorder=3)
            ax.set_xticks((0, 1), ("Baseline", "Ours"), rotation=12)
            ax.set_ylabel(ylabel if column == 0 else "")
            ax.grid(axis="y", alpha=0.18)
            if row_index == 0:
                ax.set_title(f"({chr(97 + column)}) {dataset}", fontsize=9)
    fig.tight_layout()
    save(fig, "rhythmformer_crossdataset_paired_results")


def style_ablation_if_available() -> None:
    path = RESULT_DIR / "cohface_rhythmformer_style_ablation_results.csv"
    if not path.exists():
        return
    rows = read_csv(path)
    variants = ("Baseline", "Freq+PSD", "Freq+PSD+LightStyle")
    labels = ("Baseline", "Freq+PSD", "Freq+PSD\n+LightStyle")
    colors = ("#d55e00", "#009e73", "#0072b2")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.75))
    for ax, field, ylabel in zip(axes, ("mae", "rmse", "pearson"), ("MAE (bpm)", "RMSE (bpm)", "Pearson R")):
        for index, (variant, color) in enumerate(zip(variants, colors)):
            values = np.asarray([float(r[field]) for r in rows if r["variant"] == variant])
            ax.scatter(np.full(len(values), index), values, color=color, s=28, alpha=0.72, zorder=3)
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1))
            ax.errorbar(index, mean, yerr=sd, fmt="D", ms=5, color=color, ecolor=color, capsize=3, lw=1.2, zorder=4)
        ax.set_xticks(range(3), labels, fontsize=7)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_title("(a) Mean absolute error", fontsize=9)
    axes[1].set_title("(b) Root-mean-square error", fontsize=9)
    axes[2].set_title("(c) Correlation", fontsize=9)
    fig.tight_layout()
    save(fig, "cohface_style_augmentation_ablation")


def checkpoint_criterion_if_available() -> None:
    comparison_path = RESULT_DIR / "cohface_checkpoint_selection_comparison.csv"
    loss_curve_path = RESULT_DIR / "cohface_validation_waveform_loss_curves.csv"
    hr_curve_path = RESULT_DIR / "cohface_hrmae_selection_curves.csv"
    if not comparison_path.exists() or not loss_curve_path.exists():
        return
    comparison = read_csv(comparison_path)
    loss_rows = read_csv(loss_curve_path)
    hr_rows = read_csv(hr_curve_path)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    variants = ("Baseline", "Freq+PSD+LightStyle")
    colors = ("#d55e00", "#0072b2")
    for variant, color in zip(variants, colors):
        loss_curves = []
        hr_curves = []
        for seed in range(3):
            loss = np.asarray([float(r["valid_loss"]) for r in loss_rows if r["variant"] == variant and int(r["seed"]) == seed])
            hr = np.asarray([float(r["valid_record_hr_mae"]) for r in hr_rows if r["variant"] == variant and int(r["seed"]) == seed])
            loss_curves.append(loss / loss[0])
            hr_curves.append(hr / hr[0])
        axes[0].plot(range(5), np.mean(loss_curves, axis=0), color=color, marker="o", ms=3, lw=1.6, label=variant)
        axes[1].plot(range(5), np.mean(hr_curves, axis=0), color=color, marker="o", ms=3, lw=1.6, label=variant)
    axes[0].set_title("(a) Validation waveform loss", fontsize=8.5)
    axes[1].set_title("(b) Validation HR-MAE", fontsize=8.5)
    for ax in axes[:2]:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Normalized value")
        ax.set_xticks(range(5))
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, fontsize=6.2)

    for variant, color in zip(variants, colors):
        for seed in range(3):
            loss_mae = next(float(r["mae"]) for r in comparison if r["variant"] == variant and int(r["seed"]) == seed and r["criterion"] == "Waveform loss")
            hr_mae = next(float(r["mae"]) for r in comparison if r["variant"] == variant and int(r["seed"]) == seed and r["criterion"] == "HR-MAE")
            axes[2].plot((0, 1), (loss_mae, hr_mae), color=color, alpha=0.55, lw=0.9)
            axes[2].scatter((0, 1), (loss_mae, hr_mae), color=color, s=20)
    axes[2].set_xticks((0, 1), ("Waveform\nloss", "HR-MAE"))
    axes[2].set_ylabel("Test MAE (bpm)")
    axes[2].set_title("(c) Selected-checkpoint outcome", fontsize=8.5)
    axes[2].grid(axis="y", alpha=0.18)
    fig.tight_layout()
    save(fig, "cohface_checkpoint_criterion_comparison")


def main() -> None:
    spectral_diagnostics()
    bland_altman()
    validation_curves()
    cross_dataset_pairs()
    style_ablation_if_available()
    checkpoint_criterion_if_available()
    print(f"Extended experiment figures written to {ASSET_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
