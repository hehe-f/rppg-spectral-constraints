#!/usr/bin/env python3
"""Summarize the style and checkpoint-selection experiments."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics_from_log(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    patterns = {
        "mae": r"FFT MAE \(FFT Label\):\s*([-+0-9.eE]+)",
        "rmse": r"FFT RMSE \(FFT Label\):\s*([-+0-9.eE]+)",
        "pearson": r"FFT Pearson \(FFT Label\):\s*([-+0-9.eE]+)",
        "snr_db": r"FFT SNR \(FFT Label\):\s*([-+0-9.eE]+)",
    }
    metrics = {}
    for name, pattern in patterns.items():
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f"Missing {name} in {path}")
        metrics[name] = float(match.group(1))
    return metrics


def style_ablation() -> None:
    rows = []
    final_rows = read_csv(RESULTS / "cohface_rhythmformer_style_v1_multiseed_results.csv")
    for row in final_rows:
        rows.append(
            {
                "dataset": "COHFACE",
                "model": "RhythmFormer",
                "variant": row["variant"],
                "seed": int(row["seed"]),
                "best_epoch": int(row["best_epoch"]),
                "valid_hr_mae": float(row["best_valid_record_hr_mae"]),
                "mae": float(row["mae"]),
                "rmse": float(row["rmse"]),
                "pearson": float(row["pearson"]),
                "snr_db": float(row["snr_db"]),
                "style_probability": 0.25 if "LightStyle" in row["variant"] else 0.0,
                "source": "results/cohface_rhythmformer_style_v1_multiseed_results.csv",
            }
        )

    seed0 = next(
        row
        for row in read_csv(RESULTS / "rhythmformer_crossdataset_seed0_results.csv")
        if row["dataset"] == "COHFACE" and row["variant"] == "Freq+PSD"
    )
    rows.append(
        {
            "dataset": "COHFACE",
            "model": "RhythmFormer",
            "variant": "Freq+PSD",
            "seed": 0,
            "best_epoch": int(seed0["best_epoch"]),
            "valid_hr_mae": float(seed0["best_valid_record_hr_mae"]),
            "mae": float(seed0["mae"]),
            "rmse": float(seed0["rmse"]),
            "pearson": float(seed0["pearson"]),
            "snr_db": float(seed0["snr_db"]),
            "style_probability": 0.0,
            "source": "results/rhythmformer_crossdataset_seed0_results.csv",
        }
    )
    for seed in (1, 2):
        train_log = ROOT / f"logs/rhythmformer_cohface_style_ablation/COHFACE_RHYTHMFORMER_FREQPSD_NOSTYLE_E5_seed{seed}.log"
        test_log = ROOT / f"logs/rhythmformer_cohface_style_ablation_test/COHFACE_FREQPSD_NOSTYLE_SEED{seed}_TEST.log"
        train_text = train_log.read_text(encoding="utf-8", errors="ignore")
        epoch_match = re.search(r"best trained epoch:\s*(\d+),\s*min_val_loss:\s*([-+0-9.eE]+)", train_text)
        if epoch_match is None:
            raise ValueError(train_log)
        rows.append(
            {
                "dataset": "COHFACE",
                "model": "RhythmFormer",
                "variant": "Freq+PSD",
                "seed": seed,
                "best_epoch": int(epoch_match.group(1)),
                "valid_hr_mae": float(epoch_match.group(2)),
                **metrics_from_log(test_log),
                "style_probability": 0.0,
                "source": test_log.relative_to(ROOT).as_posix(),
            }
        )
    order = {"Baseline": 0, "Freq+PSD": 1, "Freq+PSD+LightStyle": 2}
    rows.sort(key=lambda row: (order[row["variant"]], int(row["seed"])))
    if any(sum(row["variant"] == variant for row in rows) != 3 for variant in order):
        raise RuntimeError("Style ablation must contain exactly three seeds per variant")
    write_csv(RESULTS / "cohface_rhythmformer_style_ablation_results.csv", rows)

    aggregate = []
    for variant in order:
        selected = [row for row in rows if row["variant"] == variant]
        item = {"dataset": "COHFACE", "model": "RhythmFormer", "variant": variant, "n_seeds": 3}
        for metric in ("mae", "rmse", "pearson", "snr_db"):
            values = np.asarray([float(row[metric]) for row in selected])
            item[f"{metric}_mean"] = float(np.mean(values))
            item[f"{metric}_sd"] = float(np.std(values, ddof=1))
        aggregate.append(item)
    write_csv(RESULTS / "cohface_rhythmformer_style_ablation_aggregate.csv", aggregate)


def parse_loss_audits() -> list[dict]:
    rows = []
    for path in sorted((ROOT / "logs/cohface_checkpoint_selection_audit").glob("*_loss.csv.log")):
        identity = re.fullmatch(r"(baseline|style)_seed(\d+)_loss\.csv\.log", path.name)
        if identity is None:
            continue
        variant = "Baseline" if identity.group(1) == "baseline" else "Freq+PSD+LightStyle"
        seed = int(identity.group(2))
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            fields = line.split(",")
            if len(fields) == 5 and fields[1] == "loss":
                rows.append({"variant": variant, "seed": seed, "epoch": int(fields[2]), "valid_loss": float(fields[3]), "checkpoint": fields[4]})
    if len(rows) != 30:
        raise RuntimeError(f"Expected 30 validation-loss rows, found {len(rows)}")
    write_csv(RESULTS / "cohface_validation_waveform_loss_curves.csv", rows)
    return rows


def checkpoint_selection() -> None:
    loss_rows = parse_loss_audits()
    hr_curve_rows = read_csv(RESULTS / "cohface_hrmae_selection_curves.csv")
    existing = read_csv(RESULTS / "cohface_rhythmformer_style_v1_multiseed_results.csv")
    comparison = []
    changed_logs = {
        ("Baseline", 0): ROOT / "logs/cohface_checkpoint_selection_audit_test/BASELINE_SEED0_LOSS_EPOCH4.log",
        ("Baseline", 1): ROOT / "logs/cohface_checkpoint_selection_audit_test/BASELINE_SEED1_LOSS_EPOCH3.log",
        ("Freq+PSD+LightStyle", 1): ROOT / "logs/cohface_checkpoint_selection_audit_test/STYLE_SEED1_LOSS_EPOCH3.log",
        ("Freq+PSD+LightStyle", 2): ROOT / "logs/cohface_checkpoint_selection_audit_test/STYLE_SEED2_LOSS_EPOCH4.log",
    }
    for variant in ("Baseline", "Freq+PSD+LightStyle"):
        for seed in range(3):
            hr_source = next(row for row in existing if row["variant"] == variant and int(row["seed"]) == seed)
            hr_epoch = int(hr_source["best_epoch"])
            loss_candidates = [row for row in loss_rows if row["variant"] == variant and int(row["seed"]) == seed]
            loss_selected = min(loss_candidates, key=lambda row: float(row["valid_loss"]))
            loss_epoch = int(loss_selected["epoch"])
            hr_curve = next(row for row in hr_curve_rows if row["variant"] == variant and int(row["seed"]) == seed and int(row["epoch"]) == hr_epoch)
            comparison.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "criterion": "HR-MAE",
                    "selected_epoch": hr_epoch,
                    "validation_value": float(hr_curve["valid_record_hr_mae"]),
                    "mae": float(hr_source["mae"]),
                    "rmse": float(hr_source["rmse"]),
                    "pearson": float(hr_source["pearson"]),
                    "snr_db": float(hr_source["snr_db"]),
                    "source": "results/cohface_rhythmformer_style_v1_multiseed_results.csv",
                }
            )
            if loss_epoch == hr_epoch:
                loss_metrics = {name: float(hr_source[name]) for name in ("mae", "rmse", "pearson", "snr_db")}
                source = "same checkpoint as HR-MAE"
            else:
                loss_metrics = metrics_from_log(changed_logs[(variant, seed)])
                source = changed_logs[(variant, seed)].relative_to(ROOT).as_posix()
            comparison.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "criterion": "Waveform loss",
                    "selected_epoch": loss_epoch,
                    "validation_value": float(loss_selected["valid_loss"]),
                    **loss_metrics,
                    "source": source,
                }
            )
    comparison.sort(key=lambda row: (row["variant"], int(row["seed"]), row["criterion"]))
    write_csv(RESULTS / "cohface_checkpoint_selection_comparison.csv", comparison)

    aggregate = []
    for variant in ("Baseline", "Freq+PSD+LightStyle"):
        for criterion in ("Waveform loss", "HR-MAE"):
            selected = [row for row in comparison if row["variant"] == variant and row["criterion"] == criterion]
            item = {"variant": variant, "criterion": criterion, "n_seeds": 3}
            for metric in ("mae", "rmse", "pearson", "snr_db"):
                values = np.asarray([float(row[metric]) for row in selected])
                item[f"{metric}_mean"] = float(np.mean(values))
                item[f"{metric}_sd"] = float(np.std(values, ddof=1))
            aggregate.append(item)
    write_csv(RESULTS / "cohface_checkpoint_selection_aggregate.csv", aggregate)


def buaa_checkpoint_selection() -> None:
    loss_rows = []
    for path in sorted((ROOT / "logs/buaa_checkpoint_selection_audit").glob("*_loss.csv.log")):
        identity = re.fullmatch(r"(baseline|freq_psd)_seed(\d+)_loss\.csv\.log", path.name)
        if identity is None:
            continue
        variant = "Baseline" if identity.group(1) == "baseline" else "Freq+PSD"
        seed = int(identity.group(2))
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            fields = line.split(",")
            if len(fields) == 5 and fields[1] == "loss":
                loss_rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "epoch": int(fields[2]),
                        "valid_loss": float(fields[3]),
                        "checkpoint": fields[4],
                    }
                )
    if len(loss_rows) != 30:
        raise RuntimeError(f"Expected 30 BUAA validation-loss rows, found {len(loss_rows)}")
    write_csv(RESULTS / "buaa_validation_waveform_loss_curves.csv", loss_rows)

    hr_rows = []
    log_locations = {
        ("Baseline", 0): ROOT / "logs/buaa_rhythmformer_seed0/BUAA_RHYTHMFORMER_BASELINE_seed0.log",
        ("Freq+PSD", 0): ROOT / "logs/buaa_rhythmformer_seed0/BUAA_RHYTHMFORMER_FREQ_PSD_seed0.log",
    }
    for variant, stem in (("Baseline", "BUAA_RHYTHMFORMER_BASELINE"), ("Freq+PSD", "BUAA_RHYTHMFORMER_FREQ_PSD")):
        for seed in (1, 2):
            log_locations[(variant, seed)] = ROOT / f"logs/buaa_rhythmformer_multiseed/{stem}_seed{seed}.log"
    for (variant, seed), path in log_locations.items():
        values = [float(value) for value in re.findall(r"validation record HR MAE:\s+([-+0-9.eE]+)", path.read_text(encoding="utf-8", errors="ignore"))]
        # Some logs contain an interrupted partial run followed by the complete
        # five-epoch rerun.  The final five values belong to the completed run.
        if len(values) < 5:
            raise RuntimeError(f"Expected at least five BUAA HR-MAE values in {path}, found {len(values)}")
        values = values[-5:]
        best = int(np.argmin(values))
        for epoch, value in enumerate(values):
            hr_rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "epoch": epoch,
                    "valid_record_hr_mae": value,
                    "selected": int(epoch == best),
                    "log": path.relative_to(ROOT).as_posix(),
                }
            )
    hr_rows.sort(key=lambda row: (row["variant"], int(row["seed"]), int(row["epoch"])))
    write_csv(RESULTS / "buaa_hrmae_selection_curves.csv", hr_rows)

    final_rows = read_csv(RESULTS / "buaa_rhythmformer_multiseed_results.csv")
    comparison = []
    for variant in ("Baseline", "Freq+PSD"):
        for seed in range(3):
            final = next(row for row in final_rows if row["variant"] == variant and int(row["seed"]) == seed)
            hr_epoch = int(final["best_epoch"])
            hr_value = next(float(row["valid_record_hr_mae"]) for row in hr_rows if row["variant"] == variant and int(row["seed"]) == seed and int(row["epoch"]) == hr_epoch)
            comparison.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "criterion": "HR-MAE",
                    "selected_epoch": hr_epoch,
                    "validation_value": hr_value,
                    "mae": float(final["mae"]),
                    "rmse": float(final["rmse"]),
                    "pearson": float(final["pearson"]),
                    "snr_db": float(final["snr_db"]),
                    "source": "results/buaa_rhythmformer_multiseed_results.csv",
                }
            )
            loss_selected = min(
                (row for row in loss_rows if row["variant"] == variant and int(row["seed"]) == seed),
                key=lambda row: float(row["valid_loss"]),
            )
            epoch = int(loss_selected["epoch"])
            prefix = "BASELINE" if variant == "Baseline" else "FREQPSD"
            path = ROOT / f"logs/buaa_checkpoint_selection_audit_test/{prefix}_SEED{seed}_LOSS_EPOCH{epoch}.log"
            comparison.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "criterion": "Waveform loss",
                    "selected_epoch": epoch,
                    "validation_value": float(loss_selected["valid_loss"]),
                    **metrics_from_log(path),
                    "source": path.relative_to(ROOT).as_posix(),
                }
            )
    comparison.sort(key=lambda row: (row["variant"], int(row["seed"]), row["criterion"]))
    write_csv(RESULTS / "buaa_checkpoint_selection_comparison.csv", comparison)

    aggregate = []
    for variant in ("Baseline", "Freq+PSD"):
        for criterion in ("Waveform loss", "HR-MAE"):
            selected = [row for row in comparison if row["variant"] == variant and row["criterion"] == criterion]
            item = {"variant": variant, "criterion": criterion, "n_seeds": 3}
            for metric in ("mae", "rmse", "pearson", "snr_db"):
                values = np.asarray([float(row[metric]) for row in selected])
                item[f"{metric}_mean"] = float(np.mean(values))
                item[f"{metric}_sd"] = float(np.std(values, ddof=1))
            aggregate.append(item)
    write_csv(RESULTS / "buaa_checkpoint_selection_aggregate.csv", aggregate)


def main() -> None:
    style_ablation()
    checkpoint_selection()
    buaa_checkpoint_selection()
    print("Extended experiment summaries generated.")


if __name__ == "__main__":
    main()
