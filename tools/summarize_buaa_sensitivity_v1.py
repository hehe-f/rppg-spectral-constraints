#!/usr/bin/env python3
"""Summarize the BUAA PSD-distance and band-sensitivity run logs."""

from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs" / "buaa_audit_20260808" / "sensitivity"
OUT_DIR = ROOT / "results" / "buaa_audit_20260808"
RUN_RE = re.compile(r"BUAA_SENS_(?P<variant>[A-Z0-9_]+)_seed(?P<seed>\d+)\.log$")
METRICS = {
    "mae": re.compile(r"FFT MAE \(FFT Label\):\s*([-+0-9.eE]+)"),
    "rmse": re.compile(r"FFT RMSE \(FFT Label\):\s*([-+0-9.eE]+)"),
    "pearson": re.compile(r"FFT Pearson \(FFT Label\):\s*([-+0-9.eE]+)"),
    "snr": re.compile(r"FFT SNR \(FFT Label\):\s*([-+0-9.eE]+)"),
}


def main() -> None:
    rows = []
    for path in sorted(LOG_DIR.glob("*.log")):
        match = RUN_RE.fullmatch(path.name)
        if not match:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        row = dict(match.groupdict())
        for name, pattern in METRICS.items():
            values = pattern.findall(text)
            if not values:
                break
            row[name] = float(values[-1])
        else:
            rows.append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detail = OUT_DIR / "sensitivity_seed_metrics.csv"
    fields = ["variant", "seed", *METRICS]
    with detail.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    aggregate = []
    for variant in sorted({row["variant"] for row in rows}):
        selected = [row for row in rows if row["variant"] == variant]
        out = {"variant": variant, "seeds": len(selected)}
        for metric in METRICS:
            values = [float(row[metric]) for row in selected]
            out[f"{metric}_mean"] = statistics.mean(values)
            out[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
        aggregate.append(out)

    aggregate_path = OUT_DIR / "sensitivity_aggregate.csv"
    if aggregate:
        fields = list(aggregate[0])
        with aggregate_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(aggregate)

    print(f"complete_runs={len(rows)}/30")
    for row in aggregate:
        print(row)


if __name__ == "__main__":
    main()
