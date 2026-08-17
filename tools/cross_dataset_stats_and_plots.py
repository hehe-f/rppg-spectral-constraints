#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Cross-dataset paired significance tests + plots.

Reads latest `multiseed_summary_per_run_*.csv` under each logs dir and produces:
- stats table (CSV + Markdown)
- per-dataset metric plots (PNG)

Assumptions:
- per-run CSV has columns: method, seed, MAE, RMSE, MAPE, Pearson, SNR (and optionally min_val_loss)
- method values include exactly: baseline, ours

Usage (defaults match this repo's current experiment folders):
  python tools/cross_dataset_stats_and_plots.py

Override logs dirs:
  python tools/cross_dataset_stats_and_plots.py \
    --dataset BUAA=runs/exp/_logs/buaa_multiseed5_v3 \
    --dataset COHFACE=runs/exp/_logs/cohface_multiseed5_v5 \
    --dataset TOKYOTECH=runs/exp/_logs/multiseed5

Multiple-comparison correction:
- Adds p_raw/p_adj columns when --p-adjust != none.
- Correction is applied across ALL rows in the output table (i.e., across all datasets+metrics).
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Headless plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from scipy import stats  # type: ignore
except Exception as e:  # pragma: no cover
    stats = None
    _SCIPY_IMPORT_ERROR = e


@dataclass(frozen=True)
class MetricSpec:
    name: str
    higher_is_better: bool


METRICS: List[MetricSpec] = [
    MetricSpec("MAE", higher_is_better=False),
    MetricSpec("RMSE", higher_is_better=False),
    MetricSpec("MAPE", higher_is_better=False),
    MetricSpec("Pearson", higher_is_better=True),
    MetricSpec("SNR", higher_is_better=True),
]

_TS_RE = re.compile(r"multiseed_summary_per_run_(\d{8}_\d{6})\.csv$")


def _pick_latest_per_run_csv(logs_dir: Path) -> Path:
    candidates = sorted(logs_dir.glob("multiseed_summary_per_run_*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No multiseed_summary_per_run_*.csv under {logs_dir}")

    with_ts: List[Tuple[str, Path]] = []
    no_ts: List[Path] = []
    for p in candidates:
        m = _TS_RE.match(p.name)
        if m:
            with_ts.append((m.group(1), p))
        else:
            no_ts.append(p)

    if with_ts:
        return sorted(with_ts, key=lambda t: t[0])[-1][1]

    return sorted(no_ts, key=lambda p: p.stat().st_mtime)[-1]


def _load_and_align(per_run_csv: Path, metric: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(per_run_csv)
    required = {"method", "seed", metric}
    missing = sorted(list(required - set(df.columns)))
    if missing:
        raise ValueError(f"{per_run_csv} missing columns {missing}; got {df.columns.tolist()}")

    df = df[df["method"].isin(["baseline", "ours"])].copy()

    # Ensure one row per (method, seed)
    dup = df.duplicated(subset=["method", "seed"]).any()
    if dup:
        raise ValueError(f"{per_run_csv} has duplicated (method, seed) rows")

    wide = df.pivot(index="seed", columns="method", values=metric)
    if "baseline" not in wide.columns or "ours" not in wide.columns:
        raise ValueError(f"{per_run_csv} does not contain both baseline and ours for metric={metric}")

    wide = wide.dropna(subset=["baseline", "ours"], how="any")
    seeds = wide.index.to_numpy()
    b = wide["baseline"].to_numpy(dtype=float)
    o = wide["ours"].to_numpy(dtype=float)
    return seeds, b, o


def _paired_stats(b: np.ndarray, o: np.ndarray, higher_is_better: bool) -> Dict[str, float]:
    d = o - b

    # Improvement direction
    if higher_is_better:
        improved = (d > 0).sum()
    else:
        improved = (d < 0).sum()

    out: Dict[str, float] = {
        "n": float(len(d)),
        "baseline_mean": float(np.mean(b)),
        "baseline_std": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "ours_mean": float(np.mean(o)),
        "ours_std": float(np.std(o, ddof=1)) if len(o) > 1 else 0.0,
        "delta_mean": float(np.mean(d)),
        "delta_std": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
        "delta_median": float(np.median(d)),
        "improved_count": float(improved),
    }

    # Paired Cohen's d (using std of differences)
    if len(d) > 1 and np.std(d, ddof=1) > 0:
        out["cohens_d_paired"] = float(np.mean(d) / np.std(d, ddof=1))
    else:
        out["cohens_d_paired"] = float("nan")

    if stats is None:
        out["p_ttest"] = float("nan")
        out["p_wilcoxon"] = float("nan")
        return out

    # Paired t-test
    try:
        out["p_ttest"] = float(stats.ttest_rel(o, b, nan_policy="omit").pvalue)
    except Exception:
        out["p_ttest"] = float("nan")

    # Wilcoxon signed-rank
    try:
        if len(d) >= 1 and not np.allclose(d, 0):
            out["p_wilcoxon"] = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
        else:
            out["p_wilcoxon"] = float("nan")
    except Exception:
        out["p_wilcoxon"] = float("nan")

    return out


def _adjust_pvalues(pvals: np.ndarray, method: str) -> np.ndarray:
    """Adjust p-values for multiple comparisons.

    Supported methods:
    - fdr_bh: Benjamini–Hochberg FDR control
    - holm: Holm–Bonferroni FWER control

    NaNs are preserved.
    """

    pvals = np.asarray(pvals, dtype=float)
    out = np.full(pvals.shape, np.nan, dtype=float)

    mask = ~np.isnan(pvals)
    pv = pvals[mask]
    m = int(pv.size)
    if m == 0:
        return out

    if method not in {"fdr_bh", "holm"}:
        raise ValueError(f"Unsupported p-adjust method: {method}")

    order = np.argsort(pv)
    ranked = pv[order]

    if method == "fdr_bh":
        denom = np.arange(1, m + 1, dtype=float)
        q = ranked * (m / denom)
        q = np.minimum.accumulate(q[::-1])[::-1]
        adj_ranked = np.clip(q, 0.0, 1.0)
    else:  # holm
        mult = (m - np.arange(0, m, dtype=float))
        adj = ranked * mult
        adj = np.maximum.accumulate(adj)
        adj_ranked = np.clip(adj, 0.0, 1.0)

    adj = np.empty_like(adj_ranked)
    adj[order] = adj_ranked
    out[mask] = adj
    return out


def _format_mean_std(mean: float, std: float) -> str:
    if math.isnan(mean) or math.isnan(std):
        return ""
    return f"{mean:.4g}±{std:.4g}"


def _save_plot(out_path: Path, dataset: str, metric: str, seeds: np.ndarray, b: np.ndarray, o: np.ndarray) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=150)

    means = [float(np.mean(b)), float(np.mean(o))]
    stds = [
        float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        float(np.std(o, ddof=1)) if len(o) > 1 else 0.0,
    ]

    x = np.array([0, 1], dtype=float)
    ax.bar(x, means, yerr=stds, capsize=4)

    rng = np.random.RandomState(0)
    jitter = (rng.rand(len(seeds)) - 0.5) * 0.12
    ax.scatter(np.zeros_like(b) + x[0] + jitter, b, s=18, label="baseline (seeds)")
    ax.scatter(np.zeros_like(o) + x[1] + jitter, o, s=18, label="ours (seeds)")

    ax.set_xticks(x)
    ax.set_xticklabels(["baseline", "ours"])
    ax.set_ylabel(metric)
    ax.set_title(f"{dataset}: {metric}")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _to_markdown_table(df: pd.DataFrame) -> str:
    cols = df.columns.tolist()
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"

    def fmt(x) -> str:
        if pd.isna(x):
            return ""
        return str(x)

    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *rows])


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-dataset paired tests + plots")
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Dataset mapping like NAME=path/to/logs_dir. Can be repeated.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="tools/cross_dataset_reports",
        help="Output directory for stats tables and plots",
    )
    parser.add_argument(
        "--p-adjust",
        type=str,
        default="fdr_bh",
        choices=["none", "fdr_bh", "holm"],
        help="Multiple-comparison correction method for p-values (default: fdr_bh)",
    )
    parser.add_argument(
        "--adjust-on",
        type=str,
        default="p_wilcoxon",
        choices=["p_wilcoxon", "p_ttest"],
        help="Which p-value column to adjust (default: p_wilcoxon)",
    )
    args = parser.parse_args()

    if args.dataset:
        dataset_map: Dict[str, Path] = {}
        for item in args.dataset:
            if "=" not in item:
                raise ValueError(f"Invalid --dataset '{item}', expected NAME=DIR")
            name, d = item.split("=", 1)
            dataset_map[name.strip().upper()] = Path(d)
    else:
        dataset_map = {
            "BUAA": Path("runs/exp/_logs/buaa_multiseed5_v3"),
            "COHFACE": Path("runs/exp/_logs/cohface_multiseed5_v5"),
            "TOKYOTECH": Path("runs/exp/_logs/multiseed5"),
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"

    rows: List[Dict[str, object]] = []
    picked: Dict[str, str] = {}

    for dataset, logs_dir in dataset_map.items():
        if not logs_dir.exists():
            raise FileNotFoundError(f"Logs dir not found for {dataset}: {logs_dir}")

        per_run_csv = _pick_latest_per_run_csv(logs_dir)
        picked[dataset] = per_run_csv.as_posix()

        for spec in METRICS:
            seeds, b, o = _load_and_align(per_run_csv, spec.name)
            st = _paired_stats(b, o, higher_is_better=spec.higher_is_better)

            row: Dict[str, object] = {
                "dataset": dataset,
                "metric": spec.name,
                "n": int(st["n"]),
                "baseline_mean±std": _format_mean_std(st["baseline_mean"], st["baseline_std"]),
                "ours_mean±std": _format_mean_std(st["ours_mean"], st["ours_std"]),
                "delta_mean": st["delta_mean"],
                "delta_median": st["delta_median"],
                "improved_count": int(st["improved_count"]),
                "p_ttest": st["p_ttest"],
                "p_wilcoxon": st["p_wilcoxon"],
                "cohens_d_paired": st["cohens_d_paired"],
                "per_run_csv": per_run_csv.name,
            }
            rows.append(row)

            plot_path = plots_dir / f"{dataset}_{spec.name}.png"
            _save_plot(plot_path, dataset, spec.name, seeds, b, o)

    stats_df = pd.DataFrame(rows)

    # Multiple-comparison correction across ALL rows
    if args.p_adjust != "none":
        stats_df["p_raw"] = pd.to_numeric(stats_df[args.adjust_on], errors="coerce")
        stats_df["p_adj"] = _adjust_pvalues(stats_df["p_raw"].to_numpy(dtype=float), args.p_adjust)
        stats_df["p_adjust_method"] = args.p_adjust
        stats_df["p_adjust_on"] = args.adjust_on

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = out_dir / f"paired_stats_{ts}.csv"
    out_md = out_dir / f"paired_stats_{ts}.md"

    stats_df.to_csv(out_csv, index=False)

    md_lines = [
        "# Cross-dataset paired stats (baseline vs ours)",
        "",
        "Inputs (latest per dataset):",
        *[f"- {k}: {v}" for k, v in picked.items()],
        "",
        f"p-adjust: {args.p_adjust} on {args.adjust_on} (global across all rows)" if args.p_adjust != "none" else "p-adjust: none",
        "",
        _to_markdown_table(stats_df),
        "",
    ]
    if stats is None:
        md_lines.extend(
            [
                "NOTE: scipy import failed; p-values are NaN.",
                f"Error: {repr(_SCIPY_IMPORT_ERROR)}",
                "",
            ]
        )

    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_md}")
    print(f"Plots: {plots_dir.as_posix()}")


if __name__ == "__main__":
    main()
