#!/usr/bin/env python
"""Multi-seed finetune runner + summarizer for rPPG-Toolbox.

Features
- Run multiple finetune configs across multiple seeds.
- Override `--model_file_name` to avoid overwriting previous runs.
- Set `--seed` (requires main.py to support it; we added this).
- Parse best_epoch/min_val_loss and FFT metrics from logs.
- Write per-run CSV, aggregated CSV, Markdown summary.
- If both `baseline` and `ours` are present, compute Δ(ours-baseline) per-seed and aggregated.

Notes
- `conda run` output may be buffered. This script captures stdout/stderr and writes to log *after* each run.
- Use `--reuse-logs` to skip training when corresponding log files already exist.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


RE_BEST = re.compile(r"best trained epoch:\s*(\d+)\s*,\s*min_val_loss:\s*([0-9eE+\-\.]+)")
RE_METRIC = {
    "MAE": re.compile(r"FFT MAE \(FFT Label\):\s*([0-9eE+\-\.]+)\s*\+/-\s*([0-9eE+\-\.]+)"),
    "RMSE": re.compile(r"FFT RMSE \(FFT Label\):\s*([0-9eE+\-\.]+)\s*\+/-\s*([0-9eE+\-\.]+)"),
    "MAPE": re.compile(r"FFT MAPE \(FFT Label\):\s*([0-9eE+\-\.]+)\s*\+/-\s*([0-9eE+\-\.]+)"),
    "Pearson": re.compile(r"FFT Pearson \(FFT Label\):\s*([0-9eE+\-\.]+)\s*\+/-\s*([0-9eE+\-\.]+)"),
    "SNR": re.compile(r"FFT SNR \(FFT Label\):\s*([0-9eE+\-\.]+)\s*\+/-\s*([0-9eE+\-\.]+)"),
}


def _write_temp_config_with_model_name(*, src_config_path: Path, dst_config_path: Path, model_file_name: str) -> None:
    # Write a temp YAML config overriding TRAIN.MODEL_FILE_NAME.
    # Some toolbox versions accept `--model_file_name` but do not propagate it into
    # `config.TRAIN.MODEL_FILE_NAME`. To avoid multi-seed runs overwriting each
    # other's checkpoints, patch the YAML directly per run.

    src_text = src_config_path.read_text(encoding='utf-8')
    lines = src_text.splitlines()

    in_train = False
    replaced = False

    import re

    top_level_key = re.compile(r'^[A-Z_]+\s*:\s*$')
    train_key = re.compile(r'^TRAIN\s*:\s*$')
    model_key = re.compile(r'^(\s*)MODEL_FILE_NAME\s*:\s*(.*)$')

    for i, line in enumerate(lines):
        if train_key.match(line):
            in_train = True
            continue

        if in_train and top_level_key.match(line) and not line.startswith(' '):
            in_train = False

        if in_train:
            m = model_key.match(line)
            if m:
                indent = m.group(1)
                lines[i] = f"{indent}MODEL_FILE_NAME: {model_file_name}"
                replaced = True
                break

    if not replaced:
        raise ValueError(
            f'Failed to override TRAIN.MODEL_FILE_NAME in {src_config_path}. '
            'Expected a TRAIN block containing MODEL_FILE_NAME.'
        )

    dst_config_path.parent.mkdir(parents=True, exist_ok=True)
    dst_config_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')



@dataclass(frozen=True)
class RunResult:
    method: str
    seed: int
    config_file: str
    model_file_name: str
    log_file: str
    best_epoch: int | None
    min_val_loss: float | None
    mae: float | None
    rmse: float | None
    mape: float | None
    pearson: float | None
    snr: float | None


def _infer_method(config_path: Path) -> str:
    name = config_path.name.lower()
    if "baseline" in name:
        return "baseline"
    if "ours" in name:
        return "ours"
    return config_path.stem


def _parse_seeds(values: list[str]) -> list[int]:
    if not values:
        return [0, 1, 2, 3, 4]

    seeds: list[int] = []
    for v in values:
        parts = re.split(r"[\s,]+", v.strip())
        for p in parts:
            if not p:
                continue
            seeds.append(int(p))

    out: list[int] = []
    seen: set[int] = set()
    for s in seeds:
        if s not in seen:
            out.append(s)
            seen.add(s)
    return out


def _extract_model_file_name(yaml_path: Path) -> str:
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("MODEL_FILE_NAME:"):
            return line.split(":", 1)[1].strip().strip("\"'")
    raise ValueError(f"MODEL_FILE_NAME not found in {yaml_path}")


def _run_training(
    repo_root: Path,
    conda_env: str,
    config_path: Path,
    model_file_name: str,
    seed: int,
    log_path: Path,
    extra_env: dict[str, str],
) -> None:
    tmp_config_path = log_path.parent / f"__tmp_{config_path.stem}_seed{seed}.yaml"
    _write_temp_config_with_model_name(
        src_config_path=config_path,
        dst_config_path=tmp_config_path,
        model_file_name=model_file_name,
    )

    cmd = [
        'conda',
        'run',
        '-n',
        conda_env,
        'python',
        'main.py',
        '--config_file',
        str(tmp_config_path),
        '--seed',
        str(seed),
    ]

    env = os.environ.copy()
    env.update(extra_env)

    log_path.parent.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=env,
        text=True,
        capture_output=True,
    )

    log_text = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
    log_path.write_text(log_text, encoding="utf-8")

    if proc.returncode != 0:
        raise RuntimeError(f"Training failed (exit={proc.returncode}). See log: {log_path}")


def _parse_log(log_path: Path) -> tuple[int | None, float | None, dict[str, float | None]]:
    text = log_path.read_text(encoding="utf-8", errors="replace")

    best_epoch: int | None = None
    min_val_loss: float | None = None
    m = RE_BEST.search(text)
    if m:
        best_epoch = int(m.group(1))
        min_val_loss = float(m.group(2))

    metrics: dict[str, float | None] = {k: None for k in RE_METRIC}
    for key, rex in RE_METRIC.items():
        mm = rex.search(text)
        if mm:
            metrics[key] = float(mm.group(1))

    return best_epoch, min_val_loss, metrics


def _mean_std(values: Iterable[float | None]) -> tuple[float | None, float | None]:
    xs = [v for v in values if v is not None]
    if not xs:
        return None, None
    if len(xs) == 1:
        return xs[0], None
    return statistics.mean(xs), statistics.stdev(xs)


def _fmt(mu: float | None, sd: float | None) -> str:
    if mu is None:
        return "NA"
    if sd is None:
        return f"{mu:.6g}"
    return f"{mu:.6g} ± {sd:.3g}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-seed finetune + summary")
    parser.add_argument(
        "--finetune-config",
        nargs="+",
        required=True,
        help="One or more finetune YAML config files (e.g., baseline + ours).",
    )
    parser.add_argument(
        "--seeds",
        nargs="*",
        default=[],
        help="Seeds list, e.g. --seeds 0 1 2 or --seeds 0,1,2 (default: 0,1,2,3,4).",
    )
    parser.add_argument(
        "--conda-env",
        default="rppg-torch",
        help="Conda env name used for running training (default: rppg-torch).",
    )
    parser.add_argument(
        "--logs-dir",
        default="runs/exp/_logs/multiseed",
        help="Directory to write logs (default: runs/exp/_logs/multiseed).",
    )
    parser.add_argument(
        "--out-dir",
        default="runs/exp/_logs/multiseed",
        help="Directory to write summary files (default: same as logs-dir).",
    )
    parser.add_argument(
        "--name-suffix",
        default="",
        help="Extra suffix appended to MODEL_FILE_NAME before _seed{seed} (default: empty).",
    )
    parser.add_argument(
        "--reuse-logs",
        action="store_true",
        help="If the expected seed log already exists and is non-empty, skip training and just parse it.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining runs even if one run fails.",
    )

    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    config_paths = [Path(p) for p in args.finetune_config]
    seeds = _parse_seeds(args.seeds)

    # Avoid numpy/scipy hang in metrics; safe for training too
    thread_env = {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1") or "1",
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "1") or "1",
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1") or "1",
        "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS", "1") or "1",
    }
    for k, v in list(thread_env.items()):
        if not str(v).isdigit() or int(v) < 1:
            thread_env[k] = "1"

    logs_dir = (repo_root / args.logs_dir).resolve()
    out_dir = (repo_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    results: list[RunResult] = []

    for config_path in config_paths:
        if not config_path.exists():
            raise FileNotFoundError(str(config_path))

        base_name = _extract_model_file_name(config_path)
        method = _infer_method(config_path)

        for seed in seeds:
            model_name = f"{base_name}{args.name_suffix}_seed{seed}"
            log_path = logs_dir / f"{method}_seed{seed}.log"

            try:
                if args.reuse_logs and log_path.exists() and log_path.stat().st_size > 0:
                    pass
                else:
                    _run_training(
                        repo_root=repo_root,
                        conda_env=args.conda_env,
                        config_path=config_path,
                        model_file_name=model_name,
                        seed=seed,
                        log_path=log_path,
                        extra_env=thread_env,
                    )

                best_epoch, min_val_loss, metrics = _parse_log(log_path)
                results.append(
                    RunResult(
                        method=method,
                        seed=seed,
                        config_file=str(config_path),
                        model_file_name=model_name,
                        log_file=str(log_path),
                        best_epoch=best_epoch,
                        min_val_loss=min_val_loss,
                        mae=metrics["MAE"],
                        rmse=metrics["RMSE"],
                        mape=metrics["MAPE"],
                        pearson=metrics["Pearson"],
                        snr=metrics["SNR"],
                    )
                )
                print(f"[OK] {method} seed={seed} -> {log_path}")
            except Exception as e:
                print(f"[FAIL] {method} seed={seed}: {e}")
                if not args.continue_on_error:
                    raise

    # per-run CSV
    per_run_csv = out_dir / f"multiseed_summary_per_run_{timestamp}.csv"
    with per_run_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "seed",
                "best_epoch",
                "min_val_loss",
                "MAE",
                "RMSE",
                "MAPE",
                "Pearson",
                "SNR",
                "model_file_name",
                "config_file",
                "log_file",
            ]
        )
        for r in sorted(results, key=lambda x: (x.method, x.seed)):
            w.writerow(
                [
                    r.method,
                    r.seed,
                    r.best_epoch,
                    r.min_val_loss,
                    r.mae,
                    r.rmse,
                    r.mape,
                    r.pearson,
                    r.snr,
                    r.model_file_name,
                    r.config_file,
                    r.log_file,
                ]
            )

    # aggregate by method
    methods = sorted({r.method for r in results})
    agg_rows = []
    for m in methods:
        rs = [r for r in results if r.method == m]
        n = len(rs)
        loss_mu, loss_sd = _mean_std(r.min_val_loss for r in rs)
        mae_mu, mae_sd = _mean_std(r.mae for r in rs)
        rmse_mu, rmse_sd = _mean_std(r.rmse for r in rs)
        mape_mu, mape_sd = _mean_std(r.mape for r in rs)
        pear_mu, pear_sd = _mean_std(r.pearson for r in rs)
        snr_mu, snr_sd = _mean_std(r.snr for r in rs)
        agg_rows.append((m, n, loss_mu, loss_sd, mae_mu, mae_sd, rmse_mu, rmse_sd, mape_mu, mape_sd, pear_mu, pear_sd, snr_mu, snr_sd))

    agg_csv = out_dir / f"multiseed_summary_agg_{timestamp}.csv"
    with agg_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "n",
                "min_val_loss_mean",
                "min_val_loss_std",
                "MAE_mean",
                "MAE_std",
                "RMSE_mean",
                "RMSE_std",
                "MAPE_mean",
                "MAPE_std",
                "Pearson_mean",
                "Pearson_std",
                "SNR_mean",
                "SNR_std",
            ]
        )
        for row in agg_rows:
            w.writerow(row)

    # delta (ours - baseline)
    delta_rows: list[RunResult] = []
    if "baseline" in methods and "ours" in methods:
        idx = {(r.method, r.seed): r for r in results}
        common_seeds = sorted({r.seed for r in results if r.method == "baseline"} & {r.seed for r in results if r.method == "ours"})
        for seed in common_seeds:
            b = idx.get(("baseline", seed))
            o = idx.get(("ours", seed))
            if not b or not o:
                continue
            delta_rows.append(
                RunResult(
                    method="delta_ours_minus_baseline",
                    seed=seed,
                    config_file="",
                    model_file_name="",
                    log_file="",
                    best_epoch=None,
                    min_val_loss=(o.min_val_loss - b.min_val_loss) if (o.min_val_loss is not None and b.min_val_loss is not None) else None,
                    mae=(o.mae - b.mae) if (o.mae is not None and b.mae is not None) else None,
                    rmse=(o.rmse - b.rmse) if (o.rmse is not None and b.rmse is not None) else None,
                    mape=(o.mape - b.mape) if (o.mape is not None and b.mape is not None) else None,
                    pearson=(o.pearson - b.pearson) if (o.pearson is not None and b.pearson is not None) else None,
                    snr=(o.snr - b.snr) if (o.snr is not None and b.snr is not None) else None,
                )
            )

    delta_csv = None
    delta_agg_csv = None
    if delta_rows:
        delta_csv = out_dir / f"multiseed_summary_delta_ours_minus_baseline_{timestamp}.csv"
        with delta_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["seed", "d_min_val_loss", "d_MAE", "d_RMSE", "d_MAPE", "d_Pearson", "d_SNR"])
            for r in sorted(delta_rows, key=lambda x: x.seed):
                w.writerow([r.seed, r.min_val_loss, r.mae, r.rmse, r.mape, r.pearson, r.snr])

        d_loss_mu, d_loss_sd = _mean_std(r.min_val_loss for r in delta_rows)
        d_mae_mu, d_mae_sd = _mean_std(r.mae for r in delta_rows)
        d_rmse_mu, d_rmse_sd = _mean_std(r.rmse for r in delta_rows)
        d_mape_mu, d_mape_sd = _mean_std(r.mape for r in delta_rows)
        d_pear_mu, d_pear_sd = _mean_std(r.pearson for r in delta_rows)
        d_snr_mu, d_snr_sd = _mean_std(r.snr for r in delta_rows)

        delta_agg_csv = out_dir / f"multiseed_summary_delta_agg_ours_minus_baseline_{timestamp}.csv"
        with delta_agg_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["n", "d_min_val_loss_mean", "d_min_val_loss_std", "d_MAE_mean", "d_MAE_std", "d_RMSE_mean", "d_RMSE_std", "d_MAPE_mean", "d_MAPE_std", "d_Pearson_mean", "d_Pearson_std", "d_SNR_mean", "d_SNR_std"])
            w.writerow([
                len(delta_rows),
                d_loss_mu, d_loss_sd,
                d_mae_mu, d_mae_sd,
                d_rmse_mu, d_rmse_sd,
                d_mape_mu, d_mape_sd,
                d_pear_mu, d_pear_sd,
                d_snr_mu, d_snr_sd,
            ])

    # Markdown
    md = out_dir / f"multiseed_summary_{timestamp}.md"
    with md.open("w", encoding="utf-8") as f:
        f.write(f"# Multi-seed summary ({timestamp})\n\n")
        f.write(f"Seeds: {seeds}\n\n")

        f.write("## Per-run\n\n")
        f.write("| method | seed | best_epoch | min_val_loss | MAE | RMSE | MAPE | Pearson | SNR |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in sorted(results, key=lambda x: (x.method, x.seed)):
            f.write(
                "| {method} | {seed} | {best_epoch} | {min_val_loss} | {mae} | {rmse} | {mape} | {pearson} | {snr} |\n".format(
                    method=r.method,
                    seed=r.seed,
                    best_epoch=r.best_epoch,
                    min_val_loss=r.min_val_loss,
                    mae=r.mae,
                    rmse=r.rmse,
                    mape=r.mape,
                    pearson=r.pearson,
                    snr=r.snr,
                )
            )

        f.write("\n## Aggregated (mean ± std)\n\n")
        f.write("| method | n | min_val_loss | MAE | RMSE | MAPE | Pearson | SNR |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for m, n, loss_mu, loss_sd, mae_mu, mae_sd, rmse_mu, rmse_sd, mape_mu, mape_sd, pear_mu, pear_sd, snr_mu, snr_sd in agg_rows:
            f.write(
                "| {m} | {n} | {loss} | {mae} | {rmse} | {mape} | {pearson} | {snr} |\n".format(
                    m=m,
                    n=n,
                    loss=_fmt(loss_mu, loss_sd),
                    mae=_fmt(mae_mu, mae_sd),
                    rmse=_fmt(rmse_mu, rmse_sd),
                    mape=_fmt(mape_mu, mape_sd),
                    pearson=_fmt(pear_mu, pear_sd),
                    snr=_fmt(snr_mu, snr_sd),
                )
            )

        if delta_rows:
            d_loss_mu, d_loss_sd = _mean_std(r.min_val_loss for r in delta_rows)
            d_mae_mu, d_mae_sd = _mean_std(r.mae for r in delta_rows)
            d_rmse_mu, d_rmse_sd = _mean_std(r.rmse for r in delta_rows)
            d_mape_mu, d_mape_sd = _mean_std(r.mape for r in delta_rows)
            d_pear_mu, d_pear_sd = _mean_std(r.pearson for r in delta_rows)
            d_snr_mu, d_snr_sd = _mean_std(r.snr for r in delta_rows)

            f.write("\n## Delta (ours - baseline) (mean ± std)\n\n")
            f.write("| n | Δmin_val_loss | ΔMAE | ΔRMSE | ΔMAPE | ΔPearson | ΔSNR |\n")
            f.write("|---:|---:|---:|---:|---:|---:|---:|\n")
            f.write(
                "| {n} | {d_loss} | {d_mae} | {d_rmse} | {d_mape} | {d_pear} | {d_snr} |\n".format(
                    n=len(delta_rows),
                    d_loss=_fmt(d_loss_mu, d_loss_sd),
                    d_mae=_fmt(d_mae_mu, d_mae_sd),
                    d_rmse=_fmt(d_rmse_mu, d_rmse_sd),
                    d_mape=_fmt(d_mape_mu, d_mape_sd),
                    d_pear=_fmt(d_pear_mu, d_pear_sd),
                    d_snr=_fmt(d_snr_mu, d_snr_sd),
                )
            )

        f.write("\n")
        f.write(f"Per-run CSV: {per_run_csv}\n")
        f.write(f"Agg CSV: {agg_csv}\n")
        if delta_csv:
            f.write(f"Delta CSV: {delta_csv}\n")
        if delta_agg_csv:
            f.write(f"Delta agg CSV: {delta_agg_csv}\n")

    print(f"\nWrote:\n- {per_run_csv}\n- {agg_csv}")
    if delta_csv:
        print(f"- {delta_csv}")
    if delta_agg_csv:
        print(f"- {delta_agg_csv}")
    print(f"- {md}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
