#!/usr/bin/env python3
"""Compare chunk HR-MAE and full-record FFT model selection on BUAA dev folds."""

from __future__ import annotations

import csv
import math
import os
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.signal
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_config
from dataset import data_loader
from evaluation.post_process import _calculate_fft_hr, _detrend
from neural_methods import trainer


AUDIT_SEED = int(os.environ.get("AUDIT_SEED", "0"))
AUDIT_VARIANT = os.environ.get("AUDIT_VARIANT", "FREQ010").strip().upper()
if AUDIT_VARIANT not in {"FREQ010", "FREQ005_STYLE010"}:
    raise ValueError(f"Unsupported AUDIT_VARIANT: {AUDIT_VARIANT}")
VARIANT_SLUG = AUDIT_VARIANT.lower()
CONFIGS = {
    fold: ROOT / f"configs/train_configs/buaa_improve_dev_v1/F{fold:02d}_{AUDIT_VARIANT}.yaml"
    for fold in range(1, 4)
}
LOGS = {
    fold: ROOT / f"logs/buaa_improve_dev_v1/F{fold:02d}_{AUDIT_VARIANT}_seed{AUDIT_SEED}.log"
    for fold in range(1, 4)
}
if AUDIT_VARIANT == "FREQ010":
    DETAIL_OUT = ROOT / f"results/buaa_epoch_selection_audit_seed{AUDIT_SEED}.csv"
    SUMMARY_OUT = ROOT / f"results/buaa_epoch_selection_summary_seed{AUDIT_SEED}.csv"
    REPORT_OUT = ROOT / (
        "docs/buaa_epoch_selection_audit.md"
        if AUDIT_SEED == 0
        else f"docs/buaa_epoch_selection_audit_seed{AUDIT_SEED}.md"
    )
else:
    DETAIL_OUT = ROOT / f"results/buaa_{VARIANT_SLUG}_epoch_selection_audit_seed{AUDIT_SEED}.csv"
    SUMMARY_OUT = ROOT / f"results/buaa_{VARIANT_SLUG}_epoch_selection_summary_seed{AUDIT_SEED}.csv"
    REPORT_OUT = ROOT / f"docs/buaa_{VARIANT_SLUG}_epoch_selection_audit_seed{AUDIT_SEED}.md"
EPOCH_RE = re.compile(r"====Training Epoch:\s*(\d+)====")
VALID_RE = re.compile(r"validation HR MAE:\s*([-+0-9.eE]+)")


def parse_chunk_valid_mae(path: Path) -> dict[int, float]:
    current_epoch: int | None = None
    values: dict[int, float] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        epoch_match = EPOCH_RE.search(line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
        valid_match = VALID_RE.search(line)
        if valid_match and current_epoch is not None:
            values[current_epoch] = float(valid_match.group(1))
    if set(values) != set(range(10)):
        raise ValueError(f"Expected epochs 0--9 in {path}, found {sorted(values)}")
    return values


def reform(data: dict[str, dict[int, torch.Tensor]]) -> dict[str, np.ndarray]:
    output: dict[str, np.ndarray] = {}
    for record_id, chunks in data.items():
        ordered = [value for _, value in sorted(chunks.items(), key=lambda item: item[0])]
        output[record_id] = torch.cat(ordered, dim=0).detach().cpu().numpy().reshape(-1)
    return output


def full_record_hr(signal: np.ndarray) -> float:
    value = _detrend(np.cumsum(np.asarray(signal, dtype=np.float64).reshape(-1)), 100)
    b, a = scipy.signal.butter(1, [0.75 / 30.0 * 2, 2.5 / 30.0 * 2], btype="bandpass")
    value = scipy.signal.filtfilt(b, a, value)
    return float(_calculate_fft_hr(value, fs=30.0, low_pass=0.75, high_pass=2.5))


def hr_map(signals: dict[str, np.ndarray], workers: int = 8) -> dict[str, float]:
    ids = sorted(signals)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        values = list(executor.map(full_record_hr, (signals[item] for item in ids)))
    return dict(zip(ids, values))


def summarize(gt: np.ndarray, pred: np.ndarray) -> dict[str, float | int]:
    n = len(pred)
    return {
        "n_recordings": n,
        "mae": float(np.mean(np.abs(pred - gt))),
        "rmse": float(np.sqrt(np.mean(np.square(pred - gt)))),
        "pearson": float(np.corrcoef(pred, gt)[0, 1]) if n > 1 else float("nan"),
    }


def run_fold(fold: int) -> tuple[list[dict[str, object]], dict[int, tuple[np.ndarray, np.ndarray]]]:
    os.environ["RPPG_SEED"] = str(AUDIT_SEED)
    cfg = get_config(SimpleNamespace(config_file=str(CONFIGS[fold])))
    valid_dataset = data_loader.BUAALoader.BUAALoader(
        name="valid",
        data_path=cfg.VALID.DATA.DATA_PATH,
        config_data=cfg.VALID.DATA,
    )
    valid_loader = DataLoader(
        valid_dataset,
        num_workers=4,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        shuffle=False,
        persistent_workers=True,
    )
    loaders = {"train": [None], "valid": valid_loader, "test": None}
    model_trainer = trainer.PhysFormerTrainer.PhysFormerTrainer(cfg, loaders)
    model = model_trainer.model
    model.eval()

    chunk_values = parse_chunk_valid_mae(LOGS[fold])
    pattern = f"buaa_improve_f{fold:02d}_{VARIANT_SLUG}_seed{AUDIT_SEED}_Epoch*.pth"
    checkpoints = sorted(
        Path(model_trainer.model_dir).glob(pattern),
        key=lambda path: int(re.search(r"_Epoch(\d+)\.pth$", path.name).group(1)),
    )
    if len(checkpoints) != 10:
        raise ValueError(f"Expected 10 checkpoints for fold {fold}, found {len(checkpoints)}")

    label_hr: dict[str, float] | None = None
    rows: list[dict[str, object]] = []
    arrays_by_epoch: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for checkpoint in checkpoints:
        epoch = int(re.search(r"_Epoch(\d+)\.pth$", checkpoint.name).group(1))
        state = torch.load(checkpoint, map_location=model_trainer.device, weights_only=False)
        model.load_state_dict(state)
        model.eval()
        predictions: dict[str, dict[int, torch.Tensor]] = {}
        labels: dict[str, dict[int, torch.Tensor]] = {}
        with torch.inference_mode():
            for batch in tqdm(valid_loader, desc=f"fold{fold} epoch{epoch}", ncols=80):
                data = batch[0].float().to(model_trainer.device)
                batch_labels = batch[1].float()
                pred, _, _, _ = model(data, 2.0)
                pred = pred.detach().cpu()
                for idx in range(pred.shape[0]):
                    record_id = str(batch[2][idx])
                    chunk_id = int(batch[3][idx])
                    predictions.setdefault(record_id, {})[chunk_id] = pred[idx]
                    labels.setdefault(record_id, {})[chunk_id] = batch_labels[idx]
        pred_hr_map = hr_map(reform(predictions))
        current_label_hr = hr_map(reform(labels))
        if label_hr is None:
            label_hr = current_label_hr
        elif current_label_hr != label_hr:
            raise ValueError(f"Validation labels changed across epochs in fold {fold}")
        ids = sorted(label_hr)
        gt = np.asarray([label_hr[item] for item in ids], dtype=np.float64)
        pred_values = np.asarray([pred_hr_map[item] for item in ids], dtype=np.float64)
        metrics = summarize(gt, pred_values)
        arrays_by_epoch[epoch] = (gt, pred_values)
        rows.append(
            {
                "protocol": "buaa_improve_dev_v1",
                "variant": AUDIT_VARIANT,
                "seed": AUDIT_SEED,
                "fold": fold,
                "epoch": epoch,
                "chunk_hr_mae_30_180": chunk_values[epoch],
                **metrics,
                "checkpoint": (
                    checkpoint.relative_to(ROOT).as_posix()
                    if checkpoint.is_absolute()
                    else checkpoint.as_posix()
                ),
            }
        )
    return rows, arrays_by_epoch


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    detail_rows: list[dict[str, object]] = []
    arrays: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for fold in range(1, 4):
        rows, arrays_by_epoch = run_fold(fold)
        detail_rows.extend(rows)
        arrays[fold] = arrays_by_epoch
    write_csv(DETAIL_OUT, detail_rows)

    summary_rows: list[dict[str, object]] = []
    chunk_selected: dict[int, int] = {}
    record_selected: dict[int, int] = {}
    for fold in range(1, 4):
        rows = [row for row in detail_rows if int(row["fold"]) == fold]
        chunk_best = min(rows, key=lambda row: (float(row["chunk_hr_mae_30_180"]), int(row["epoch"])))
        record_best = min(rows, key=lambda row: (float(row["mae"]), int(row["epoch"])))
        chunk_selected[fold] = int(chunk_best["epoch"])
        record_selected[fold] = int(record_best["epoch"])
        summary_rows.append(
            {
                "fold": fold,
                "chunk_selected_epoch": chunk_best["epoch"],
                "chunk_selection_value": chunk_best["chunk_hr_mae_30_180"],
                "chunk_selected_full_mae": chunk_best["mae"],
                "chunk_selected_full_rmse": chunk_best["rmse"],
                "chunk_selected_full_pearson": chunk_best["pearson"],
                "record_selected_epoch": record_best["epoch"],
                "record_selection_mae": record_best["mae"],
                "record_selected_rmse": record_best["rmse"],
                "record_selected_pearson": record_best["pearson"],
                "epoch_changed": int(chunk_best["epoch"]) != int(record_best["epoch"]),
            }
        )

    def pooled(selected: dict[int, int]) -> dict[str, float | int]:
        gt_parts: list[np.ndarray] = []
        pred_parts: list[np.ndarray] = []
        for fold, epoch in selected.items():
            gt, pred = arrays[fold][epoch]
            gt_parts.append(gt)
            pred_parts.append(pred)
        return summarize(np.concatenate(gt_parts), np.concatenate(pred_parts))

    chunk_pooled = pooled(chunk_selected)
    record_pooled = pooled(record_selected)
    write_csv(SUMMARY_OUT, summary_rows)

    lines = [
        "# BUAA checkpoint 模型选择一致性审计",
        "",
        "## 1. 对比目标",
        "",
        f"当前 `hr_mae` 在每个 160 帧片段上使用 30--180 bpm 搜索范围；最终论文指标在完整记录上使用 45--150 bpm。本文对 {AUDIT_VARIANT} seed{AUDIT_SEED} 的三个开发折、全部 10 个 epoch 重新执行完整记录评价。受试者 10--13 未参与。",
        "",
        "## 2. 每折选择结果",
        "",
        "| Fold | 分块HR-MAE所选epoch | 该epoch完整MAE | 完整记录MAE所选epoch | 最佳完整MAE | epoch改变 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['fold']} | {row['chunk_selected_epoch']} | "
            f"{float(row['chunk_selected_full_mae']):.3f} | {row['record_selected_epoch']} | "
            f"{float(row['record_selection_mae']):.3f} | {'是' if row['epoch_changed'] else '否'} |"
        )
    lines.extend(
        [
            "",
            "## 3. 三折合并",
            "",
            "| 选择规则 | MAE | RMSE | Pearson R |",
            "|---|---:|---:|---:|",
            f"| 当前分块 HR-MAE | {float(chunk_pooled['mae']):.3f} | {float(chunk_pooled['rmse']):.3f} | {float(chunk_pooled['pearson']):.3f} |",
            f"| 完整记录 MAE | {float(record_pooled['mae']):.3f} | {float(record_pooled['rmse']):.3f} | {float(record_pooled['pearson']):.3f} |",
            "",
            "## 4. 结论",
            "",
            f"三个 fold 中有 {sum(bool(row['epoch_changed']) for row in summary_rows)}/3 个会因模型选择目标改为完整记录 MAE而改变 epoch。完整记录选择使开发集 MAE 变化 {float(record_pooled['mae']) - float(chunk_pooled['mae']):+.3f} bpm、RMSE 变化 {float(record_pooled['rmse']) - float(chunk_pooled['rmse']):+.3f} bpm、Pearson R 变化 {float(record_pooled['pearson']) - float(chunk_pooled['pearson']):+.3f}。",
            "",
            "若完整记录选择明显更好，应在训练器中新增与最终 FFT 协议一致的 `record_hr_mae`，并将训练频带同步改为 0.75--2.5 Hz；不能继续把当前分块 `hr_mae` 描述成与最终指标完全一致。",
            "",
            f"逐 epoch 明细：`{DETAIL_OUT.relative_to(ROOT)}`。",
            f"每折摘要：`{SUMMARY_OUT.relative_to(ROOT)}`。",
        ]
    )
    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"detail_rows={len(detail_rows)}")
    print(f"seed={AUDIT_SEED}")
    print(f"variant={AUDIT_VARIANT}")
    print(f"changed_folds={sum(bool(row['epoch_changed']) for row in summary_rows)}/3")
    print(
        f"chunk_selection mae={float(chunk_pooled['mae']):.3f} "
        f"rmse={float(chunk_pooled['rmse']):.3f} r={float(chunk_pooled['pearson']):.3f}"
    )
    print(
        f"record_selection mae={float(record_pooled['mae']):.3f} "
        f"rmse={float(record_pooled['rmse']):.3f} r={float(record_pooled['pearson']):.3f}"
    )
    print(f"report={REPORT_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
