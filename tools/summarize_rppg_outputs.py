#!/usr/bin/env python3
"""Summarize saved rPPG outputs at recording level for diagnostics."""

import argparse
import csv
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.post_process import calculate_metric_per_video
from neural_methods.loss.FrequencyPriorLoss import (
    band_outside_energy_ratio,
    normalized_band_psd_loss,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("outputs", nargs="+")
    return parser.parse_args()


def reform(chunks):
    ordered = [value for _, value in sorted(chunks.items(), key=lambda item: item[0])]
    return torch.cat(ordered, dim=0).detach().cpu().reshape(-1).float()


def main():
    args = parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow([
        "output",
        "recordings",
        "mae",
        "median_abs_error",
        "p90_abs_error",
        "pred_hr_mean",
        "pred_hr_std",
        "pred_hr_min",
        "pred_hr_max",
        "pred_hr_unique",
        "pred_hr_mode_share",
        "gt_hr_mean",
        "gt_hr_std",
        "outside_ratio_0p7_3p0",
        "outside_ratio_0p75_2p5",
        "normalized_psd_mse_0p7_3p0",
    ])

    for output_path in args.outputs:
        with open(output_path, "rb") as handle:
            saved = pickle.load(handle)

        fs = float(saved["fs"])
        diff_flag = saved["label_type"] == "DiffNormalized"
        gt_hrs = []
        pred_hrs = []
        outside_wide = []
        outside_eval = []
        psd_mse = []

        for record_id in saved["predictions"]:
            prediction = reform(saved["predictions"][record_id])
            label = reform(saved["labels"][record_id])
            gt_hr, pred_hr, _, _ = calculate_metric_per_video(
                prediction.numpy(),
                label.numpy(),
                fs=fs,
                diff_flag=diff_flag,
                hr_method="FFT",
            )
            gt_hrs.append(float(gt_hr))
            pred_hrs.append(float(pred_hr))
            outside_wide.append(float(band_outside_energy_ratio(prediction, fs, 0.7, 3.0)))
            outside_eval.append(float(band_outside_energy_ratio(prediction, fs, 0.75, 2.5)))
            psd_mse.append(float(normalized_band_psd_loss(prediction, label, fs, 0.7, 3.0, "mse")))

        gt_hrs = np.asarray(gt_hrs, dtype=np.float64)
        pred_hrs = np.asarray(pred_hrs, dtype=np.float64)
        abs_errors = np.abs(pred_hrs - gt_hrs)
        rounded = np.round(pred_hrs, decimals=6)
        mode_count = Counter(rounded.tolist()).most_common(1)[0][1]

        writer.writerow([
            os.path.basename(output_path),
            len(pred_hrs),
            f"{np.mean(abs_errors):.9f}",
            f"{np.median(abs_errors):.9f}",
            f"{np.percentile(abs_errors, 90):.9f}",
            f"{np.mean(pred_hrs):.9f}",
            f"{np.std(pred_hrs):.9f}",
            f"{np.min(pred_hrs):.9f}",
            f"{np.max(pred_hrs):.9f}",
            len(np.unique(rounded)),
            f"{mode_count / len(pred_hrs):.9f}",
            f"{np.mean(gt_hrs):.9f}",
            f"{np.std(gt_hrs):.9f}",
            f"{np.mean(outside_wide):.9f}",
            f"{np.mean(outside_eval):.9f}",
            f"{np.mean(psd_mse):.9f}",
        ])


if __name__ == "__main__":
    main()
