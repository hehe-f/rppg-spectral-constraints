#!/usr/bin/env python3
"""Subject-aware statistics and paper figures for the frozen strict results."""

from __future__ import annotations

import csv
import itertools
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
for value in (ROOT, TOOLS):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from summarize_tokyotech_physformer_cv_multiseed import metrics_from_pickle


VARIANTS = ("BASE", "FREQ", "FREQ_STYLE")
BOOTSTRAPS = 10000


@dataclass(frozen=True)
class OutputSpec:
    pipeline: str
    dataset: str
    model: str
    variant: str
    seed: int
    fold: int
    path: Path


PIPELINE_INFO = {
    "BUAA_PhysFormer": ("BUAA", "PhysFormer", 100),
    "BUAA_TSCAN": ("BUAA", "TSCAN", 100),
    "TokyoTech_PhysFormer": ("TokyoTech", "PhysFormer", 10000),
    "COHFACE_PhysFormer": ("COHFACE", "PhysFormer", 100),
}


EXPECTED_MEANS = {
    ("BUAA_PhysFormer", "BASE"): (13.6962890625, 16.752137810561926),
    ("BUAA_PhysFormer", "FREQ"): (10.80322265625, 13.192400127462763),
    ("BUAA_PhysFormer", "FREQ_STYLE"): (9.47265625, 12.601636150924891),
    ("BUAA_TSCAN", "BASE"): (18.0419921875, 21.490145250216145),
    ("BUAA_TSCAN", "FREQ"): (29.74853515625, 31.675403936531563),
    ("BUAA_TSCAN", "FREQ_STYLE"): (26.08642578125, 28.267854176038835),
    ("TokyoTech_PhysFormer", "BASE"): (2.0688657407407405, 6.63585521266273),
    ("TokyoTech_PhysFormer", "FREQ"): (2.4594907407407405, 7.182287550461666),
    ("TokyoTech_PhysFormer", "FREQ_STYLE"): (2.314814814814815, 6.544326647722319),
    ("COHFACE_PhysFormer", "BASE"): (1.1540110518292683, 3.897695711616232),
    ("COHFACE_PhysFormer", "FREQ"): (1.2719131097560976, 3.957657631890299),
    ("COHFACE_PhysFormer", "FREQ_STYLE"): (1.454125381097561, 4.631564727482695),
}


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def find_one(root: Path, output_name: str) -> Path:
    matches = list(root.glob(f"**/{output_name}"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {output_name} under {root}, found {len(matches)}")
    return matches[0]


def collect_specs() -> list[OutputSpec]:
    specs = []
    buaa_maps = {
        "BASE": "base",
        "FREQ": "freq",
        "FREQ_STYLE": "freq_style",
    }
    for pipeline, run_root in (
        ("BUAA_PhysFormer", ROOT / "runs/buaa_physllm_aligned_final/BUAA_PHYSFORMER_DN160_128/saved_test_outputs"),
        ("BUAA_TSCAN", ROOT / "runs/buaa_physllm_aligned_tscan_final/BUAA_TSCAN_DNSTD180/saved_test_outputs"),
    ):
        dataset, model, _ = PIPELINE_INFO[pipeline]
        model_tag = "physformer" if model == "PhysFormer" else "tscan"
        for variant, tag in buaa_maps.items():
            for seed in range(3):
                path = run_root / f"buaa_align_{model_tag}_{tag}_final_seed{seed}_outputs.pickle"
                if not path.is_file():
                    raise FileNotFoundError(path)
                specs.append(OutputSpec(pipeline, dataset, model, variant, seed, 0, path))

    for seed in range(3):
        if seed == 0:
            manifest = read_manifest(ROOT / "results/final_cv_checkpoint_manifest_seed0.csv")
            rows = [
                row for row in manifest
                if row["dataset"] == "TokyoTech" and row["model"] == "PhysFormer"
            ]
            output_root = ROOT / "runs/final_subjectwise_cv_test"
        else:
            rows = read_manifest(ROOT / f"results/tokyotech_physformer_cv_checkpoint_manifest_seed{seed}.csv")
            output_root = ROOT / "runs/tokyotech_physformer_cv_multiseed_test"
        if len(rows) != 9:
            raise RuntimeError(f"TokyoTech seed{seed} manifest coverage is {len(rows)}, expected 9")
        for row in rows:
            stem = Path(row["checkpoint"]).stem
            path = find_one(output_root, f"saved_test_outputs/{stem}_TokyoTech_outputs.pickle")
            specs.append(
                OutputSpec(
                    "TokyoTech_PhysFormer", "TokyoTech", "PhysFormer",
                    row["variant"], seed, int(row["fold"]), path,
                )
            )

    cohface = read_manifest(ROOT / "results/cohface_physformer_cv_checkpoint_manifest_seed0.csv")
    if len(cohface) != 15:
        raise RuntimeError(f"COHFACE manifest coverage is {len(cohface)}, expected 15")
    for row in cohface:
        stem = Path(row["checkpoint"]).stem
        path = find_one(
            ROOT / "runs/cohface_physformer_cv_test",
            f"saved_test_outputs/{stem}_COHFACE_outputs.pickle",
        )
        specs.append(
            OutputSpec(
                "COHFACE_PhysFormer", "COHFACE", "PhysFormer",
                row["variant"], 0, int(row["fold"]), path,
            )
        )
    return specs


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract_record_rows(specs: list[OutputSpec]) -> list[dict]:
    rows = []
    gt_reference = {}
    max_workers = min(8, max(1, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for spec in specs:
            arrays, record_ids = metrics_from_pickle(spec.path, executor)
            divisor = PIPELINE_INFO[spec.pipeline][2]
            for index, record_id in enumerate(record_ids):
                subject = int(record_id) // divisor
                gt = float(arrays["gt"][index])
                pred = float(arrays["pred"][index])
                snr = float(arrays["snr_values"][index])
                ref_key = (spec.pipeline, record_id)
                if ref_key in gt_reference and not math.isclose(
                    gt_reference[ref_key], gt, rel_tol=0.0, abs_tol=1e-12
                ):
                    raise RuntimeError(f"Ground-truth changed for {ref_key}")
                gt_reference[ref_key] = gt
                rows.append(
                    {
                        "pipeline": spec.pipeline,
                        "dataset": spec.dataset,
                        "model": spec.model,
                        "variant": spec.variant,
                        "seed": spec.seed,
                        "fold": spec.fold,
                        "subject_id": subject,
                        "record_id": record_id,
                        "gt_hr": gt,
                        "pred_hr": pred,
                        "abs_error": abs(pred - gt),
                        "squared_error": (pred - gt) ** 2,
                        "snr": snr,
                        "output_pickle": spec.path.relative_to(ROOT).as_posix(),
                    }
                )
    rows.sort(
        key=lambda row: (
            row["pipeline"], VARIANTS.index(row["variant"]), int(row["seed"]),
            int(row["fold"]), int(row["subject_id"]), str(row["record_id"]),
        )
    )
    return rows


def nested_arrays(rows: list[dict], pipeline: str):
    selected = [row for row in rows if row["pipeline"] == pipeline]
    result = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in selected:
        result[row["variant"]][int(row["seed"])][int(row["subject_id"])].append(row)
    return result


def metrics_for_selection(data, variant: str, seeds: list[int], subjects: list[int]) -> dict[str, float]:
    per_seed = defaultdict(list)
    for seed in seeds:
        records = []
        for subject in subjects:
            records.extend(data[variant][seed][subject])
        gt = np.asarray([float(row["gt_hr"]) for row in records])
        pred = np.asarray([float(row["pred_hr"]) for row in records])
        snr = np.asarray([float(row["snr"]) for row in records])
        corr = float(np.corrcoef(pred, gt)[0, 1]) if np.std(pred) > 0 and np.std(gt) > 0 else float("nan")
        per_seed["mae"].append(float(np.mean(np.abs(pred - gt))))
        per_seed["rmse"].append(float(np.sqrt(np.mean(np.square(pred - gt)))))
        per_seed["pearson"].append(corr)
        per_seed["snr"].append(float(np.mean(snr)))
    output = {}
    for metric, values in per_seed.items():
        finite = [value for value in values if math.isfinite(value)]
        output[metric] = float(np.mean(finite)) if finite else float("nan")
    return output


def exact_or_mc_signflip(delta: np.ndarray, rng: np.random.Generator) -> float:
    delta = np.asarray(delta, dtype=np.float64)
    delta = delta[np.abs(delta) > 1e-12]
    n = len(delta)
    if n == 0:
        return 1.0
    observed = abs(float(np.mean(delta)))
    if n <= 20:
        values = []
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            values.append(abs(float(np.mean(delta * np.asarray(signs)))))
        return float(np.mean(np.asarray(values) >= observed - 1e-15))
    exceed = 0
    total = 200000
    chunk = 5000
    for start in range(0, total, chunk):
        size = min(chunk, total - start)
        signs = rng.choice((-1.0, 1.0), size=(size, n))
        sampled = np.abs(np.mean(signs * delta[None, :], axis=1))
        exceed += int(np.sum(sampled >= observed - 1e-15))
    return float((exceed + 1) / (total + 1))


def holm_adjust(values: list[float]) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array)
    adjusted_sorted = np.maximum.accumulate(array[order] * (len(array) - np.arange(len(array))))
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def analyze(rows: list[dict]) -> list[dict]:
    output = []
    for pipeline_index, pipeline in enumerate(PIPELINE_INFO):
        data = nested_arrays(rows, pipeline)
        seeds = sorted(data["BASE"])
        subjects = sorted(data["BASE"][seeds[0]])
        base_full = metrics_for_selection(data, "BASE", seeds, subjects)
        for variant_index, variant in enumerate(("FREQ", "FREQ_STYLE")):
            method_full = metrics_for_selection(data, variant, seeds, subjects)
            expected_mae, expected_rmse = EXPECTED_MEANS[(pipeline, variant)]
            base_expected_mae, base_expected_rmse = EXPECTED_MEANS[(pipeline, "BASE")]
            for observed, expected, label in (
                (base_full["mae"], base_expected_mae, "Base MAE"),
                (base_full["rmse"], base_expected_rmse, "Base RMSE"),
                (method_full["mae"], expected_mae, "method MAE"),
                (method_full["rmse"], expected_rmse, "method RMSE"),
            ):
                if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=3e-9):
                    raise RuntimeError(f"{pipeline}/{variant} {label} mismatch: {observed} vs {expected}")

            subject_delta = []
            for subject in subjects:
                seed_deltas = []
                for seed in seeds:
                    base_errors = [float(row["abs_error"]) for row in data["BASE"][seed][subject]]
                    method_errors = [float(row["abs_error"]) for row in data[variant][seed][subject]]
                    seed_deltas.append(float(np.mean(method_errors) - np.mean(base_errors)))
                subject_delta.append(float(np.mean(seed_deltas)))
            subject_delta_array = np.asarray(subject_delta)
            rng = np.random.default_rng(20260719 + pipeline_index * 10 + variant_index)
            sign_p = exact_or_mc_signflip(subject_delta_array, rng)
            try:
                wilcoxon_p = float(stats.wilcoxon(subject_delta_array, zero_method="wilcox").pvalue)
            except Exception:
                wilcoxon_p = float("nan")

            bootstrap = defaultdict(list)
            for _ in range(BOOTSTRAPS):
                sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True).tolist()
                sampled_subjects = rng.choice(subjects, size=len(subjects), replace=True).tolist()
                base_sample = metrics_for_selection(data, "BASE", sampled_seeds, sampled_subjects)
                method_sample = metrics_for_selection(data, variant, sampled_seeds, sampled_subjects)
                for metric in ("mae", "rmse", "pearson", "snr"):
                    delta = method_sample[metric] - base_sample[metric]
                    if math.isfinite(delta):
                        bootstrap[metric].append(delta)

            seed_wins = 0
            for seed in seeds:
                b = metrics_for_selection(data, "BASE", [seed], subjects)["mae"]
                m = metrics_for_selection(data, variant, [seed], subjects)["mae"]
                seed_wins += m < b
            dataset, model, _ = PIPELINE_INFO[pipeline]
            result = {
                "pipeline": pipeline,
                "dataset": dataset,
                "model": model,
                "variant": variant,
                "reference": "BASE",
                "n_seeds": len(seeds),
                "n_subjects": len(subjects),
                "n_recordings_per_seed": sum(len(data["BASE"][seeds[0]][s]) for s in subjects),
                "base_mae": base_full["mae"],
                "method_mae": method_full["mae"],
                "delta_mae": method_full["mae"] - base_full["mae"],
                "delta_mae_ci_low": float(np.percentile(bootstrap["mae"], 2.5)),
                "delta_mae_ci_high": float(np.percentile(bootstrap["mae"], 97.5)),
                "base_rmse": base_full["rmse"],
                "method_rmse": method_full["rmse"],
                "delta_rmse": method_full["rmse"] - base_full["rmse"],
                "delta_rmse_ci_low": float(np.percentile(bootstrap["rmse"], 2.5)),
                "delta_rmse_ci_high": float(np.percentile(bootstrap["rmse"], 97.5)),
                "base_pearson": base_full["pearson"],
                "method_pearson": method_full["pearson"],
                "delta_pearson": method_full["pearson"] - base_full["pearson"],
                "delta_pearson_ci_low": float(np.percentile(bootstrap["pearson"], 2.5)),
                "delta_pearson_ci_high": float(np.percentile(bootstrap["pearson"], 97.5)),
                "base_snr": base_full["snr"],
                "method_snr": method_full["snr"],
                "delta_snr": method_full["snr"] - base_full["snr"],
                "delta_snr_ci_low": float(np.percentile(bootstrap["snr"], 2.5)),
                "delta_snr_ci_high": float(np.percentile(bootstrap["snr"], 97.5)),
                "subject_mae_win_count": int(np.sum(subject_delta_array < 0)),
                "seed_mae_win_count": seed_wins,
                "subject_signflip_p_mae": sign_p,
                "subject_wilcoxon_p_mae": wilcoxon_p,
                "bootstrap_replicates": BOOTSTRAPS,
            }
            output.append(result)

    adjusted = holm_adjust([float(row["subject_signflip_p_mae"]) for row in output])
    for row, value in zip(output, adjusted):
        row["holm_p_mae_across_8_comparisons"] = value
    return output


def format_ci(row: dict, metric: str) -> str:
    return (
        f"{float(row[f'delta_{metric}']):+.3f} "
        f"[{float(row[f'delta_{metric}_ci_low']):+.3f}, "
        f"{float(row[f'delta_{metric}_ci_high']):+.3f}]"
    )


def write_report(stats_rows: list[dict], path: Path) -> None:
    primary = [row for row in stats_rows if row["variant"] == "FREQ_STYLE"]
    lines = [
        "# 最终严格协议统计分析",
        "",
        "## 1. 统计方法",
        "",
        "为避免把同一受试者的多条视频或多个随机种子误当作独立样本，本分析以受试者为聚类单位。BUAA 与 TokyoTech 同时对受试者和随机种子进行配对层级 bootstrap；COHFACE 当前仅有 seed0，因此只对受试者重采样。每次重采样均在完全相同的记录、seed 和划分上比较方法与 Base，报告10,000次重采样的双侧95%百分位置信区间。",
        "",
        "MAE 的假设检验基于受试者级平均配对差：受试者数不超过20时枚举全部符号翻转，COHFACE 使用200,000次固定随机种子的 Monte Carlo符号翻转；同时提供 Wilcoxon signed-rank作为敏感性分析。符号翻转 p 值在8个“管线×方法”比较上采用 Holm 校正。由于 BUAA 最终 Test 只有4名受试者，最小可达双侧精确 p 值较粗，统计功效有限，不能仅凭三个 seed 全胜宣称显著性。",
        "",
        "## 2. 完整方法相对 Base",
        "",
        "负的 ΔMAE/ΔRMSE 表示误差降低；区间跨0表示当前受试者规模下不确定性仍然覆盖无差异情形。",
        "",
        "| 数据集/Backbone | Seeds | Subjects | ΔMAE [95% CI] | ΔRMSE [95% CI] | ΔR [95% CI] | 受试者MAE胜出 | 符号翻转p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "BUAA_PhysFormer": "BUAA / PhysFormer",
        "BUAA_TSCAN": "BUAA / TSCAN",
        "TokyoTech_PhysFormer": "TokyoTech / PhysFormer",
        "COHFACE_PhysFormer": "COHFACE / PhysFormer",
    }
    for row in primary:
        lines.append(
            f"| {labels[row['pipeline']]} | {row['n_seeds']} | {row['n_subjects']} | "
            f"{format_ci(row, 'mae')} | {format_ci(row, 'rmse')} | "
            f"{format_ci(row, 'pearson')} | {row['subject_mae_win_count']}/{row['n_subjects']} | "
            f"{float(row['subject_signflip_p_mae']):.4f} | "
            f"{float(row['holm_p_mae_across_8_comparisons']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 3. 结论边界",
            "",
        ]
    )
    by_pipeline = {row["pipeline"]: row for row in primary}
    buaa = by_pipeline["BUAA_PhysFormer"]
    lines.append(
        f"- BUAA PhysFormer 的完整方法平均 MAE 下降 {abs(float(buaa['delta_mae'])):.3f} bpm，三个 seed 均胜出；但95%层级bootstrap区间为 [{float(buaa['delta_mae_ci_low']):.3f}, {float(buaa['delta_mae_ci_high']):.3f}]，且仅4名 Test受试者使精确检验功效很低。论文可称为“跨seed一致的误差改善”，不应称为“统计显著地普遍提升”。"
    )
    lines.extend(
        [
            "- BUAA TSCAN 的误差方向明显为负面，且存在恒定心率预测塌缩；它构成跨backbone失败证据。",
            "- TokyoTech PhysFormer 的 MAE 方向不利，RMSE/R只有轻微平均改善，置信区间覆盖0；应称为混合结果。",
            "- COHFACE PhysFormer seed0 的 MAE、RMSE和R均不及Base；其受试者级分析用于确认当前seed的负向边界，不代表多seed结论。",
            "- 所有检验均为对冻结Test输出的事后统计总结，不能据此继续调整方法或超参数。",
            "",
            "## 4. 输出",
            "",
            "- 记录级心率与误差：`results/final_strict_record_metrics.csv`",
            "- 完整配对统计：`results/final_strict_paired_statistics.csv`",
            "- ΔMAE图：`assets/final_strict_delta_mae.svg` 与 `assets/final_strict_delta_mae.png`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_delta(stats_rows: list[dict]) -> None:
    panels = (
        ("(a) BUAA", ("BUAA_PhysFormer", "BUAA_TSCAN"), ("PhysFormer", "TSCAN")),
        ("(b) Cross-dataset PhysFormer", ("TokyoTech_PhysFormer", "COHFACE_PhysFormer"), ("TokyoTech", "COHFACE")),
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.25), dpi=180)
    colors = {"FREQ": "#4C78A8", "FREQ_STYLE": "#E45756"}
    names = {"FREQ": "Base + Freq", "FREQ_STYLE": "Full method"}
    selected_all = {
        (row["pipeline"], row["variant"]): row for row in stats_rows
    }
    for ax, (title, pipelines, labels) in zip(axes, panels):
        y = np.arange(len(pipelines), dtype=float)
        for offset, marker, variant in ((-0.10, "o", "FREQ"), (0.10, "s", "FREQ_STYLE")):
            selected = [selected_all[(pipeline, variant)] for pipeline in pipelines]
            values = np.asarray([float(row["delta_mae"]) for row in selected])
            low = np.asarray([float(row["delta_mae_ci_low"]) for row in selected])
            high = np.asarray([float(row["delta_mae_ci_high"]) for row in selected])
            errors = np.vstack((values - low, high - values))
            ax.errorbar(
                values, y + offset, xerr=errors, fmt=marker, markersize=5,
                capsize=3, linewidth=1.4, color=colors[variant],
                label=names[variant], zorder=3,
            )
        ax.axvline(0.0, color="#333333", linewidth=1.0, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel(r"$\Delta$MAE vs. Base (bpm)")
        ax.grid(axis="x", alpha=0.25)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, legend_labels, frameon=False, ncol=2,
        loc="lower center", bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle("Frozen subject-wise evaluation: 95% hierarchical bootstrap CI", y=1.01)
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 1.0))
    assets = ROOT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets / "final_strict_delta_mae.svg", bbox_inches="tight")
    fig.savefig(assets / "final_strict_delta_mae.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    specs = collect_specs()
    if len(specs) != 60:
        raise RuntimeError(f"Expected 60 frozen output pickles, found {len(specs)}")
    record_rows = extract_record_rows(specs)
    record_csv = ROOT / "results/final_strict_record_metrics.csv"
    write_csv(record_csv, record_rows)
    stats_rows = analyze(record_rows)
    stats_csv = ROOT / "results/final_strict_paired_statistics.csv"
    write_csv(stats_csv, stats_rows)
    report = ROOT / "docs/final_statistical_analysis.md"
    write_report(stats_rows, report)
    plot_delta(stats_rows)
    print(f"Frozen output pickles: {len(specs)}")
    print(f"Record metric rows: {len(record_rows)} -> {record_csv.relative_to(ROOT)}")
    print(f"Paired comparisons: {len(stats_rows)} -> {stats_csv.relative_to(ROOT)}")
    print(f"Report: {report.relative_to(ROOT)}")
    print("Figures: assets/final_strict_delta_mae.svg, assets/final_strict_delta_mae.png")


if __name__ == "__main__":
    main()
