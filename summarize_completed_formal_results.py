#!/usr/bin/env python3
"""Aggregate completed Visual LuSeeL test summaries into Markdown.

Only explicitly registered, paper-relevant runs are included. A run is
included only when its summary contains the full expected test sample count.
Per-seed standard deviations in aggregate rows use sample std (ddof=1).
"""

from __future__ import annotations

import json
import math
import statistics
import csv
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPECTED_TEST_SAMPLES = 5000


@dataclass(frozen=True)
class Run:
    dataset: str
    experiment: str
    seed: int
    relative_summary: str


def core_runs(dataset: str) -> list[Run]:
    prefix = dataset
    seed42_core = f"{dataset}_scratch_120_seed42"
    seed42_self = f"{dataset}_selfverify_120_seed42"
    rows: list[Run] = []
    core_experiments = {
        "Extraction-only": "metrics_extraction_only",
        "Joint no-feedback": "metrics_joint_no_feedback",
        "Uniform Adapter": "metrics_adapter_uniform",
        "Predicted Adapter": "metrics_adapter_predicted",
        "GT Adapter (oracle inference)": "metrics_adapter_gt",
        "Wrong Adapter (control inference)": "metrics_adapter_wrong",
    }
    for name, metric_dir in core_experiments.items():
        rows.append(Run(dataset, name, 42, f"{seed42_core}/{metric_dir}/summary.json"))
    for name, metric_dir in {
        "Self-verification / Predicted": "metrics_predicted",
        "Self-verification / GT": "metrics_gt",
        "Self-verification / Wrong": "metrics_wrong",
    }.items():
        rows.append(Run(dataset, name, 42, f"{seed42_self}/{metric_dir}/summary.json"))

    rows.extend([
        Run(dataset, "Localization-only F+GCC", 42,
            f"{dataset}_localization_only_120_seed42/metrics_best_doa_loss/summary.json"),
        Run(dataset, "Localization-only GCC-only", 42,
            f"{dataset}_localization_gcc_only_120_seed42/metrics_best_doa_loss/summary.json"),
    ])

    for seed in (43, 44):
        base = f"{dataset}_3seed/seed{seed}"
        metric_dirs = {
            "Extraction-only": "metrics_extraction_only",
            "Joint no-feedback": "metrics_joint_no_feedback",
            "Uniform Adapter": "metrics_adapter_uniform",
            "Predicted Adapter": "metrics_adapter_predicted",
            "GT Adapter (oracle inference)": "metrics_adapter_gt",
            "Wrong Adapter (control inference)": "metrics_adapter_wrong",
            "Self-verification / Predicted": "metrics_selfverify_predicted",
            "Self-verification / GT": "metrics_selfverify_gt",
            "Self-verification / Wrong": "metrics_selfverify_wrong",
            "Localization-only F+GCC": "metrics_localization_f_gcc",
            "Localization-only GCC-only": "metrics_localization_gcc_only",
        }
        for name, metric_dir in metric_dirs.items():
            rows.append(Run(dataset, name, seed, f"{base}/{metric_dir}/summary.json"))
    return rows


RUNS: list[Run] = []

# Final v2 120-epoch joint runs. Other v2 one-seed runs are reported separately.
for seed in (42, 43, 44):
    RUNS.append(Run(
        "v2", "Joint (120 epoch)", seed,
        f"v2_large_50k_120ep_resume/joint_seed{seed}/metrics_best_total_model/summary.json",
    ))
RUNS.append(Run(
    "v2", "Extraction-only (120 epoch)", 42,
    "v2_large_50k_120ep_resume/extraction_only_seed42/metrics_best_separation_model/summary.json",
))

RUNS.extend(core_runs("hard2"))
RUNS.extend(core_runs("hard3"))

# Target-conditioning ablations on hard2.
for seed in (42, 43, 44):
    RUNS.append(Run(
        "hard2 visual ablation", "Lip-only", seed,
        f"baseline_luseel_lip_only/hard2_seed{seed}/metrics_best_separation/summary.json",
    ))
for seed in (42, 43, 44):
    RUNS.append(Run(
        "hard2 visual ablation", "Face-only", seed,
        f"baseline_luseel_face_only/hard2_seed{seed}/metrics_best_separation/summary.json",
    ))

# Lightweight localization baselines.
for seed in (42, 43, 44):
    for experiment, subdir in (
        ("Visual-only MLP", "visual_only"),
        ("GCC-only MLP", "gcc_only"),
        ("Visual-GCC MLP", "visual_gcc"),
    ):
        RUNS.append(Run(
            "hard2 localization MLP", experiment, seed,
            f"baseline_visual_gcc_mlp/hard2_seed{seed}/{subdir}/metrics_best_doa_loss_model/summary.json",
        ))

# External extraction baselines. Incomplete seeds are naturally excluded.
for seed in (42, 43, 44):
    RUNS.append(Run(
        "hard2 external baseline", "SEANet", seed,
        f"baseline_seanet/hard2_seed{seed}/metrics_best_val_model/summary.json",
    ))
RUNS.extend([
    Run(
        "hard2 external baseline", "AV-SepFormer", 42,
        # This directory was named "partial" when launched, but the log
        # reaches 2500/2500 batches and summary.json records all 5000 tests.
        "baseline_avsepformer/hard2_seed42_lr1p5e4_fp32/metrics_best_val_model_partial/summary.json",
    ),
    Run(
        "hard2 external baseline", "AV-SepFormer", 43,
        "baseline_avsepformer/hard2_seed43_lr1p5e4_fp32_bs2/metrics_best_val_model/summary.json",
    ),
    Run(
        "hard2 external baseline", "AV-SepFormer", 44,
        "baseline_avsepformer/hard2_seed44_lr1p5e4_fp32_bs2/metrics_best_val_model/summary.json",
    ),
])


def nested(data: dict, *keys: str):
    value = data
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


METRICS = [
    ("SI-SNR", ("si_snr_db", "mean")),
    ("SI-SNR med", ("si_snr_db", "median")),
    ("SI-SNR trim", ("si_snr_db", "trimmed_mean")),
    ("SI-SNRi", ("si_snri_db", "mean")),
    ("SI-SNRi med", ("si_snri_db", "median")),
    ("SI-SNRi trim", ("si_snri_db", "trimmed_mean")),
    ("Acc@5 (%)", ("doa_accuracy_5deg",)),
    ("MAE (deg)", ("mean_doa_error_deg",)),
    ("Median err", ("median_doa_error_deg",)),
    ("Trimmed MAE", ("trimmed_mean_doa_error_deg",)),
]


def load_run(run: Run):
    path = ROOT / run.relative_summary
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if data.get("num_samples") != EXPECTED_TEST_SAMPLES:
        return None
    values = {}
    for label, keys in METRICS:
        value = nested(data, *keys)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            value = float(value)
            if label == "Acc@5 (%)":
                value *= 100.0
            values[label] = value
    return {"run": run, "path": path, "data": data, "values": values}


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def aggregate(records: list[dict], metric: str):
    values = [r["values"][metric] for r in records if metric in r["values"]]
    if not values:
        return None
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else None
    return mean, std, len(values)


def display_aggregate(records: list[dict], metric: str):
    result = aggregate(records, metric)
    if result is None:
        return "—"
    mean, std, count = result
    if std is None:
        return f"{mean:.3f} (n={count})"
    return f"{mean:.3f} ± {std:.3f} (n={count})"


def section_table(dataset: str, grouped: dict):
    lines = [
        f"## {dataset}",
        "",
        "| Experiment | Seed | SI-SNR | SI-SNR med | SI-SNR trim | SI-SNRi | SI-SNRi med | SI-SNRi trim | Acc@5 (%) | MAE (deg) | Median err | Trimmed MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    experiments = sorted(grouped[dataset])
    for experiment in experiments:
        records = sorted(grouped[dataset][experiment], key=lambda r: r["run"].seed)
        for record in records:
            v = record["values"]
            lines.append(
                "| " + " | ".join([
                    experiment,
                    str(record["run"].seed),
                    *[fmt(v.get(label)) for label, _ in METRICS],
                ]) + " |"
            )
        lines.append(
            "| " + " | ".join([
                f"**{experiment} mean ± std**",
                f"**n={len(records)}**",
                *[f"**{display_aggregate(records, label)}**" for label, _ in METRICS],
            ]) + " |"
        )
    lines.append("")
    return lines


def emit_csv(loaded: list[dict]):
    columns = [
        "dataset", "experiment", "seed", "num_samples", "checkpoint",
        *[label for label, _ in METRICS], "summary_file",
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=columns)
    writer.writeheader()
    grouped: dict[tuple[str, str], list[dict]] = {}
    for record in loaded:
        run = record["run"]
        grouped.setdefault((run.dataset, run.experiment), []).append(record)
    for (dataset, experiment), records in sorted(grouped.items()):
        records = sorted(records, key=lambda r: r["run"].seed)
        for record in records:
            run = record["run"]
            row = {
                "dataset": run.dataset,
                "experiment": run.experiment,
                "seed": run.seed,
                "num_samples": record["data"].get("num_samples"),
                "checkpoint": record["data"].get("checkpoint"),
                "summary_file": run.relative_summary,
            }
            row.update(record["values"])
            writer.writerow(row)
        mean_row = {
            "dataset": dataset,
            "experiment": experiment,
            "seed": f"mean(n={len(records)})",
            "num_samples": EXPECTED_TEST_SAMPLES,
        }
        std_row = {
            "dataset": dataset,
            "experiment": experiment,
            "seed": f"std(n={len(records)})",
            "num_samples": EXPECTED_TEST_SAMPLES,
        }
        for label, _ in METRICS:
            result = aggregate(records, label)
            if result is not None:
                mean_row[label] = result[0]
                if result[1] is not None:
                    std_row[label] = result[1]
        writer.writerow(mean_row)
        writer.writerow(std_row)


def main():
    loaded = [item for run in RUNS if (item := load_run(run)) is not None]
    if "--csv" in sys.argv:
        emit_csv(loaded)
        return
    grouped: dict[str, dict[str, list[dict]]] = {}
    for record in loaded:
        run = record["run"]
        grouped.setdefault(run.dataset, {}).setdefault(run.experiment, []).append(record)

    lines = [
        "# Visual LuSeeL 已完成正式实验结果总账",
        "",
        "- 生成依据：磁盘中的完整 5,000 条测试集 `summary.json`。",
        "- 每个 seed 单独展示；加粗行是跨现有 seed 的均值 ± 样本标准差。",
        "- `n=1/2` 表示尚未凑齐三个种子，不能作为正式 3-seed 结论。",
        "- `trim` 为去除两端各 5% 极端样本后的截尾均值。",
        "- GT/Wrong 仅改变同一模型推理时使用的方向条件，不应当被描述为独立训练模型。",
        "",
    ]
    order = [
        "v2", "hard2", "hard3", "hard2 visual ablation",
        "hard2 localization MLP", "hard2 external baseline",
    ]
    for dataset in order:
        if dataset in grouped:
            lines.extend(section_table(dataset, grouped))

    lines.extend([
        "## Summary provenance",
        "",
        "| Dataset | Experiment | Seed | Summary file |",
        "|---|---|---:|---|",
    ])
    for record in sorted(loaded, key=lambda r: (r["run"].dataset, r["run"].experiment, r["run"].seed)):
        run = record["run"]
        lines.append(f"| {run.dataset} | {run.experiment} | {run.seed} | `{run.relative_summary}` |")
    lines.append("")

    registered = {(r.dataset, r.experiment, r.seed) for r in RUNS}
    completed = {(r["run"].dataset, r["run"].experiment, r["run"].seed) for r in loaded}
    missing = sorted(registered - completed)
    lines.extend([
        "## Registered but not yet complete",
        "",
        "| Dataset | Experiment | Seed |",
        "|---|---|---:|",
    ])
    for dataset, experiment, seed in missing:
        lines.append(f"| {dataset} | {experiment} | {seed} |")
    lines.append("")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
