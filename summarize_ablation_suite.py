"""Aggregate 3-seed metrics and paired-bootstrap experiment differences."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


EXPERIMENTS = (
    "joint",
    "extraction_only",
    "localization_only",
    "joint_f_only",
    "joint_gcc_only",
    "joint_stopgrad",
)
COMPARISONS = (
    ("joint_f_only", "joint_gcc_only"),
    ("joint", "joint_stopgrad"),
    ("joint", "localization_only"),
    ("joint", "extraction_only"),
)
SUMMARY_METRICS = {
    "si_snr_mean_db": ("si_snr_db", "mean"),
    "si_snri_mean_db": ("si_snri_db", "mean"),
    "si_snri_median_db": ("si_snri_db", "median"),
    "si_snri_trimmed_mean_db": ("si_snri_db", "trimmed_mean"),
    "doa_accuracy_5deg": ("doa_accuracy_5deg",),
    "mean_doa_error_deg": ("mean_doa_error_deg",),
    "median_doa_error_deg": ("median_doa_error_deg",),
    "trimmed_mean_doa_error_deg": ("trimmed_mean_doa_error_deg",),
}


def parse_seeds(value):
    return [int(item) for item in value.split(",") if item.strip()]


def nested_get(data, path):
    current = data
    for key in path:
        if key not in current:
            return None
        current = current[key]
    return float(current)


def read_records(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result = {"sample_index": np.asarray([int(row["sample_index"]) for row in rows])}
    for key in ("si_snri_db", "doa_error_deg"):
        if key in rows[0] and rows[0][key] != "":
            result[key] = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    if "doa_within_5deg" in rows[0]:
        result["doa_within_5deg"] = np.asarray(
            [row["doa_within_5deg"].lower() == "true" for row in rows],
            dtype=np.float64,
        )
    return result


def bootstrap_difference(a_runs, b_runs, key, statistic, repetitions, rng):
    n = len(a_runs[0][key])
    observed_by_seed = []
    boot = np.empty(repetitions, dtype=np.float64)
    for a, b in zip(a_runs, b_runs):
        if statistic == "mean":
            observed_by_seed.append(a[key].mean() - b[key].mean())
        else:
            observed_by_seed.append(np.median(a[key]) - np.median(b[key]))
    for iteration in range(repetitions):
        indices = rng.integers(0, n, size=n)
        differences = []
        for a, b in zip(a_runs, b_runs):
            if statistic == "mean":
                differences.append(a[key][indices].mean() - b[key][indices].mean())
            else:
                differences.append(
                    np.median(a[key][indices]) - np.median(b[key][indices])
                )
        boot[iteration] = np.mean(differences)
    return {
        "estimate": float(np.mean(observed_by_seed)),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--seeds", type=parse_seeds, default=[42, 43, 44])
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260703)
    args = parser.parse_args()
    root = Path(args.root).resolve()

    summaries = {}
    records = {}
    reference_indices = None
    for experiment in EXPERIMENTS:
        summaries[experiment] = []
        records[experiment] = []
        for seed in args.seeds:
            run = root / experiment / f"seed_{seed}" / "metrics"
            summaries[experiment].append(
                json.loads((run / "summary.json").read_text(encoding="utf-8"))
            )
            current = read_records(run / "results.csv")
            if len(current["sample_index"]) != 1000:
                raise ValueError(f"Expected 1000 samples in {run}")
            if reference_indices is None:
                reference_indices = current["sample_index"]
            if not np.array_equal(reference_indices, current["sample_index"]):
                raise ValueError(f"Unpaired sample order in {run}")
            records[experiment].append(current)

    aggregate = {}
    for experiment, runs in summaries.items():
        aggregate[experiment] = {}
        for metric, path in SUMMARY_METRICS.items():
            if experiment == "localization_only" and metric.startswith("si_"):
                continue
            values = [nested_get(run, path) for run in runs]
            values = [value for value in values if value is not None]
            if values:
                aggregate[experiment][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "values": values,
                }

    rng = np.random.default_rng(args.bootstrap_seed)
    bootstrap = {}
    bootstrap_metrics = (
        ("doa_accuracy_5deg", "doa_within_5deg", "mean"),
        ("mean_doa_error_deg", "doa_error_deg", "mean"),
        ("median_doa_error_deg", "doa_error_deg", "median"),
        ("si_snri_mean_db", "si_snri_db", "mean"),
        ("si_snri_median_db", "si_snri_db", "median"),
    )
    for a_name, b_name in COMPARISONS:
        comparison = f"{a_name}_minus_{b_name}"
        bootstrap[comparison] = {}
        for label, key, statistic in bootstrap_metrics:
            if key == "si_snri_db" and "localization_only" in {a_name, b_name}:
                continue
            if key not in records[a_name][0] or key not in records[b_name][0]:
                continue
            bootstrap[comparison][label] = bootstrap_difference(
                records[a_name], records[b_name], key, statistic,
                args.bootstrap_repetitions, rng,
            )

    output = {
        "seeds": args.seeds,
        "num_test_samples": 1000,
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "bootstrap_seed": args.bootstrap_seed,
        "aggregate": aggregate,
        "paired_bootstrap": bootstrap,
    }
    (root / "aggregate_results.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Three-seed ablation results",
        "",
        "Values are mean ± sample standard deviation across seeds.",
        "",
        "| Experiment | SI-SNRi mean (dB) | DoA acc@5° | DoA mean error | DoA median error |",
        "|---|---:|---:|---:|---:|",
    ]
    for experiment in EXPERIMENTS:
        metrics = aggregate[experiment]
        def fmt(key, scale=1.0, suffix=""):
            if key not in metrics:
                return "—"
            item = metrics[key]
            return f"{item['mean'] * scale:.3f} ± {item['std'] * scale:.3f}{suffix}"
        lines.append(
            f"| {experiment} | {fmt('si_snri_mean_db')} | "
            f"{fmt('doa_accuracy_5deg', 100.0, '%')} | "
            f"{fmt('mean_doa_error_deg', suffix='°')} | "
            f"{fmt('median_doa_error_deg', suffix='°')} |"
        )
    lines.extend(["", "## Paired bootstrap differences (A − B)", ""])
    for comparison, metrics in bootstrap.items():
        lines.append(f"### {comparison}")
        lines.append("")
        for metric, result in metrics.items():
            lines.append(
                f"- {metric}: {result['estimate']:.4f} "
                f"[95% CI {result['ci95_low']:.4f}, {result['ci95_high']:.4f}]"
            )
        lines.append("")
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(root / "RESULTS.md")


if __name__ == "__main__":
    main()
