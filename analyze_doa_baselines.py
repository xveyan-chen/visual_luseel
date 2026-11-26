#!/usr/bin/env python3
"""DoA prior/baseline analysis for spatial mixture datasets.

This script does not run the model. It checks how much DoA accuracy can be
explained by angle priors alone, and optionally diagnoses an existing
results.csv produced by inference.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np


def load_samples(path: str | Path) -> list[dict]:
    data = json.load(open(path, "r"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "samples" in data:
        return data["samples"]
    raise ValueError(f"Unsupported metadata format: {path}")


def circ_err_deg(pred: np.ndarray | float, target: np.ndarray | float) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return np.abs((pred - target + 180.0) % 360.0 - 180.0)


def summarize_errors(errors: np.ndarray, threshold: float = 5.0) -> dict:
    errors = np.asarray(errors, dtype=np.float64)
    return {
        "acc_at_5deg": float(np.mean(errors <= threshold)),
        "mae_deg": float(np.mean(errors)),
        "median_error_deg": float(np.median(errors)),
        "p90_error_deg": float(np.percentile(errors, 90)),
        "p95_error_deg": float(np.percentile(errors, 95)),
    }


def best_majority_angle(train_angles: np.ndarray, eval_angles: np.ndarray) -> tuple[float, dict]:
    counts = Counter(float(a) for a in train_angles)
    max_count = max(counts.values())
    candidates = sorted(a for a, c in counts.items() if c == max_count)
    # If several modes tie, report the one that is best on eval. This is still
    # a harmless prior baseline and we record the tie count.
    best_a = min(candidates, key=lambda a: np.mean(circ_err_deg(a, eval_angles)))
    errors = circ_err_deg(best_a, eval_angles)
    out = summarize_errors(errors)
    out.update(
        {
            "angle_deg": float(best_a),
            "train_count": int(counts[best_a]),
            "num_tied_modes": int(len(candidates)),
            "train_fraction": float(counts[best_a] / len(train_angles)),
        }
    )
    return best_a, out


def random_baseline(eval_angles: np.ndarray, candidate_angles: np.ndarray, rng: np.random.Generator, n_trials: int) -> dict:
    accs, maes = [], []
    medians = []
    for _ in range(n_trials):
        pred = rng.choice(candidate_angles, size=len(eval_angles), replace=True)
        err = circ_err_deg(pred, eval_angles)
        accs.append(float(np.mean(err <= 5.0)))
        maes.append(float(np.mean(err)))
        medians.append(float(np.median(err)))
    return {
        "trials": int(n_trials),
        "acc_at_5deg_mean": float(np.mean(accs)),
        "acc_at_5deg_std": float(np.std(accs, ddof=1)) if n_trials > 1 else 0.0,
        "mae_deg_mean": float(np.mean(maes)),
        "mae_deg_std": float(np.std(maes, ddof=1)) if n_trials > 1 else 0.0,
        "median_error_deg_mean": float(np.mean(medians)),
    }


def distribution_summary(angles: np.ndarray) -> dict:
    counts = Counter(float(a) for a in angles)
    total = len(angles)
    top = counts.most_common(20)
    probs = np.array([c / total for _, c in counts.items()], dtype=np.float64)
    entropy = -float(np.sum(probs * np.log2(probs + 1e-12)))
    return {
        "num_samples": int(total),
        "num_unique_angles": int(len(counts)),
        "top20": [{"angle_deg": float(a), "count": int(c), "fraction": float(c / total)} for a, c in top],
        "max_fraction": float(top[0][1] / total) if top else 0.0,
        "entropy_bits": entropy,
        "effective_num_angles": float(2.0**entropy),
    }


def load_results(path: str | Path) -> dict[int, dict]:
    rows = {}
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows[int(row["sample_index"])] = row
    return rows


def bin_key(x: float, bins: list[float]) -> str:
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo <= x < hi:
            return f"[{lo:g},{hi:g})"
    if x == bins[-1]:
        return f"[{bins[-2]:g},{bins[-1]:g}]"
    return "out_of_range"


def diagnose_results(test_samples: list[dict], results_csv: str | Path) -> dict:
    rows = load_results(results_csv)
    records = []
    closer_to_interferer = 0
    exact_interferer_5 = 0
    for i, s in enumerate(test_samples):
        if i not in rows:
            continue
        r = rows[i]
        pred = float(r["predicted_doa_deg"])
        target = float(s["anchor_azimuth"])
        interferer = float(s["interference_azimuth"])
        err_t = float(circ_err_deg(pred, target))
        err_i = float(circ_err_deg(pred, interferer))
        closer_to_interferer += int(err_i < err_t)
        exact_interferer_5 += int(err_i <= 5.0)
        records.append(
            {
                "sample_index": i,
                "target_angle": target,
                "interferer_angle": interferer,
                "angle_gap": float(s.get("azimuth_diff", circ_err_deg(target, interferer))),
                "pred": pred,
                "target_err": err_t,
                "interferer_err": err_i,
                "si_snri": float(r["si_snri_db"]) if r.get("si_snri_db") not in (None, "") else math.nan,
                "confidence": float(r["doa_confidence"]) if r.get("doa_confidence") not in (None, "") else math.nan,
            }
        )
    if not records:
        return {}

    target_errors = np.array([x["target_err"] for x in records])
    out = summarize_errors(target_errors)
    out["num_records"] = len(records)
    out["closer_to_interferer_fraction"] = closer_to_interferer / len(records)
    out["within_5deg_of_interferer_fraction"] = exact_interferer_5 / len(records)

    gap_bins = [0, 60, 75, 90, 120, 150, 181]
    by_gap = defaultdict(list)
    by_target_angle = defaultdict(list)
    for rec in records:
        by_gap[bin_key(rec["angle_gap"], gap_bins)].append(rec)
        by_target_angle[float(rec["target_angle"])].append(rec)

    def group_stats(group: list[dict]) -> dict:
        errs = np.array([x["target_err"] for x in group])
        sis = np.array([x["si_snri"] for x in group], dtype=np.float64)
        return {
            "count": len(group),
            "acc_at_5deg": float(np.mean(errs <= 5.0)),
            "mae_deg": float(np.mean(errs)),
            "median_error_deg": float(np.median(errs)),
            "mean_si_snri_db": float(np.nanmean(sis)),
        }

    out["by_angle_gap"] = {k: group_stats(v) for k, v in sorted(by_gap.items())}
    angle_items = []
    for a, group in by_target_angle.items():
        stats = group_stats(group)
        stats["angle_deg"] = a
        angle_items.append(stats)
    out["worst_target_angles_by_mae"] = sorted(angle_items, key=lambda x: (-x["mae_deg"], -x["count"]))[:20]
    out["best_target_angles_by_mae"] = sorted(angle_items, key=lambda x: (x["mae_deg"], -x["count"]))[:20]

    sis = np.array([x["si_snri"] for x in records], dtype=np.float64)
    if np.isfinite(sis).any():
        out["si_snri_correlation_with_doa_error"] = float(np.corrcoef(sis, target_errors)[0, 1])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-metadata", required=True)
    parser.add_argument("--val-metadata")
    parser.add_argument("--test-metadata", required=True)
    parser.add_argument("--results-csv", action="append", default=[])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--random-trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260709)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_samples(args.train_metadata)
    test = load_samples(args.test_metadata)
    val = load_samples(args.val_metadata) if args.val_metadata else []

    train_angles = np.array([float(s["anchor_azimuth"]) for s in train], dtype=np.float64)
    test_angles = np.array([float(s["anchor_azimuth"]) for s in test], dtype=np.float64)
    val_angles = np.array([float(s["anchor_azimuth"]) for s in val], dtype=np.float64) if val else None

    rng = np.random.default_rng(args.seed)
    unique_train_angles = np.array(sorted(set(train_angles.tolist())), dtype=np.float64)
    empirical_train_angles = train_angles.copy()
    uniform_1deg_angles = np.arange(360, dtype=np.float64)

    _, majority_test = best_majority_angle(train_angles, test_angles)
    report = {
        "train_metadata": args.train_metadata,
        "val_metadata": args.val_metadata,
        "test_metadata": args.test_metadata,
        "train_distribution": distribution_summary(train_angles),
        "test_distribution": distribution_summary(test_angles),
        "baselines_on_test": {
            "majority_train_angle": majority_test,
            "random_unique_train_angle": random_baseline(test_angles, unique_train_angles, rng, args.random_trials),
            "random_empirical_train_angle": random_baseline(test_angles, empirical_train_angles, rng, args.random_trials),
            "random_uniform_1deg": random_baseline(test_angles, uniform_1deg_angles, rng, args.random_trials),
        },
        "model_diagnostics": {},
    }
    if val_angles is not None:
        _, majority_val = best_majority_angle(train_angles, val_angles)
        report["val_distribution"] = distribution_summary(val_angles)
        report["baselines_on_val"] = {
            "majority_train_angle": majority_val,
            "random_unique_train_angle": random_baseline(val_angles, unique_train_angles, rng, args.random_trials),
            "random_empirical_train_angle": random_baseline(val_angles, empirical_train_angles, rng, args.random_trials),
            "random_uniform_1deg": random_baseline(val_angles, uniform_1deg_angles, rng, args.random_trials),
        }

    for result_csv in args.results_csv:
        key = Path(result_csv).parent.name
        report["model_diagnostics"][key] = diagnose_results(test, result_csv)

    json_path = out_dir / "doa_baseline_analysis.json"
    json.dump(report, open(json_path, "w"), indent=2)

    md_path = out_dir / "doa_baseline_analysis.md"
    with open(md_path, "w") as f:
        f.write("# DoA baseline analysis\n\n")
        f.write("## Angle prior baselines on test\n\n")
        f.write("| baseline | acc@5 | MAE | median error | note |\n")
        f.write("|---|---:|---:|---:|---|\n")
        b = report["baselines_on_test"]
        m = b["majority_train_angle"]
        f.write(
            f"| majority train angle | {m['acc_at_5deg']*100:.2f}% | {m['mae_deg']:.2f} | {m['median_error_deg']:.2f} | angle={m['angle_deg']:.1f}, train frac={m['train_fraction']*100:.2f}% |\n"
        )
        for name in ["random_unique_train_angle", "random_empirical_train_angle", "random_uniform_1deg"]:
            x = b[name]
            f.write(
                f"| {name} | {x['acc_at_5deg_mean']*100:.2f}±{x['acc_at_5deg_std']*100:.2f}% | {x['mae_deg_mean']:.2f}±{x['mae_deg_std']:.2f} | {x['median_error_deg_mean']:.2f} | {x['trials']} trials |\n"
            )
        f.write("\n## Model diagnostics on test\n\n")
        f.write("| model | acc@5 | MAE | median error | closer to interferer | within 5° of interferer | corr(SI-SNRi, DoA err) |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for name, d in report["model_diagnostics"].items():
            if not d:
                continue
            f.write(
                f"| {name} | {d['acc_at_5deg']*100:.2f}% | {d['mae_deg']:.2f} | {d['median_error_deg']:.2f} | "
                f"{d['closer_to_interferer_fraction']*100:.2f}% | {d['within_5deg_of_interferer_fraction']*100:.2f}% | "
                f"{d.get('si_snri_correlation_with_doa_error', float('nan')):.3f} |\n"
            )
        f.write("\n## Target angle distributions\n\n")
        f.write(
            f"- Train: {report['train_distribution']['num_unique_angles']} unique angles, "
            f"max single-angle fraction {report['train_distribution']['max_fraction']*100:.2f}%, "
            f"effective angles {report['train_distribution']['effective_num_angles']:.1f}\n"
        )
        f.write(
            f"- Test: {report['test_distribution']['num_unique_angles']} unique angles, "
            f"max single-angle fraction {report['test_distribution']['max_fraction']*100:.2f}%, "
            f"effective angles {report['test_distribution']['effective_num_angles']:.1f}\n"
        )

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
