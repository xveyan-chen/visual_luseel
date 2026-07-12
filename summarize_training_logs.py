"""Recover convergence diagnostics from legacy train.log files."""

import argparse
import json
import re
import statistics
from pathlib import Path


EPOCH_RE = re.compile(
    r"\[Epoch (?P<epoch>\d+)\] train_loss=(?P<train_loss>[-\d.]+) "
    r"val_loss=(?P<val_loss>[-\d.]+) val_si_snr=(?P<val_si_snr>[-\d.]+)dB "
    r"val_si_snri=(?P<val_si_snri>[-\d.]+)dB val_freq=(?P<val_freq>[-\d.]+) "
    r"val_doa=(?P<val_doa>[-\d.]+) val_doa_acc5=(?P<val_doa_acc5>[-\d.nan]+) "
    r"val_doa_mae=(?P<val_doa_mae>[-\d.nan]+)deg"
)


def number(value):
    return None if value == "nan" else float(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="ablation_3seed")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    runs = []
    for log_path in sorted(root.glob("*/seed_*/train.log")):
        history = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            match = EPOCH_RE.search(line)
            if not match:
                continue
            item = match.groupdict()
            history.append({
                "epoch": int(item["epoch"]),
                "train_loss": float(item["train_loss"]),
                "val_loss": float(item["val_loss"]),
                "val_si_snr": float(item["val_si_snr"]),
                "val_si_snri": float(item["val_si_snri"]),
                "val_freq": float(item["val_freq"]),
                "val_doa": float(item["val_doa"]),
                "val_doa_acc5": number(item["val_doa_acc5"]),
                "val_doa_mae": number(item["val_doa_mae"]),
            })
        if not history:
            continue
        best = min(history, key=lambda row: row["val_loss"])
        last = history[-1]
        text = log_path.read_text(encoding="utf-8")
        runs.append({
            "experiment": log_path.parents[1].name,
            "seed": int(log_path.parent.name.split("_")[-1]),
            "epochs_completed": len(history),
            "stop_reason": "early_stopping" if "Early stopping" in text else "max_epochs",
            "best_epoch": best["epoch"],
            "best_train_loss": best["train_loss"],
            "best_val_loss": best["val_loss"],
            "loss_gap_val_minus_train": best["val_loss"] - best["train_loss"],
            "last_val_loss": last["val_loss"],
            "val_loss_deterioration_after_best": last["val_loss"] - best["val_loss"],
            "best_val_si_snri": best["val_si_snri"],
            "best_val_doa_acc5": best["val_doa_acc5"],
            "best_val_doa_mae": best["val_doa_mae"],
        })

    groups = {}
    for experiment in sorted({run["experiment"] for run in runs}):
        selected = [run for run in runs if run["experiment"] == experiment]
        def mean(key):
            values = [run[key] for run in selected if run[key] is not None]
            return statistics.mean(values) if values else None
        groups[experiment] = {
            "num_seeds": len(selected),
            "mean_best_epoch": mean("best_epoch"),
            "mean_loss_gap_val_minus_train": mean("loss_gap_val_minus_train"),
            "mean_val_loss_deterioration_after_best": mean(
                "val_loss_deterioration_after_best"
            ),
            "early_stopped_seeds": sum(
                run["stop_reason"] == "early_stopping" for run in selected
            ),
        }
    output = {"runs": runs, "groups": groups}
    (root / "training_diagnostics.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Training diagnostics",
        "",
        "Recovered from legacy logs. Per-epoch train SI-SNR/DoA metrics were not logged,",
        "so the available train/validation gap is based on total loss.",
        "",
        "| Experiment | Best epoch | Val−train loss gap | Val deterioration after best | Early stopped |",
        "|---|---:|---:|---:|---:|",
    ]
    for experiment, item in groups.items():
        lines.append(
            f"| {experiment} | {item['mean_best_epoch']:.1f} | "
            f"{item['mean_loss_gap_val_minus_train']:.3f} | "
            f"{item['mean_val_loss_deterioration_after_best']:.3f} | "
            f"{item['early_stopped_seeds']}/{item['num_seeds']} |"
        )
    (root / "TRAINING_DIAGNOSTICS.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(root / "TRAINING_DIAGNOSTICS.md")


if __name__ == "__main__":
    main()
