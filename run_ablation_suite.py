"""Run the parameter-matched 3-seed LuSeeL ablation protocol.

Runs are sequential by design: one failed run stops the suite, and completed
checkpoints/metrics are skipped safely when the command is resumed.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


EXPERIMENTS = {
    "joint": [],
    "extraction_only": ["--disable-doa"],
    "localization_only": ["--localization-only"],
    "joint_f_only": ["--doa-features", "f_only"],
    "joint_gcc_only": ["--doa-features", "gcc_only"],
    "joint_stopgrad": ["--doa-stopgrad"],
}


def prepare_train_val_split(source: str, split_dir: Path, val_count: int = 300):
    """Create one fixed, deterministic 2700/300 sample split."""
    source_path = Path(source).resolve()
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    samples = payload["samples"] if isinstance(payload, dict) else payload
    # Derived metadata lives elsewhere, so preserve the meaning of paths that
    # were relative to the original metadata directory.
    for sample in samples:
        for key in ("mixture_file", "anchor_file", "anchor_video", "anchor_mouth_roi"):
            value = sample.get(key)
            if value and not Path(value).is_absolute():
                sample[key] = str((source_path.parent / value).resolve())
    if len(samples) != 3000:
        raise ValueError(f"Expected 3000 source training samples, got {len(samples)}")
    ranked_indices = sorted(
        range(len(samples)),
        key=lambda index: hashlib.sha256(
            str(samples[index].get("id", index)).encode("utf-8")
        ).hexdigest(),
    )
    val_indices = set(ranked_indices[:val_count])
    train_samples = [sample for index, sample in enumerate(samples) if index not in val_indices]
    val_samples = [sample for index, sample in enumerate(samples) if index in val_indices]
    split_dir.mkdir(parents=True, exist_ok=True)
    train_path = split_dir / "train.json"
    val_path = split_dir / "val.json"
    expected = ({"samples": train_samples}, {"samples": val_samples})
    for path, content in zip((train_path, val_path), expected):
        serialized = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != serialized:
            raise RuntimeError(f"Existing split differs: {path}")
        path.write_text(serialized, encoding="utf-8")
    return train_path, val_path, len(train_samples), len(val_samples)


def parse_int_list(value: str):
    return [int(item) for item in value.split(",") if item.strip()]


def parse_str_list(value: str):
    items = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(items) - set(EXPERIMENTS))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown experiments: {unknown}")
    return items


def run_logged(command, log_path: Path, env):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{datetime.now(timezone.utc).isoformat()}] COMMAND: ")
        log.write(" ".join(command) + "\n")
        log.flush()
        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("train", "eval", "all"), default="all")
    parser.add_argument("--root", default="ablation_3seed")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--cuda-device", default="0")
    parser.add_argument("--seeds", type=parse_int_list, default=[42, 43, 44])
    parser.add_argument(
        "--experiments",
        type=parse_str_list,
        default=list(EXPERIMENTS),
        help="Comma-separated experiment names",
    )
    parser.add_argument(
        "--train-metadata",
        default="/datasets/voxceleb2_exchange_datasets/spatial_mixtures_train/metadata.json",
    )
    parser.add_argument(
        "--test-metadata",
        default="/datasets/voxceleb2_exchange_datasets/spatial_mixtures_test/metadata.json",
    )
    parser.add_argument(
        "--pretrained-lipreading",
        default=str(Path(__file__).resolve().parent / "dependencies/pretrained_models/lipreading_best.pth"),
    )
    parser.add_argument(
        "--pretrained-facial",
        default=str(Path(__file__).resolve().parent / "dependencies/pretrained_models/facial_best.pth"),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    project = Path(__file__).resolve().parent
    root = (project / args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    train_split, val_split, train_count, val_count = prepare_train_val_split(
        args.train_metadata, root / "splits"
    )
    protocol = {
        "experiments": {name: EXPERIMENTS[name] for name in args.experiments},
        "seeds": args.seeds,
        "source_train_metadata": str(Path(args.train_metadata).resolve()),
        "train_metadata": str(train_split),
        "validation_metadata": str(val_split),
        "train_samples": train_count,
        "validation_samples": val_count,
        "validation_split": "fixed deterministic 2700/300 sample split",
        "test_metadata": str(Path(args.test_metadata).resolve()),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "num_workers": args.num_workers,
        "center_crop_audio": True,
        "early_stop_patience": 10,
        "lr_patience": 6,
        "trim_percent_each_tail": 5.0,
        "bootstrap_seed": 20260703,
        "bootstrap_repetitions": 10000,
    }
    protocol_path = root / "protocol.json"
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text(encoding="utf-8"))
        if previous != protocol:
            raise RuntimeError(
                f"Protocol mismatch in {protocol_path}; use a new --root"
            )
    else:
        protocol_path.write_text(
            json.dumps(protocol, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_device
    env["PYTHONUNBUFFERED"] = "1"

    for experiment in args.experiments:
        for seed in args.seeds:
            run_dir = root / experiment / f"seed_{seed}"
            checkpoint_dir = run_dir / "checkpoints"
            metrics_dir = run_dir / "metrics"
            best_checkpoint = checkpoint_dir / "best_model.pt"

            if args.phase in {"train", "all"} and not best_checkpoint.exists():
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                command = [
                    args.python,
                    str(project / "train.py"),
                    "--metadata", str(train_split),
                    "--split", "train",
                    "--val-metadata", str(val_split),
                    "--val-split", "val",
                    "--pretrained-lipreading", args.pretrained_lipreading,
                    "--pretrained-facial", args.pretrained_facial,
                    "--center-crop-audio",
                    "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size),
                    "--lr", str(args.lr),
                    "--save-dir", str(checkpoint_dir),
                    "--num-workers", str(args.num_workers),
                    "--seed", str(seed),
                    *EXPERIMENTS[experiment],
                ]
                run_logged(command, run_dir / "train.log", env)

            if args.phase in {"eval", "all"}:
                if not best_checkpoint.exists():
                    raise FileNotFoundError(best_checkpoint)
                summary = metrics_dir / "summary.json"
                records = metrics_dir / "results.csv"
                if not (summary.exists() and records.exists()):
                    command = [
                        args.python,
                        str(project / "inference.py"),
                        "--metadata", args.test_metadata,
                        "--split", "test",
                        "--checkpoint", str(best_checkpoint),
                        "--out-dir", str(metrics_dir),
                        "--device", "cuda",
                        "--batch-size", str(args.batch_size),
                        "--num-workers", str(args.num_workers),
                        "--metrics-only",
                        "--save-records",
                        "--trim-percent", "5",
                    ]
                    run_logged(command, run_dir / "inference.log", env)

    if args.phase in {"eval", "all"}:
        subprocess.run(
            [
                args.python,
                str(project / "summarize_ablation_suite.py"),
                "--root", str(root),
                "--seeds", ",".join(map(str, args.seeds)),
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
