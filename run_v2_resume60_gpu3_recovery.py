"""Recover GPU3 queue for v2_large_50k_60ep_resume.

The first all-GPU resume run hit a summary bug for extraction-only because DoA
metrics are None. After fixing train.py, this script reruns only the GPU3 queue:

1. extraction_only_seed42 from the original 30ep latest checkpoint to epoch 60
2. localization_only_seed42 from the original 30ep latest checkpoint to epoch 60

It then runs the same 5k test inference for each selected checkpoint.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
PYTHON = "/home/cxy/miniconda3/envs/visualvoice/bin/python"
DATA = Path("/datasets/voxceleb2_exchange_datasets")
TRAIN_META = DATA / "spatial_mixtures_v2_train/metadata.json"
VAL_META = DATA / "spatial_mixtures_v2_val/metadata.json"
TEST_META = DATA / "spatial_mixtures_v2_test/metadata.json"
LIP = "/home/cxy/work1/luseel/pretrained_models/lipreading_best.pth"
FACE = "/home/cxy/work1/luseel/pretrained_models/facial_best.pth"
SRC_ROOT = PROJECT / "v2_large_50k_30ep"
DST_ROOT = PROJECT / "v2_large_50k_60ep_resume"

JOBS = [
    {
        "name": "extraction_only_seed42",
        "seed": 42,
        "extra": ["--disable-doa"],
        "selection": "best_separation_model.pt",
    },
    {
        "name": "localization_only_seed42",
        "seed": 42,
        "extra": ["--localization-only"],
        "selection": "best_doa_loss_model.pt",
    },
]


def run_logged(command: list[object], log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("COMMAND: " + " ".join(map(str, command)) + "\n")
        handle.flush()
        subprocess.run(
            list(map(str, command)),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )


def ensure_initial_records(job_name: str) -> None:
    src_ckpt_dir = SRC_ROOT / job_name / "checkpoints"
    dst_ckpt_dir = DST_ROOT / job_name / "checkpoints"
    dst_ckpt_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("history.json", "history.csv", "training_summary.json"):
        dst = dst_ckpt_dir / filename
        if not dst.exists():
            shutil.copy2(src_ckpt_dir / filename, dst)
    for src in src_ckpt_dir.glob("best*.pt"):
        dst = dst_ckpt_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)


def run_job(job: dict) -> str:
    name = job["name"]
    ensure_initial_records(name)
    run_dir = DST_ROOT / name
    checkpoint_dir = run_dir / "checkpoints"
    resume_checkpoint = SRC_ROOT / name / "checkpoints" / "latest.pt"
    marker = run_dir / "training_completed.json"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "3"
    env["PYTHONUNBUFFERED"] = "1"

    if not marker.exists():
        command = [
            PYTHON,
            PROJECT / "train.py",
            "--metadata",
            TRAIN_META,
            "--split",
            "train",
            "--val-metadata",
            VAL_META,
            "--val-split",
            "val",
            "--pretrained-lipreading",
            LIP,
            "--pretrained-facial",
            FACE,
            "--epochs",
            "60",
            "--batch-size",
            "16",
            "--lr",
            "1e-4",
            "--warmup-steps",
            "1250",
            "--lr-patience",
            "3",
            "--early-stop-patience",
            "5",
            "--save-dir",
            checkpoint_dir,
            "--num-workers",
            "8",
            "--seed",
            str(job["seed"]),
            "--resume",
            resume_checkpoint,
            *job["extra"],
        ]
        run_logged(command, run_dir / "train_recovery.log", env)
        marker.write_text(
            json.dumps(
                {
                    "gpu": "3",
                    **job,
                    "resume_checkpoint": str(resume_checkpoint),
                    "target_total_epochs": 60,
                    "recovery": True,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    checkpoint = checkpoint_dir / job["selection"]
    metrics_dir = run_dir / f"metrics_{checkpoint.stem}"
    if not (metrics_dir / "summary.json").exists():
        command = [
            PYTHON,
            PROJECT / "inference.py",
            "--metadata",
            TEST_META,
            "--split",
            "test",
            "--checkpoint",
            checkpoint,
            "--out-dir",
            metrics_dir,
            "--device",
            "cuda",
            "--batch-size",
            "32",
            "--num-workers",
            "8",
            "--metrics-only",
            "--save-records",
            "--trim-percent",
            "5",
        ]
        run_logged(command, run_dir / "inference_recovery.log", env)
    return name


def main() -> None:
    DST_ROOT.mkdir(parents=True, exist_ok=True)
    for job in JOBS:
        name = run_job(job)
        print(f"GPU3 recovery completed: {name}", flush=True)


if __name__ == "__main__":
    main()
