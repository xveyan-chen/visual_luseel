"""Run the Soft-KL random-crop sanity suite on four independent GPUs."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
PYTHON = "/home/cxy/miniconda3/envs/visualvoice/bin/python"
TRAIN_META = PROJECT / "ablation_3seed/splits/train.json"
VAL_META = PROJECT / "ablation_3seed/splits/val.json"
TEST_META = "/datasets/voxceleb2_exchange_datasets/spatial_mixtures_test/metadata.json"
LIP = "/home/cxy/work1/luseel/pretrained_models/lipreading_best.pth"
FACE = "/home/cxy/work1/luseel/pretrained_models/facial_best.pth"
ROOT = PROJECT / "randomcrop_softkl_parallel"

JOBS = (
    {"name": "joint_seed42", "gpu": "0", "seed": 42, "extra": []},
    {"name": "joint_seed43", "gpu": "1", "seed": 43, "extra": []},
    {"name": "joint_seed44", "gpu": "2", "seed": 44, "extra": []},
    {
        "name": "localization_only_seed42",
        "gpu": "3",
        "seed": 42,
        "extra": ["--localization-only"],
    },
)


def run_logged(command, path, env):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("COMMAND: " + " ".join(map(str, command)) + "\n")
        handle.flush()
        subprocess.run(
            list(map(str, command)),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )


def run_job(job):
    run_dir = ROOT / job["name"]
    checkpoint_dir = run_dir / "checkpoints"
    marker = run_dir / "completed.json"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = job["gpu"]
    env["PYTHONUNBUFFERED"] = "1"
    if not marker.exists():
        train_command = [
            PYTHON, PROJECT / "train.py",
            "--metadata", TRAIN_META,
            "--split", "train",
            "--val-metadata", VAL_META,
            "--val-split", "val",
            "--pretrained-lipreading", LIP,
            "--pretrained-facial", FACE,
            "--epochs", "50",
            "--batch-size", "8",
            "--lr", "1e-4",
            "--warmup-steps", "2500",
            "--save-dir", checkpoint_dir,
            "--num-workers", "8",
            "--seed", str(job["seed"]),
            *job["extra"],
        ]
        # Deliberately no --center-crop-audio: training crops are random and
        # audio/video remain synchronized inside LUSEELDataset.
        run_logged(train_command, run_dir / "train.log", env)
        marker.write_text(
            json.dumps(job, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    for checkpoint_name in ("best_doa_loss_model.pt", "best_total_model.pt"):
        checkpoint = checkpoint_dir / checkpoint_name
        metrics_dir = run_dir / f"metrics_{checkpoint.stem}"
        if (metrics_dir / "summary.json").exists():
            continue
        inference_command = [
            PYTHON, PROJECT / "inference.py",
            "--metadata", TEST_META,
            "--split", "test",
            "--checkpoint", checkpoint,
            "--out-dir", metrics_dir,
            "--device", "cuda",
            "--batch-size", "8",
            "--num-workers", "8",
            "--metrics-only",
            "--save-records",
            "--trim-percent", "5",
        ]
        run_logged(inference_command, run_dir / f"inference_{checkpoint.stem}.log", env)
    return job["name"]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "description": "Soft-KL random synchronized crop sanity suite",
        "jobs": JOBS,
        "batch_size": 8,
        "num_workers": 8,
        "warmup_steps": 2500,
        "train_center_crop": False,
        "validation_center_crop": True,
        "primary_checkpoint": "best_doa_loss_model.pt",
    }
    (ROOT / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_job, job) for job in JOBS]
        for future in as_completed(futures):
            print("completed", future.result(), flush=True)


if __name__ == "__main__":
    main()
