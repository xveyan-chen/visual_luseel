"""Resume the 50k/5k/5k v2 experiments from epoch 30 to epoch 60.

This uses full `latest.pt` checkpoints from v2_large_50k_30ep, so optimizer,
scheduler, global_step, and best validation state are preserved.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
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


GPU_QUEUES = {
    "0": [
        {"name": "joint_seed42", "seed": 42, "extra": [], "selection": "best_total_model.pt"},
    ],
    "1": [
        {"name": "joint_seed43", "seed": 43, "extra": [], "selection": "best_total_model.pt"},
    ],
    "2": [
        {"name": "joint_seed44", "seed": 44, "extra": [], "selection": "best_total_model.pt"},
    ],
    "3": [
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
    ],
}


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


def copy_previous_records(job_name: str) -> None:
    src_ckpt_dir = SRC_ROOT / job_name / "checkpoints"
    dst_ckpt_dir = DST_ROOT / job_name / "checkpoints"
    dst_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Copy history so the resumed run's history remains epoch 1..60.
    for filename in ("history.json", "history.csv", "training_summary.json"):
        src = src_ckpt_dir / filename
        dst = dst_ckpt_dir / filename
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    # Copy previous best model-only checkpoints so the new run still has valid
    # selected checkpoints even if epoch 31..60 fails to improve a metric.
    for pattern in ("best*.pt",):
        for src in src_ckpt_dir.glob(pattern):
            dst = dst_ckpt_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)


def run_job(gpu: str, job: dict) -> str:
    name = job["name"]
    src_checkpoint_dir = SRC_ROOT / name / "checkpoints"
    resume_checkpoint = src_checkpoint_dir / "latest.pt"
    if not resume_checkpoint.exists():
        raise FileNotFoundError(f"Missing resume checkpoint: {resume_checkpoint}")

    run_dir = DST_ROOT / name
    checkpoint_dir = run_dir / "checkpoints"
    marker = run_dir / "training_completed.json"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"

    copy_previous_records(name)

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
        run_logged(command, run_dir / "train.log", env)
        marker.write_text(
            json.dumps(
                {
                    "gpu": gpu,
                    **job,
                    "resume_checkpoint": str(resume_checkpoint),
                    "target_total_epochs": 60,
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
        run_logged(command, run_dir / "inference.log", env)
    return name


def run_queue(gpu: str, jobs: list[dict]) -> tuple[str, list[str]]:
    completed = []
    for job in jobs:
        completed.append(run_job(gpu, job))
    return gpu, completed


def main() -> None:
    DST_ROOT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "source_root": str(SRC_ROOT),
        "output_root": str(DST_ROOT),
        "dataset": {"train": str(TRAIN_META), "val": str(VAL_META), "test": str(TEST_META)},
        "gpu_queues": GPU_QUEUES,
        "resume_from_epoch": 30,
        "target_total_epochs": 60,
        "lr_patience": 3,
        "early_stop_patience": 5,
        "batch_size": 16,
        "num_workers_per_gpu": 8,
        "warmup_steps": 1250,
        "train_random_synchronized_crop": True,
        "checkpoint_policy": {
            "joint": "minimum validation total loss",
            "extraction_only": "maximum validation SI-SNRi",
            "localization_only": "minimum validation DoA loss",
        },
    }
    (DST_ROOT / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_queue, gpu, jobs) for gpu, jobs in GPU_QUEUES.items()]
        for future in as_completed(futures):
            gpu, completed = future.result()
            print(f"GPU {gpu} completed: {completed}", flush=True)


if __name__ == "__main__":
    main()
