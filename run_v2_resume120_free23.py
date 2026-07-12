"""Resume Joint and Extraction-only v2 experiments from 80 to 120 epochs.

This launcher intentionally uses only physical GPUs 2 and 3, leaving GPUs 0/1
alone for Tiger or other jobs.

Queue:
- GPU2: joint_seed42 -> joint_seed44
- GPU3: joint_seed43 -> extraction_only_seed42

All jobs resume from:
  v2_large_50k_80ep_resume/<job>/checkpoints/latest.pt

Outputs:
  v2_large_50k_120ep_resume/<job>/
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
ROOT80 = PROJECT / "v2_large_50k_80ep_resume"
ROOT120 = PROJECT / "v2_large_50k_120ep_resume"


GPU_QUEUES = {
    "2": [
        {"name": "joint_seed42", "seed": 42, "extra": [], "selection": "best_total_model.pt"},
        {"name": "joint_seed44", "seed": 44, "extra": [], "selection": "best_total_model.pt"},
    ],
    "3": [
        {"name": "joint_seed43", "seed": 43, "extra": [], "selection": "best_total_model.pt"},
        {
            "name": "extraction_only_seed42",
            "seed": 42,
            "extra": ["--disable-doa"],
            "selection": "best_separation_model.pt",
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


def copy_previous_records(name: str) -> None:
    src_ckpt = ROOT80 / name / "checkpoints"
    dst_ckpt = ROOT120 / name / "checkpoints"
    dst_ckpt.mkdir(parents=True, exist_ok=True)
    for filename in ("history.json", "history.csv", "training_summary.json"):
        src = src_ckpt / filename
        dst = dst_ckpt / filename
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    for src in src_ckpt.glob("best*.pt"):
        dst = dst_ckpt / src.name
        if not dst.exists():
            shutil.copy2(src, dst)


def run_job(gpu: str, job: dict) -> str:
    name = job["name"]
    copy_previous_records(name)
    resume = ROOT80 / name / "checkpoints" / "latest.pt"
    if not resume.exists():
        raise FileNotFoundError(f"Missing resume checkpoint: {resume}")

    run_dir = ROOT120 / name
    ckpt_dir = run_dir / "checkpoints"
    marker = run_dir / "training_completed.json"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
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
            "120",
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
            ckpt_dir,
            "--num-workers",
            "8",
            "--seed",
            str(job["seed"]),
            "--resume",
            resume,
            *job["extra"],
        ]
        run_logged(command, run_dir / "train.log", env)
        marker.write_text(
            json.dumps(
                {
                    "gpu": gpu,
                    "name": name,
                    "seed": job["seed"],
                    "selection": job["selection"],
                    "resume_checkpoint": str(resume),
                    "target_total_epochs": 120,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    checkpoint = ckpt_dir / job["selection"]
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
    done = []
    for job in jobs:
        done.append(run_job(gpu, job))
    return gpu, done


def main() -> None:
    ROOT120.mkdir(parents=True, exist_ok=True)
    (ROOT120 / "protocol.json").write_text(
        json.dumps(
            {
                "source_root": str(ROOT80),
                "target_total_epochs": 120,
                "dataset": {
                    "train": str(TRAIN_META),
                    "val": str(VAL_META),
                    "test": str(TEST_META),
                },
                "gpu_queues": GPU_QUEUES,
                "avoid_gpus": ["0", "1"],
                "notes": "Only Joint and Extraction-only are extended to 120 epochs.",
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_queue, gpu, jobs) for gpu, jobs in GPU_QUEUES.items()]
        for future in as_completed(futures):
            gpu, done = future.result()
            print(f"GPU {gpu} completed: {done}", flush=True)


if __name__ == "__main__":
    main()
