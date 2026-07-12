"""Finish the interrupted 120-epoch run on free GPUs 2 and 3.

Current expected state:
- joint_seed42 and joint_seed43 may already be trained to 120.
- joint_seed44 and extraction_only_seed42 may still need training from 80 to 120.

This script:
1. Trains joint_seed44 on GPU2 if not completed.
2. Trains extraction_only_seed42 on GPU3 if not completed.
3. Runs 5k test inference for joint42/43/44 and extraction-only.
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


TRAIN_JOBS = {
    "2": {
        "name": "joint_seed44",
        "seed": 44,
        "extra": [],
        "selection": "best_total_model.pt",
    },
    "3": {
        "name": "extraction_only_seed42",
        "seed": 42,
        "extra": ["--disable-doa"],
        "selection": "best_separation_model.pt",
    },
}

INFER_JOBS = {
    "2": [
        {"name": "joint_seed42", "selection": "best_total_model.pt"},
        {"name": "joint_seed44", "selection": "best_total_model.pt"},
    ],
    "3": [
        {"name": "joint_seed43", "selection": "best_total_model.pt"},
        {"name": "extraction_only_seed42", "selection": "best_separation_model.pt"},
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


def training_done(name: str) -> bool:
    marker = ROOT120 / name / "training_completed.json"
    return marker.exists()


def train_job(gpu: str, job: dict) -> str:
    name = job["name"]
    copy_previous_records(name)
    if training_done(name):
        return f"{name}:already_done"
    resume = ROOT80 / name / "checkpoints" / "latest.pt"
    if not resume.exists():
        raise FileNotFoundError(f"Missing resume checkpoint: {resume}")

    run_dir = ROOT120 / name
    ckpt_dir = run_dir / "checkpoints"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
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
    run_logged(command, run_dir / "train_finish.log", env)
    (run_dir / "training_completed.json").write_text(
        json.dumps(
            {
                "gpu": gpu,
                "name": name,
                "seed": job["seed"],
                "selection": job["selection"],
                "resume_checkpoint": str(resume),
                "target_total_epochs": 120,
                "finish_script": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return name


def infer_job(gpu: str, job: dict) -> str:
    name = job["name"]
    selection = job["selection"]
    run_dir = ROOT120 / name
    ckpt = run_dir / "checkpoints" / selection
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing selected checkpoint: {ckpt}")
    metrics_dir = run_dir / f"metrics_{ckpt.stem}"
    if (metrics_dir / "summary.json").exists():
        return f"{name}:already_inferred"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    command = [
        PYTHON,
        PROJECT / "inference.py",
        "--metadata",
        TEST_META,
        "--split",
        "test",
        "--checkpoint",
        ckpt,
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
    run_logged(command, run_dir / "inference_finish.log", env)
    return name


def main() -> None:
    ROOT120.mkdir(parents=True, exist_ok=True)
    (ROOT120 / "finish_free23_protocol.json").write_text(
        json.dumps(
            {
                "train_jobs": TRAIN_JOBS,
                "infer_jobs": INFER_JOBS,
                "gpus": ["2", "3"],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(train_job, gpu, job) for gpu, job in TRAIN_JOBS.items()]
        for fut in as_completed(futures):
            print(f"TRAIN {fut.result()}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = []
        for gpu, jobs in INFER_JOBS.items():
            for job in jobs:
                futures.append(pool.submit(infer_job, gpu, job))
        for fut in as_completed(futures):
            print(f"INFER {fut.result()}", flush=True)


if __name__ == "__main__":
    main()
