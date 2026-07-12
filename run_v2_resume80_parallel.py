"""Resume large v2 experiments to epoch 80.

Sources:
- joint_seed42/43/44 and extraction_only_seed42 resume from the completed
  epoch-60 run: v2_large_50k_60ep_resume/*/checkpoints/latest.pt
- localization_only_seed42 did not finish the epoch-60 queue, so it resumes
  directly from the completed epoch-30 run.

Outputs:
- v2_large_50k_80ep_resume/<experiment>/checkpoints
- v2_large_50k_80ep_resume/<experiment>/metrics_<selected_checkpoint>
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
ROOT30 = PROJECT / "v2_large_50k_30ep"
ROOT60 = PROJECT / "v2_large_50k_60ep_resume"
ROOT80 = PROJECT / "v2_large_50k_80ep_resume"


GPU_QUEUES = {
    "0": [
        {
            "name": "joint_seed42",
            "seed": 42,
            "extra": [],
            "selection": "best_total_model.pt",
            "source_root": ROOT60,
        },
    ],
    "1": [
        {
            "name": "joint_seed43",
            "seed": 43,
            "extra": [],
            "selection": "best_total_model.pt",
            "source_root": ROOT60,
        },
    ],
    "2": [
        {
            "name": "joint_seed44",
            "seed": 44,
            "extra": [],
            "selection": "best_total_model.pt",
            "source_root": ROOT60,
        },
    ],
    "3": [
        {
            "name": "extraction_only_seed42",
            "seed": 42,
            "extra": ["--disable-doa"],
            "selection": "best_separation_model.pt",
            "source_root": ROOT60,
        },
        {
            "name": "localization_only_seed42",
            "seed": 42,
            "extra": ["--localization-only"],
            "selection": "best_doa_loss_model.pt",
            "source_root": ROOT30,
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


def copy_previous_records(source_root: Path, job_name: str) -> None:
    src_ckpt_dir = source_root / job_name / "checkpoints"
    dst_ckpt_dir = ROOT80 / job_name / "checkpoints"
    dst_ckpt_dir.mkdir(parents=True, exist_ok=True)

    for filename in ("history.json", "history.csv", "training_summary.json"):
        src = src_ckpt_dir / filename
        dst = dst_ckpt_dir / filename
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    # Preserve previous best selected checkpoints so if epoch 61..80 does not
    # improve, inference still uses the best known validation checkpoint.
    for src in src_ckpt_dir.glob("best*.pt"):
        dst = dst_ckpt_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)


def run_job(gpu: str, job: dict) -> str:
    name = job["name"]
    source_root = Path(job["source_root"])
    resume_checkpoint = source_root / name / "checkpoints" / "latest.pt"
    if not resume_checkpoint.exists():
        raise FileNotFoundError(f"Missing resume checkpoint: {resume_checkpoint}")

    copy_previous_records(source_root, name)
    run_dir = ROOT80 / name
    checkpoint_dir = run_dir / "checkpoints"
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
            "80",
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
                    "name": name,
                    "seed": job["seed"],
                    "extra": job["extra"],
                    "selection": job["selection"],
                    "source_root": str(source_root),
                    "resume_checkpoint": str(resume_checkpoint),
                    "target_total_epochs": 80,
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
    ROOT80.mkdir(parents=True, exist_ok=True)
    protocol = {
        "output_root": str(ROOT80),
        "source_roots": {"epoch30": str(ROOT30), "epoch60": str(ROOT60)},
        "dataset": {"train": str(TRAIN_META), "val": str(VAL_META), "test": str(TEST_META)},
        "gpu_queues": {
            gpu: [
                {
                    **{k: str(v) if isinstance(v, Path) else v for k, v in job.items()},
                }
                for job in jobs
            ]
            for gpu, jobs in GPU_QUEUES.items()
        },
        "target_total_epochs": 80,
        "batch_size": 16,
        "num_workers_per_gpu": 8,
        "lr": 1e-4,
        "warmup_steps": 1250,
        "lr_patience": 3,
        "early_stop_patience": 5,
        "train_random_synchronized_crop": True,
    }
    (ROOT80 / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_queue, gpu, jobs) for gpu, jobs in GPU_QUEUES.items()]
        for future in as_completed(futures):
            gpu, completed = future.result()
            print(f"GPU {gpu} completed: {completed}", flush=True)


if __name__ == "__main__":
    main()
