"""Continue the v2 epoch-80 run using only currently free GPUs 0, 1, and 3.

GPU2 is intentionally avoided because it is being used by another job.

Queue:
- GPU0: joint_seed42, then joint_seed44
- GPU1: joint_seed43
- GPU3: extraction_only_seed42, then localization_only_seed42

Already-started jobs resume from v2_large_50k_80ep_resume/*/latest.pt.
Localization-only resumes from the completed 30-epoch checkpoint because it did
not start in the interrupted 80-epoch run.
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
ROOT80 = PROJECT / "v2_large_50k_80ep_resume"


GPU_QUEUES = {
    "0": [
        {
            "name": "joint_seed42",
            "seed": 42,
            "extra": [],
            "selection": "best_total_model.pt",
            "source_root": ROOT80,
        },
        {
            "name": "joint_seed44",
            "seed": 44,
            "extra": [],
            "selection": "best_total_model.pt",
            "source_root": ROOT80,
        },
    ],
    "1": [
        {
            "name": "joint_seed43",
            "seed": 43,
            "extra": [],
            "selection": "best_total_model.pt",
            "source_root": ROOT80,
        },
    ],
    "3": [
        {
            "name": "extraction_only_seed42",
            "seed": 42,
            "extra": ["--disable-doa"],
            "selection": "best_separation_model.pt",
            "source_root": ROOT80,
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


def ensure_records(source_root: Path, name: str) -> None:
    src_ckpt = source_root / name / "checkpoints"
    dst_ckpt = ROOT80 / name / "checkpoints"
    dst_ckpt.mkdir(parents=True, exist_ok=True)
    for filename in ("history.json", "history.csv", "training_summary.json"):
        dst = dst_ckpt / filename
        src = src_ckpt / filename
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    for src in src_ckpt.glob("best*.pt"):
        dst = dst_ckpt / src.name
        if not dst.exists():
            shutil.copy2(src, dst)


def run_job(gpu: str, job: dict) -> str:
    name = job["name"]
    source_root = Path(job["source_root"])
    ensure_records(source_root, name)
    resume = source_root / name / "checkpoints" / "latest.pt"
    if not resume.exists():
        raise FileNotFoundError(f"Missing resume checkpoint: {resume}")

    run_dir = ROOT80 / name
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
            ckpt_dir,
            "--num-workers",
            "8",
            "--seed",
            str(job["seed"]),
            "--resume",
            resume,
            *job["extra"],
        ]
        run_logged(command, run_dir / "train_continue_free013.log", env)
        marker.write_text(
            json.dumps(
                {
                    "gpu": gpu,
                    "name": name,
                    "seed": job["seed"],
                    "selection": job["selection"],
                    "source_root": str(source_root),
                    "resume_checkpoint": str(resume),
                    "target_total_epochs": 80,
                    "free_gpu_recovery": True,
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
        run_logged(command, run_dir / "inference_continue_free013.log", env)
    return name


def run_queue(gpu: str, jobs: list[dict]) -> tuple[str, list[str]]:
    done = []
    for job in jobs:
        done.append(run_job(gpu, job))
    return gpu, done


def main() -> None:
    ROOT80.mkdir(parents=True, exist_ok=True)
    (ROOT80 / "free013_protocol.json").write_text(
        json.dumps(
            {
                "avoid_gpu": "2",
                "reason": "GPU2 is occupied by Tiger",
                "gpu_queues": {
                    gpu: [
                        {k: str(v) if isinstance(v, Path) else v for k, v in job.items()}
                        for job in jobs
                    ]
                    for gpu, jobs in GPU_QUEUES.items()
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run_queue, gpu, jobs) for gpu, jobs in GPU_QUEUES.items()]
        for fut in as_completed(futures):
            gpu, done = fut.result()
            print(f"GPU {gpu} completed: {done}", flush=True)


if __name__ == "__main__":
    main()
