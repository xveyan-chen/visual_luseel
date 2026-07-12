"""Continue v2 epoch-80 experiments using GPU3 only.

Use this when GPUs 0/1/2 are occupied by other jobs. All experiments run
sequentially on physical GPU3 and resume from the best available latest.pt.

Resume sources:
- joint_seed42/43/44 and extraction_only_seed42: v2_large_50k_80ep_resume/*/latest.pt
  if present, otherwise v2_large_50k_60ep_resume/*/latest.pt
- localization_only_seed42: v2_large_50k_80ep_resume latest if present,
  otherwise v2_large_50k_30ep latest.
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
ROOT30 = PROJECT / "v2_large_50k_30ep"
ROOT60 = PROJECT / "v2_large_50k_60ep_resume"
ROOT80 = PROJECT / "v2_large_50k_80ep_resume"


JOBS = [
    {"name": "joint_seed42", "seed": 42, "extra": [], "selection": "best_total_model.pt"},
    {"name": "joint_seed43", "seed": 43, "extra": [], "selection": "best_total_model.pt"},
    {"name": "joint_seed44", "seed": 44, "extra": [], "selection": "best_total_model.pt"},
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


def latest_source(name: str) -> Path:
    candidates = []
    if name == "localization_only_seed42":
        candidates = [ROOT80, ROOT30]
    else:
        candidates = [ROOT80, ROOT60]
    for root in candidates:
        p = root / name / "checkpoints" / "latest.pt"
        if p.exists():
            return root
    raise FileNotFoundError(f"No latest.pt found for {name} in {[str(x) for x in candidates]}")


def ensure_records(source_root: Path, name: str) -> None:
    src_ckpt = source_root / name / "checkpoints"
    dst_ckpt = ROOT80 / name / "checkpoints"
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


def run_job(job: dict) -> str:
    name = job["name"]
    source_root = latest_source(name)
    ensure_records(source_root, name)
    resume = source_root / name / "checkpoints" / "latest.pt"

    run_dir = ROOT80 / name
    ckpt_dir = run_dir / "checkpoints"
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
        run_logged(command, run_dir / "train_gpu3_only.log", env)
        marker.write_text(
            json.dumps(
                {
                    "gpu": "3",
                    "name": name,
                    "seed": job["seed"],
                    "selection": job["selection"],
                    "source_root": str(source_root),
                    "resume_checkpoint": str(resume),
                    "target_total_epochs": 80,
                    "gpu3_only": True,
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
        run_logged(command, run_dir / "inference_gpu3_only.log", env)
    return name


def main() -> None:
    ROOT80.mkdir(parents=True, exist_ok=True)
    (ROOT80 / "gpu3_only_protocol.json").write_text(
        json.dumps({"physical_gpu": 3, "jobs": JOBS}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for job in JOBS:
        print(f"Starting {job['name']} on GPU3", flush=True)
        done = run_job(job)
        print(f"Completed {done} on GPU3", flush=True)


if __name__ == "__main__":
    main()
