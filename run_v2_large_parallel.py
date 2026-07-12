"""Four-GPU training launcher for the 50k/5k/5k v2 dataset."""

import json
import os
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
ROOT = PROJECT / "v2_large_50k_30ep"

# Each inner tuple runs sequentially on one GPU. The three Joint seeds run in
# parallel; GPU 3 completes both key single-task baselines.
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
            "name": "extraction_only_seed42", "seed": 42,
            "extra": ["--disable-doa"], "selection": "best_separation_model.pt",
        },
        {
            "name": "localization_only_seed42", "seed": 42,
            "extra": ["--localization-only"], "selection": "best_doa_loss_model.pt",
        },
    ],
}


def run_logged(command, log_path, env):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("COMMAND: " + " ".join(map(str, command)) + "\n")
        handle.flush()
        subprocess.run(
            list(map(str, command)), stdout=handle, stderr=subprocess.STDOUT,
            env=env, check=True,
        )


def run_job(gpu, job):
    run_dir = ROOT / job["name"]
    checkpoint_dir = run_dir / "checkpoints"
    marker = run_dir / "training_completed.json"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    if not marker.exists():
        command = [
            PYTHON, PROJECT / "train.py",
            "--metadata", TRAIN_META, "--split", "train",
            "--val-metadata", VAL_META, "--val-split", "val",
            "--pretrained-lipreading", LIP,
            "--pretrained-facial", FACE,
            "--epochs", "30", "--batch-size", "16", "--lr", "1e-4",
            "--warmup-steps", "1250",
            "--lr-patience", "3", "--early-stop-patience", "5",
            "--save-dir", checkpoint_dir,
            "--num-workers", "8", "--seed", str(job["seed"]),
            *job["extra"],
        ]
        # Training intentionally uses random synchronized crops. Validation is
        # center-cropped internally by train.py.
        run_logged(command, run_dir / "train.log", env)
        marker.write_text(json.dumps({"gpu": gpu, **job}, indent=2) + "\n")

    checkpoint = checkpoint_dir / job["selection"]
    metrics_dir = run_dir / f"metrics_{checkpoint.stem}"
    if not (metrics_dir / "summary.json").exists():
        command = [
            PYTHON, PROJECT / "inference.py",
            "--metadata", TEST_META, "--split", "test",
            "--checkpoint", checkpoint, "--out-dir", metrics_dir,
            "--device", "cuda", "--batch-size", "16", "--num-workers", "8",
            "--metrics-only", "--save-records", "--trim-percent", "5",
        ]
        run_logged(command, run_dir / "inference.log", env)
    return job["name"]


def run_queue(gpu, jobs):
    completed = []
    for job in jobs:
        completed.append(run_job(gpu, job))
    return gpu, completed


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "dataset": {"train": str(TRAIN_META), "val": str(VAL_META), "test": str(TEST_META)},
        "gpu_queues": GPU_QUEUES,
        "max_epochs": 30,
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
    (ROOT / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_queue, gpu, jobs) for gpu, jobs in GPU_QUEUES.items()]
        for future in as_completed(futures):
            gpu, completed = future.result()
            print(f"GPU {gpu} completed: {completed}", flush=True)


if __name__ == "__main__":
    main()
