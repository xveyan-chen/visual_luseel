"""Locked-test evaluation for the stereo-independent SEANet baseline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.config import Config
from dataset import _seed_worker
from inference import _si_snr_per_sample
from models.visual_encoder import VisualEncoder
from baselines.seanet_luseel.data import SEANetSpatialDataset
from baselines.seanet_luseel.model import StereoIndependentSEANet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pretrained-lipreading", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--trim-percent", type=float, default=5.0)
    return parser.parse_args()


def summary(values: list[float], trim: float) -> dict:
    array = np.asarray(values, dtype=np.float64)
    n = int(len(array) * trim / 100.0)
    clipped = array[n:-n] if n else array
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
        "trimmed_mean": float(clipped.mean()),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    cfg = Config()
    dataset = SEANetSpatialDataset(
        args.metadata, split=args.split, config=cfg, center_crop_audio=True
    )
    loader_kwargs = {}
    if args.num_workers:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, worker_init_fn=_seed_worker,
        **loader_kwargs,
    )
    visual_cfg = cfg.visual
    lip_encoder = VisualEncoder(
        mouth_crop_size=visual_cfg.mouth_crop_size,
        mouth_tcn_hidden=visual_cfg.mouth_tcn_hidden,
        mouth_tcn_layers=visual_cfg.mouth_tcn_layers,
        mouth_tcn_kernel=visual_cfg.mouth_tcn_kernel,
        mouth_tcn_dropout=visual_cfg.mouth_tcn_dropout,
        pretrained_lipreading=args.pretrained_lipreading,
    ).to(device)
    lip_encoder.freeze_backbones(); lip_encoder.eval()
    model = StereoIndependentSEANet().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint)
    model.eval()

    records = []
    with torch.inference_mode():
        for offset, batch in enumerate(loader):
            mixture = batch["mixture"].to(device, non_blocking=True)
            target = batch["binaural"].to(device, non_blocking=True)
            lips = lip_encoder.lip_encoder(batch["mouth_roi"].to(device, non_blocking=True))
            estimates, _ = model(mixture, lips)
            est_score = _si_snr_per_sample(estimates[-1], target).cpu().numpy()
            mix_score = _si_snr_per_sample(mixture, target).cpu().numpy()
            for item, (out, mix) in enumerate(zip(est_score, mix_score)):
                records.append({
                    "sample_index": offset * args.batch_size + item,
                    "si_snr_db": float(out),
                    "mixture_si_snr_db": float(mix),
                    "si_snri_db": float(out - mix),
                })

    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    with open(output / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "num_samples": len(records),
        "trim_percent_each_tail": args.trim_percent,
        "model": "Stereo-independent SEANet with frozen target lip encoder",
        "si_snr_db": summary([r["si_snr_db"] for r in records], args.trim_percent),
        "mixture_si_snr_db": summary([r["mixture_si_snr_db"] for r in records], args.trim_percent),
        "si_snri_db": summary([r["si_snri_db"] for r in records], args.trim_percent),
    }
    with open(output / "summary.json", "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
