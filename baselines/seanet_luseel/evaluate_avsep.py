"""Locked-test evaluation for the stereo-independent AV-SepFormer baseline."""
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
from baselines.seanet_luseel.model_avsep import StereoIndependentAVSepFormer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True); parser.add_argument("--split", default="test")
    parser.add_argument("--checkpoint", required=True); parser.add_argument("--pretrained-lipreading", required=True)
    parser.add_argument("--output-dir", required=True); parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8); parser.add_argument("--trim-percent", type=float, default=5.0)
    return parser.parse_args()


def summarize(values, trim):
    values = np.asarray(values, dtype=np.float64); n = int(len(values) * trim / 100.0)
    clipped = np.sort(values)[n:-n] if n else values
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "std": float(values.std()), "trimmed_mean": float(clipped.mean())}


@torch.inference_mode()
def main():
    args = parse_args(); device = torch.device("cuda"); torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    dataset = SEANetSpatialDataset(args.metadata, split=args.split, config=Config(), center_crop_audio=True)
    kwargs = {"persistent_workers": True, "prefetch_factor": 2} if args.num_workers else {}
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=True, worker_init_fn=_seed_worker, **kwargs)
    v = Config().visual
    lip = VisualEncoder(mouth_crop_size=v.mouth_crop_size, mouth_tcn_hidden=v.mouth_tcn_hidden,
                        mouth_tcn_layers=v.mouth_tcn_layers, mouth_tcn_kernel=v.mouth_tcn_kernel,
                        mouth_tcn_dropout=v.mouth_tcn_dropout,
                        pretrained_lipreading=args.pretrained_lipreading).to(device)
    lip.freeze_backbones(); lip.eval()
    model = StereoIndependentAVSepFormer().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt); model.eval()
    rows = []
    for index, batch in enumerate(loader, 1):
        mix = batch["mixture"].to(device, non_blocking=True); target = batch["binaural"].to(device, non_blocking=True)
        lips = lip.lip_encoder(batch["mouth_roi"].to(device, non_blocking=True))
        output = _si_snr_per_sample(model(mix, lips), target).cpu().numpy()
        mixture = _si_snr_per_sample(mix, target).cpu().numpy()
        for j, (score, mixture_score) in enumerate(zip(output, mixture)):
            rows.append({"sample_index": (index - 1) * args.batch_size + j, "si_snr_db": float(score),
                         "mixture_si_snr_db": float(mixture_score), "si_snri_db": float(score - mixture_score)})
        if index % 50 == 0:
            print(f"step {index}/{len(loader)} mean_si_snri={np.mean([r['si_snri_db'] for r in rows]):.3f}", flush=True)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report = {"checkpoint": str(Path(args.checkpoint).resolve()), "num_samples": len(rows),
              "trim_percent_each_tail": args.trim_percent,
              "model": "Stereo-independent AV-SepFormer with frozen target lip encoder",
              "si_snr_db": summarize([r["si_snr_db"] for r in rows], args.trim_percent),
              "mixture_si_snr_db": summarize([r["mixture_si_snr_db"] for r in rows], args.trim_percent),
              "si_snri_db": summarize([r["si_snri_db"] for r in rows], args.trim_percent)}
    with open(out / "summary.json", "w") as f: json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__": main()
