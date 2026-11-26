"""Evaluate pure Visual/GCC MLP target-conditioned DoA baselines."""
from __future__ import annotations

import argparse
import csv
import json
import os

import torch

from configs.config import Config
from dataset import build_dataloader, build_gcc_only_dataloader
from models.visual_gcc_mlp import VisualGCCMLP


def move(batch, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def circular_error(pred, target):
    signed = torch.remainder(pred.float() - target + 180.0, 360.0) - 180.0
    return signed.abs()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--mode", choices=sorted(VisualGCCMLP.MODES), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trim-percent", type=float, default=5.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    cfg = Config()
    loader_builder = build_gcc_only_dataloader if args.mode == "gcc_only" else build_dataloader
    loader = loader_builder(args.metadata, "test", cfg, shuffle=False, center_crop_audio=True,
                            num_workers=args.num_workers, seed=0)
    model = VisualGCCMLP(cfg, args.mode).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    rows, offset = [], 0
    for batch in loader:
        batch = move(batch, device)
        logits = model(batch)["doa_pred"]
        pred = logits.argmax(dim=-1)
        target = batch["doa_gt"]
        error = circular_error(pred, target)
        for i in range(target.shape[0]):
            rows.append({"sample_index": offset + i, "doa_gt_deg": float(target[i]),
                         "doa_pred_deg": int(pred[i]), "doa_error_deg": float(error[i]),
                         "doa_within_5deg": int(error[i] <= 5)})
        offset += target.shape[0]

    errors = torch.tensor([r["doa_error_deg"] for r in rows])
    trim = int(len(errors) * args.trim_percent / 100.0)
    trimmed = errors.sort().values[trim:len(errors) - trim] if trim else errors
    summary = {
        "checkpoint": os.path.abspath(args.checkpoint), "mode": args.mode,
        "num_samples": len(rows), "trim_percent_each_tail": args.trim_percent,
        "doa_accuracy_5deg": float(sum(r["doa_within_5deg"] for r in rows) / len(rows)),
        "mean_doa_error_deg": float(errors.mean()), "median_doa_error_deg": float(errors.median()),
        "std_doa_error_deg": float(errors.std(unbiased=False)),
        "trimmed_mean_doa_error_deg": float(trimmed.mean()),
    }
    with open(os.path.join(args.out_dir, "results.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
