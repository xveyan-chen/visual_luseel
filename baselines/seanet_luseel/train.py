"""Train the official SEANet architecture on LuSeeL spatial mixtures.

Only extraction supervision is used. Checkpoints are selected by validation
SI-SNRi; test evaluation is implemented separately in ``evaluate.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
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
    parser.add_argument("--split", default="train")
    parser.add_argument("--val-metadata", required=True)
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--pretrained-lipreading", required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--val-every", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stop-patience", type=int, default=30)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(path: str, split: str, args: argparse.Namespace, train: bool) -> DataLoader:
    cfg = Config()
    dataset = SEANetSpatialDataset(
        path, split=split, config=cfg, center_crop_audio=not train
    )
    generator = torch.Generator().manual_seed(args.seed + (0 if train else 1))
    kwargs = {}
    if args.num_workers:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
        **kwargs,
    )


def negative_si_snr(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Official SI-SNR objective, averaged over ears and batch."""
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    projection = (
        (estimate * target).sum(dim=-1, keepdim=True)
        / (target.square().sum(dim=-1, keepdim=True) + 1e-6)
        * target
    )
    noise = estimate - projection
    values = 10 * torch.log10(
        projection.square().sum(dim=-1) / (noise.square().sum(dim=-1) + 1e-6) + 1e-6
    )
    return -values.mean()


@torch.inference_mode()
def validate(
    model: StereoIndependentSEANet,
    lip_encoder: VisualEncoder,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    lip_encoder.eval()
    output_scores, mixture_scores = [], []
    for batch in loader:
        mixture = batch["mixture"].to(device, non_blocking=True)
        target = batch["binaural"].to(device, non_blocking=True)
        lips = lip_encoder.lip_encoder(batch["mouth_roi"].to(device, non_blocking=True))
        stages, _ = model(mixture, lips)
        output_scores.append(_si_snr_per_sample(stages[-1], target).cpu())
        mixture_scores.append(_si_snr_per_sample(mixture, target).cpu())
    output = torch.cat(output_scores).mean().item()
    mixture = torch.cat(mixture_scores).mean().item()
    return {"si_snr": output, "si_snri": output - mixture}


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "protocol.json", "w") as handle:
        json.dump(vars(args), handle, indent=2)

    train_loader = make_loader(args.metadata, args.split, args, train=True)
    val_loader = make_loader(args.val_metadata, args.val_split, args, train=False)
    # Match the frozen lipreading architecture used by the LuSeeL experiments;
    # do not use the identity branch or the identity frame in this baseline.
    visual_cfg = Config().visual
    lip_encoder = VisualEncoder(
        mouth_crop_size=visual_cfg.mouth_crop_size,
        mouth_tcn_hidden=visual_cfg.mouth_tcn_hidden,
        mouth_tcn_layers=visual_cfg.mouth_tcn_layers,
        mouth_tcn_kernel=visual_cfg.mouth_tcn_kernel,
        mouth_tcn_dropout=visual_cfg.mouth_tcn_dropout,
        pretrained_lipreading=args.pretrained_lipreading,
    ).to(device)
    lip_encoder.freeze_backbones()
    lip_encoder.eval()
    model = StereoIndependentSEANet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.val_every, gamma=0.97)
    scaler = GradScaler()
    best, bad_epochs, history = -float("inf"), 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            mixture = batch["mixture"].to(device, non_blocking=True)
            target = batch["binaural"].to(device, non_blocking=True)
            with torch.no_grad():
                lips = lip_encoder.lip_encoder(batch["mouth_roi"].to(device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                target_stages, residual_stages = model(mixture, lips)
                residual_target = mixture - target
                main = negative_si_snr(target_stages[-1], target)
                aux_target = negative_si_snr(target_stages[:-1], target.unsqueeze(0).expand_as(target_stages[:-1]))
                aux_residual = negative_si_snr(residual_stages, residual_target.unsqueeze(0).expand_as(residual_stages))
                loss = main + args.alpha * (aux_target + aux_residual)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            if step % 100 == 0 or step == len(train_loader):
                print(f"[Epoch {epoch}] step {step}/{len(train_loader)} loss={total_loss/step:.4f}", flush=True)

        row = {"epoch": epoch, "train_loss": total_loss / len(train_loader), "lr": optimizer.param_groups[0]["lr"]}
        if epoch % args.val_every == 0:
            scores = validate(model, lip_encoder, val_loader, device)
            row.update({f"val_{key}": value for key, value in scores.items()})
            print(f"[Epoch {epoch}] val_si_snr={scores['si_snr']:.3f} val_si_snri={scores['si_snri']:.3f}", flush=True)
            if scores["si_snri"] > best:
                best, bad_epochs = scores["si_snri"], 0
                torch.save({"epoch": epoch, "model": model.state_dict(), "val": scores}, save_dir / "best_model.pt")
            else:
                bad_epochs += args.val_every
        history.append(row)
        with open(save_dir / "history.json", "w") as handle:
            json.dump(history, handle, indent=2)
        with open(save_dir / "history.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted({key for item in history for key in item}))
            writer.writeheader(); writer.writerows(history)
        scheduler.step()
        if bad_epochs >= args.early_stop_patience:
            print(f"[main] Early stopping at epoch {epoch}", flush=True)
            break


if __name__ == "__main__":
    main()
