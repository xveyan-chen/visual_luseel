"""
Trainer for LUSEEL visual-only binaural model.

Usage:
    python train.py --config configs/config.py --metadata datasets/metadata.json --split train
"""

import argparse
import os
import random
from datetime import datetime
from typing import Dict, Optional

import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader

from configs.config import Config, TrainConfig
from dataset import build_dataloader
from losses import LUSeeLLoss, si_snr
from models.luseel_binaural import LUSEELBinaural


# ---------------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    path: str,
    **extra,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    payload = {"model": model.state_dict(), **extra}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def move_batch_to_device(batch: Dict, device: torch.device) -> Dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


# ---------------------------------------------------------------------------
# Train loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: LUSEELBinaural,
    dataloader: DataLoader,
    criterion: LUSeeLLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_every: int = 50,
    grad_accum_steps: int = 1,
    train_state: Optional[Dict] = None,
    base_lr: float = 1e-4,
    warmup_steps: int = 0,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_si_snr = 0.0
    total_freq = 0.0
    total_doa = 0.0
    total_si_snri = 0.0
    train_state = train_state if train_state is not None else {"global_step": 0}
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(dataloader, start=1):
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)

        est_wav = outputs["est_wav"]           # [B, 2, T]
        target_wav = batch["binaural"]         # [B, 2, T]
        doa_pred = outputs.get("doa_pred")
        doa_gt = batch["doa_gt"]               # [B]

        # Compute combined loss and component losses
        loss = criterion(est_wav, target_wav, doa_pred, doa_gt)
        total_si_snr += criterion.last_si_snr.item()
        total_freq += criterion.last_freq.item()
        total_doa += criterion.last_doa.item()
        with torch.no_grad():
            mix_si_snr = si_snr(batch["mixture"], target_wav)
            total_si_snri += criterion.last_si_snr.item() - mix_si_snr.item()

        loss = loss / grad_accum_steps
        loss.backward()

        if step % grad_accum_steps == 0:
            train_state["global_step"] += 1
            if warmup_steps > 0 and train_state["global_step"] <= warmup_steps:
                warmup_scale = train_state["global_step"] / warmup_steps
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * warmup_scale
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * grad_accum_steps

        if step % log_every == 0:
            print(
                f"[Epoch {epoch}] step {step}/{len(dataloader)} | "
                f"loss={loss.item() * grad_accum_steps:.4f} "
                f"si_snr={criterion.last_si_snr.item():.4f}dB "
                f"si_snri={criterion.last_si_snr.item() - mix_si_snr.item():.4f}dB "
                f"freq={criterion.last_freq.item():.4f} "
                f"doa={criterion.last_doa.item():.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e}"
            )

    # Do not silently discard a partial accumulation at epoch end.
    if len(dataloader) % grad_accum_steps:
        train_state["global_step"] += 1
        if warmup_steps > 0 and train_state["global_step"] <= warmup_steps:
            warmup_scale = train_state["global_step"] / warmup_steps
            for group in optimizer.param_groups:
                group["lr"] = base_lr * warmup_scale
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    n = len(dataloader)
    return {
        "total_loss": total_loss / n,
        "si_snr": total_si_snr / n,
        "si_snri": total_si_snri / n,
        "freq": total_freq / n,
        "doa": total_doa / n,
    }


@torch.no_grad()
def validate(
    model: LUSEELBinaural,
    dataloader: DataLoader,
    criterion: LUSeeLLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_si_snr = 0.0
    total_freq = 0.0
    total_doa = 0.0
    correct_doa = 0
    total_doa_samples = 0
    total_si_snri = 0.0
    total_doa_abs_error = 0.0

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)

        loss = criterion(
            outputs["est_wav"],
            batch["binaural"],
            outputs["doa_pred"],
            batch["doa_gt"],
        )
        total_loss += loss.item()
        total_si_snr += criterion.last_si_snr.item()
        total_freq += criterion.last_freq.item()
        total_doa += criterion.last_doa.item()
        mix_si_snr = si_snr(batch["mixture"], batch["binaural"])
        total_si_snri += criterion.last_si_snr.item() - mix_si_snr.item()

        # DoA accuracy: predicted bin with highest score vs ground truth
        if outputs.get("doa_pred") is not None:
            pred_bin = outputs["doa_pred"].argmax(dim=-1)
            gt_bin = batch["doa_gt"]
            angular_error = torch.remainder(
                pred_bin.float() - gt_bin + 180.0, 360.0
            ) - 180.0
            angular_error = angular_error.abs()
            correct_doa += (angular_error <= 5.0).sum().item()
            total_doa_abs_error += angular_error.sum().item()
            total_doa_samples += gt_bin.numel()

    n = len(dataloader)
    doa_acc = (
        correct_doa / total_doa_samples if total_doa_samples else float("nan")
    )
    doa_mae = (
        total_doa_abs_error / total_doa_samples
        if total_doa_samples else float("nan")
    )
    return {
        "total_loss": total_loss / n,
        "si_snr": total_si_snr / n,
        "si_snri": total_si_snri / n,
        "freq": total_freq / n,
        "doa": total_doa / n,
        "doa_acc": doa_acc,
        "doa_mae": doa_mae,
    }


def main():
    parser = argparse.ArgumentParser(description="LUSEEL Training")
    parser.add_argument("--metadata", type=str, required=True, help="Path to train metadata JSON")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--val-metadata", type=str, default=None,
                        help="Path to validation/test metadata JSON (default: use --metadata with --val-split)")
    parser.add_argument("--val-split", type=str, default="val")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--pretrained-lipreading", type=str, default="", help="Path to pretrained lipreading weights")
    parser.add_argument("--pretrained-facial", type=str, default="", help="Path to pretrained facial/identity weights")
    parser.add_argument(
        "--finetune-visual",
        action="store_true",
        help="Fine-tune VisualVoice backbones instead of freezing pretrained features",
    )
    parser.add_argument(
        "--disable-doa",
        action="store_true",
        help="Train extraction only: do not construct or run the DoA branch",
    )
    parser.add_argument(
        "--extraction-only",
        action="store_true",
        help=(
            "Train with separation losses only while retaining the complete "
            "DoA branch, for parameter-matched ablations"
        ),
    )
    parser.add_argument(
        "--localization-only",
        action="store_true",
        help=(
            "Train the full model with DoA loss only. The decoder is kept in the "
            "forward pass, but SI-SNR/STFT losses are disabled."
        ),
    )
    parser.add_argument(
        "--doa-features",
        choices=("f_gcc", "f_only", "gcc_only"),
        default="f_gcc",
        help="Feature ablation used by the DoA head (architecture is unchanged)",
    )
    parser.add_argument(
        "--doa-stopgrad",
        action="store_true",
        help="Detach HTDemucs F features before the DoA branch",
    )
    parser.add_argument("--center-crop-audio", action="store_true", help="Center-crop training audio instead of random aligned crops")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker processes (default from config)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = Config()

    # Override from CLI
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.epochs is not None:
        cfg.train.num_epochs = args.epochs
    if args.lr is not None:
        cfg.train.learning_rate = args.lr
    if args.disable_doa:
        cfg.doa.enabled = False
        cfg.train.lambda_doa = 0.0
    if args.extraction_only:
        if args.disable_doa or args.localization_only:
            raise ValueError(
                "--extraction-only cannot be combined with --disable-doa or "
                "--localization-only"
            )
        cfg.doa.enabled = True
        cfg.train.lambda_doa = 0.0
    cfg.doa.feature_mode = args.doa_features
    cfg.doa.stopgrad_f = args.doa_stopgrad
    if args.disable_doa and (args.doa_features != "f_gcc" or args.doa_stopgrad):
        raise ValueError("DoA feature ablations cannot be combined with --disable-doa")
    if args.localization_only:
        if args.disable_doa or args.extraction_only:
            raise ValueError(
                "--localization-only cannot be combined with --disable-doa or "
                "--extraction-only"
            )
        cfg.doa.enabled = True
        cfg.train.lambda_si_snr = 0.0
        cfg.train.lambda_freq = 0.0

    device = torch.device(args.device)
    if device.type == "cuda":
        try:
            torch.cuda.device_count()
        except Exception:
            device = torch.device("cpu")
    print(f"[main] Using device: {device}")
    print(f"[main] DoA training: {'enabled' if cfg.doa.enabled else 'disabled'}")
    print(
        f"[main] DoA features: {cfg.doa.feature_mode}; "
        f"stopgrad_f={cfg.doa.stopgrad_f}"
    )
    print(f"[main] Random seed: {args.seed}")
    print(
        "[main] Loss weights: "
        f"lambda_si_snr={cfg.train.lambda_si_snr}, "
        f"lambda_freq={cfg.train.lambda_freq}, "
        f"lambda_doa={cfg.train.lambda_doa}"
    )

    # Data
    train_loader = build_dataloader(
        metadata_path=args.metadata,
        split=args.split,
        config=cfg,
        shuffle=True,
        center_crop_audio=args.center_crop_audio,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    val_metadata = args.val_metadata or args.metadata
    val_loader = build_dataloader(
        metadata_path=val_metadata,
        split=args.val_split,
        config=cfg,
        shuffle=False,
        center_crop_audio=True,
        num_workers=args.num_workers,
        seed=0,
    )

    print("[main] Dataset:")
    print(f"       train: {len(train_loader.dataset)} samples, {len(train_loader)} batches (bs={cfg.train.batch_size}, drop_last={train_loader.drop_last})")
    print(f"       val  : {len(val_loader.dataset)} samples, {len(val_loader)} batches (bs={cfg.train.batch_size})")
    print(f"       metadata train: {args.metadata}")
    print(f"       metadata val  : {val_metadata}")

    # Model / Loss / Optimizer
    model = LUSEELBinaural(cfg).to(device)
    print("[main] Model:")
    print(model)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"       total params : {n_params:,}")
    print(f"       trainable    : {n_trainable:,}")
    print(f"       config       : {cfg}")

    # Load pretrained visual encoder weights if provided
    loaded_lip = False
    loaded_face = False
    if args.pretrained_lipreading and os.path.isfile(args.pretrained_lipreading):
        loaded_lip = model.visual_encoder._load_pretrained_lipreading(args.pretrained_lipreading)
    if args.pretrained_facial and os.path.isfile(args.pretrained_facial):
        loaded_face = model.visual_encoder._load_pretrained_facial(args.pretrained_facial)
    print(f"[main] Pretrained weights: lipreading={loaded_lip}, facial={loaded_face}")
    print(f"       lipreading path: {args.pretrained_lipreading or '(none)'}")
    print(f"       facial path    : {args.pretrained_facial or '(none)'}")
    if loaded_lip and loaded_face and not args.finetune_visual:
        model.visual_encoder.freeze_backbones()
        print("[main] Frozen pretrained lipreading and identity backbones")

    criterion = LUSeeLLoss(
        lambda_si_snr=cfg.train.lambda_si_snr,
        lambda_freq=cfg.train.lambda_freq,
        lambda_doa=cfg.train.lambda_doa,
        doa_num_bins=cfg.doa.num_bins,
        doa_sigma=5.0,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
    )
    plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.train.lr_factor,
        patience=cfg.train.lr_patience,
    )

    start_epoch = 0
    best_val = float("inf")
    epochs_without_improvement = 0
    train_state = {"global_step": 0}
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            plateau_scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val = float(ckpt.get("best_val", float("inf")))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        train_state["global_step"] = int(ckpt.get("global_step", 0))
        print(f"Resumed from {args.resume} (epoch {start_epoch})")

    print(
        f"[main] Optimization: effective_batch={cfg.train.batch_size * args.grad_accum}, "
        f"warmup_steps={cfg.train.lr_warmup_steps}"
    )
    for epoch in range(start_epoch + 1, cfg.train.num_epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            log_every=args.log_every,
            grad_accum_steps=args.grad_accum,
            train_state=train_state,
            base_lr=cfg.train.learning_rate,
            warmup_steps=cfg.train.lr_warmup_steps,
        )
        val_metrics = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )
        print(
            f"[Epoch {epoch}] "
            f"train_loss={train_metrics['total_loss']:.4f} "
            f"val_loss={val_metrics['total_loss']:.4f} "
            f"val_si_snr={val_metrics['si_snr']:.4f}dB "
            f"val_si_snri={val_metrics['si_snri']:.4f}dB "
            f"val_freq={val_metrics['freq']:.4f} "
            f"val_doa={val_metrics['doa']:.4f} "
            f"val_doa_acc5={val_metrics['doa_acc']:.4f} "
            f"val_doa_mae={val_metrics['doa_mae']:.2f}deg"
        )

        improved = val_metrics["total_loss"] < best_val
        if improved:
            best_val = val_metrics["total_loss"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if train_state["global_step"] >= cfg.train.lr_warmup_steps:
            plateau_scheduler.step(val_metrics["total_loss"])

        checkpoint_extra = {
            "epoch": epoch,
            "global_step": train_state["global_step"],
            "best_val": best_val,
            "epochs_without_improvement": epochs_without_improvement,
            "scheduler": plateau_scheduler.state_dict(),
            "config": cfg,
        }
        save_checkpoint(
            model, optimizer, os.path.join(args.save_dir, "latest.pt"), **checkpoint_extra
        )
        if improved:
            # Model-only best checkpoint is enough for inference and saves ~2/3 space.
            save_checkpoint(
                model,
                None,
                os.path.join(args.save_dir, "best_model.pt"),
                epoch=epoch,
                best_val=best_val,
                config=cfg,
            )

        if epochs_without_improvement >= cfg.train.early_stop_patience:
            print(f"[main] Early stopping at epoch {epoch}")
            break


if __name__ == "__main__":
    main()
