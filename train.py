"""
Trainer for LUSEEL visual-only binaural model.

Usage:
    python train.py --config configs/config.py --metadata datasets/metadata.json --split train
"""

import argparse
import csv
import json
import math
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
    return {
        key: (
            value.to(device, non_blocking=device.type == "cuda")
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value in batch.items()
    }


def _json_value(value):
    """Represent non-finite metrics as null in standards-compliant JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _clean_json(value):
    if isinstance(value, dict):
        return {key: _clean_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_json(item) for item in value]
    return _json_value(value)


def save_training_history(history, save_dir: str) -> None:
    """Persist machine-readable epoch metrics after every epoch."""
    os.makedirs(save_dir, exist_ok=True)
    clean = [{key: _json_value(value) for key, value in row.items()} for row in history]
    json_path = os.path.join(save_dir, "history.json")
    with open(json_path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(clean, handle, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(json_path + ".tmp", json_path)
    csv_path = os.path.join(save_dir, "history.csv")
    # A resumed run can load a history written before newly introduced
    # metrics (for example, DoA reliability).  Use the union rather than the
    # first historical row's schema so appending new metrics never aborts a
    # completed epoch while persisting its history.
    fieldnames = list(dict.fromkeys(key for row in clean for key in row))
    with open(csv_path + ".tmp", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(clean)
    os.replace(csv_path + ".tmp", csv_path)


def save_training_summary(history, save_dir: str, stop_reason: str) -> None:
    """Summarize convergence and train/validation generalization gaps."""
    if not history:
        return
    def _finite_number(value) -> bool:
        return isinstance(value, (int, float)) and math.isfinite(value)

    def _safe_sub(a, b):
        if _finite_number(a) and _finite_number(b):
            return a - b
        return None

    best = min(history, key=lambda row: row["val_total_loss"])
    finite_doa = [
        row for row in history
        if _finite_number(row.get("val_doa_acc5")) and _finite_number(row.get("val_doa_mae"))
    ]
    best_epochs = {
        "total_loss": best["epoch"],
        "separation_si_snri": max(history, key=lambda row: row["val_si_snri"])["epoch"],
        "doa_loss": min(finite_doa, key=lambda row: row["val_doa"])["epoch"]
        if finite_doa else None,
        "doa_acc5": max(finite_doa, key=lambda row: row["val_doa_acc5"])["epoch"]
        if finite_doa else None,
        "doa_mae": min(finite_doa, key=lambda row: row["val_doa_mae"])["epoch"]
        if finite_doa else None,
    }
    last = history[-1]
    summary = {
        "epochs_completed": len(history),
        "stop_reason": stop_reason,
        "best_epoch": best["epoch"],
        "best_epochs_by_metric": best_epochs,
        "best": best,
        "last": last,
        "generalization_gap_at_best": {
            "total_loss_val_minus_train": best["val_total_loss"] - best["train_total_loss"],
            "si_snr_train_minus_val_db": best["train_si_snr"] - best["val_si_snr"],
            "si_snri_train_minus_val_db": best["train_si_snri"] - best["val_si_snri"],
            "doa_acc5_train_minus_val": _safe_sub(
                best.get("train_doa_acc5"), best.get("val_doa_acc5")
            ),
            "doa_mae_val_minus_train_deg": _safe_sub(
                best.get("val_doa_mae"), best.get("train_doa_mae")
            ),
        },
    }
    clean = _clean_json(summary)
    path = os.path.join(save_dir, "training_summary.json")
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(clean, handle, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(path + ".tmp", path)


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
    total_reliability = 0.0
    total_si_snri = 0.0
    correct_doa = 0
    total_doa_samples = 0
    total_doa_abs_error = 0.0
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
        loss = criterion(
            est_wav, target_wav, doa_pred, doa_gt,
            spatial_template_loss=outputs.get("spatial_template_loss"),
            doa_reliability_logits=outputs.get("doa_reliability_logits"),
            doa_reliability_target=outputs.get("doa_reliability_target"),
        )
        total_si_snr += criterion.last_si_snr.item()
        total_freq += criterion.last_freq.item()
        total_doa += criterion.last_doa.item()
        total_reliability += criterion.last_reliability.item()
        with torch.no_grad():
            mix_si_snr = si_snr(batch["mixture"], target_wav)
            total_si_snri += criterion.last_si_snr.item() - mix_si_snr.item()
            if doa_pred is not None:
                pred_bin = doa_pred.argmax(dim=-1)
                angular_error = torch.remainder(
                    pred_bin.float() - doa_gt + 180.0, 360.0
                ) - 180.0
                angular_error = angular_error.abs()
                correct_doa += (angular_error <= 5.0).sum().item()
                total_doa_abs_error += angular_error.sum().item()
                total_doa_samples += doa_gt.numel()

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
                f"verify={criterion.last_reliability.item():.4f} "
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
        "reliability": total_reliability / n,
        "doa_acc": (
            correct_doa / total_doa_samples if total_doa_samples else float("nan")
        ),
        "doa_mae": (
            total_doa_abs_error / total_doa_samples
            if total_doa_samples else float("nan")
        ),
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
    total_reliability = 0.0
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
            spatial_template_loss=outputs.get("spatial_template_loss"),
            doa_reliability_logits=outputs.get("doa_reliability_logits"),
            doa_reliability_target=outputs.get("doa_reliability_target"),
        )
        total_loss += loss.item()
        total_si_snr += criterion.last_si_snr.item()
        total_freq += criterion.last_freq.item()
        total_doa += criterion.last_doa.item()
        total_reliability += criterion.last_reliability.item()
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
        "reliability": total_reliability / n,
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
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Override optimizer-step warmup length",
    )
    parser.add_argument("--lr-patience", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help=(
            "Initialize model weights from a model checkpoint without restoring "
            "optimizer/epoch state (useful when adding a new feedback adapter)"
        ),
    )
    parser.add_argument("--pretrained-lipreading", type=str, default="", help="Path to pretrained lipreading weights")
    parser.add_argument("--pretrained-facial", type=str, default="", help="Path to pretrained facial/identity weights")
    parser.add_argument(
        "--finetune-visual",
        action="store_true",
        help="Fine-tune VisualVoice backbones instead of freezing pretrained features",
    )
    parser.add_argument(
        "--lip-only",
        action="store_true",
        help="Remove the identity-face branch; condition the model on target mouth ROI only",
    )
    parser.add_argument(
        "--face-only",
        action="store_true",
        help=(
            "Remove the lipreading branch entirely; condition the model on the "
            "target identity face only, repeated across the synchronized visual timeline"
        ),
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
    parser.add_argument(
        "--doa-feedback",
        choices=("none", "gt", "wrong", "predicted"),
        default="none",
        help="DoA posterior source used to condition the HTDemucs decoder input",
    )
    parser.add_argument(
        "--feedback-detach-predicted",
        action="store_true",
        help="Detach predicted DoA posterior before the feedback adapter",
    )
    parser.add_argument(
        "--spatial-refiner",
        choices=("none", "gt", "wrong", "predicted"),
        default="none",
        help="Posterior source for IPD/ILD-guided time-frequency spatial refinement",
    )
    parser.add_argument(
        "--lambda-spatial-template",
        type=float,
        default=None,
        help="Weight of clean-target IPD/ILD template supervision",
    )
    parser.add_argument(
        "--spatial-refiner-only",
        action="store_true",
        help=(
            "Freeze the initialized separator and DoA head; optimize only the "
            "new posterior-guided spatial refiner for a controlled Oracle test"
        ),
    )
    parser.add_argument(
        "--decoder-spatial-adapter",
        choices=("none", "uniform", "gt", "wrong", "predicted"),
        default="none",
        help="DoA posterior source for spatial modulation at the HTDemucs decoder input; uniform is a no-direction capacity control",
    )
    parser.add_argument(
        "--decoder-spatial-only",
        action="store_true",
        help="Freeze the initialized model and optimize only the decoder-input spatial adapter",
    )
    parser.add_argument(
        "--decoder-spatial-confidence-gating",
        action="store_true",
        help=(
            "Gate predicted decoder spatial modulation by detached posterior "
            "confidence; diffuse DoA posteriors leave the extractor near identity"
        ),
    )
    parser.add_argument(
        "--decoder-spatial-reliability-gating",
        action="store_true",
        help=(
            "Use a supervised DoA self-verification head (target-aware F + GCC + posterior) "
            "to gate predicted decoder spatial modulation"
        ),
    )
    parser.add_argument(
        "--decoder-tail-finetune",
        action="store_true",
        help=(
            "Freeze the encoder/Transformer and fine-tune only the last HTDemucs "
            "frequency/time decoder blocks, DoA head, and any active decoder spatial adapter"
        ),
    )
    parser.add_argument(
        "--decoder-tail-blocks",
        type=int,
        default=2,
        help="Number of trailing HTDemucs frequency/time decoder blocks to unfreeze",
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
    if args.lip_only and args.face_only:
        raise ValueError("--lip-only and --face-only are mutually exclusive")
    if args.lip_only:
        cfg.visual.use_identity = False
    if args.face_only:
        cfg.visual.use_lip = False

    # Override from CLI
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.epochs is not None:
        cfg.train.num_epochs = args.epochs
    if args.lr is not None:
        cfg.train.learning_rate = args.lr
    if args.warmup_steps is not None:
        cfg.train.lr_warmup_steps = args.warmup_steps
    if args.lr_patience is not None:
        cfg.train.lr_patience = args.lr_patience
    if args.early_stop_patience is not None:
        cfg.train.early_stop_patience = args.early_stop_patience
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
    cfg.doa.feedback_mode = args.doa_feedback
    cfg.doa.feedback_detach_predicted = args.feedback_detach_predicted
    cfg.doa.spatial_refiner_mode = args.spatial_refiner
    cfg.doa.decoder_spatial_mode = args.decoder_spatial_adapter
    cfg.doa.decoder_spatial_confidence_gating = args.decoder_spatial_confidence_gating
    cfg.doa.decoder_spatial_reliability_gating = args.decoder_spatial_reliability_gating
    if args.lambda_spatial_template is not None:
        cfg.train.lambda_spatial_template = args.lambda_spatial_template
    if args.disable_doa and (args.doa_features != "f_gcc" or args.doa_stopgrad):
        raise ValueError("DoA feature ablations cannot be combined with --disable-doa")
    if args.disable_doa and args.doa_feedback != "none":
        raise ValueError("DoA feedback cannot be combined with --disable-doa")
    if args.disable_doa and args.spatial_refiner != "none":
        raise ValueError("Spatial refinement cannot be combined with --disable-doa")
    if args.disable_doa and args.decoder_spatial_adapter != "none":
        raise ValueError("Decoder spatial adaptation cannot be combined with --disable-doa")
    if args.decoder_spatial_confidence_gating and args.decoder_spatial_adapter != "predicted":
        raise ValueError(
            "--decoder-spatial-confidence-gating requires --decoder-spatial-adapter predicted"
        )
    if args.decoder_spatial_reliability_gating and args.decoder_spatial_adapter != "predicted":
        raise ValueError(
            "--decoder-spatial-reliability-gating requires --decoder-spatial-adapter predicted"
        )
    if args.decoder_spatial_confidence_gating and args.decoder_spatial_reliability_gating:
        raise ValueError("Use either entropy confidence or self-verification gating, not both")
    if args.doa_feedback != "none" and args.spatial_refiner != "none":
        raise ValueError(
            "Use one feedback mechanism per run: --doa-feedback or --spatial-refiner"
        )
    active_feedback = sum(mode != "none" for mode in (
        args.doa_feedback, args.spatial_refiner, args.decoder_spatial_adapter
    ))
    if active_feedback > 1:
        raise ValueError("Use one feedback mechanism per run")
    if args.spatial_refiner_only and args.spatial_refiner == "none":
        raise ValueError("--spatial-refiner-only requires --spatial-refiner")
    if args.decoder_spatial_only and args.decoder_spatial_adapter == "none":
        raise ValueError("--decoder-spatial-only requires --decoder-spatial-adapter")
    if args.decoder_tail_finetune and args.decoder_tail_blocks < 1:
        raise ValueError("--decoder-tail-blocks must be positive")
    if args.decoder_tail_finetune and (args.spatial_refiner_only or args.decoder_spatial_only):
        raise ValueError("--decoder-tail-finetune cannot be combined with an adapter-only mode")
    if args.feedback_detach_predicted and args.doa_feedback != "predicted":
        raise ValueError(
            "--feedback-detach-predicted requires --doa-feedback predicted"
        )
    if args.resume and args.init_checkpoint:
        raise ValueError("Use either --resume or --init-checkpoint, not both")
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
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    visual_mode = "lip-only" if args.lip_only else ("face-only" if args.face_only else "lip + identity face")
    print(f"[main] Visual conditioning: {visual_mode}")
    print(f"[main] DoA training: {'enabled' if cfg.doa.enabled else 'disabled'}")
    print(
        f"[main] DoA features: {cfg.doa.feature_mode}; "
        f"stopgrad_f={cfg.doa.stopgrad_f}"
    )
    print(
        f"[main] DoA feedback: mode={cfg.doa.feedback_mode}; "
        f"detach_predicted={cfg.doa.feedback_detach_predicted}"
    )
    print(f"[main] Spatial refiner: mode={cfg.doa.spatial_refiner_mode}")
    print(f"[main] Decoder spatial adapter: mode={cfg.doa.decoder_spatial_mode}")
    print(f"[main] Random seed: {args.seed}")
    print(
        "[main] Loss weights: "
        f"lambda_si_snr={cfg.train.lambda_si_snr}, "
        f"lambda_freq={cfg.train.lambda_freq}, "
        f"lambda_doa={cfg.train.lambda_doa}, "
        f"lambda_spatial_template={cfg.train.lambda_spatial_template}"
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

    if args.init_checkpoint:
        if not os.path.isfile(args.init_checkpoint):
            raise FileNotFoundError(args.init_checkpoint)
        init_state = torch.load(args.init_checkpoint, map_location="cpu")
        state_dict = init_state.get("model", init_state)
        incompatible = model.load_state_dict(state_dict, strict=False)
        allowed_missing_prefixes = (
            "doa_feedback_adapter.",
            "spatial_refiner.",
            "decoder_spatial_adapter.",
        )
        unexpected_missing = [
            key for key in incompatible.missing_keys
            if not key.startswith(allowed_missing_prefixes)
        ]
        if unexpected_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                "Initialization checkpoint is incompatible: "
                f"missing={unexpected_missing}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        print(
            f"[main] Initialized model from {args.init_checkpoint}; "
            f"new keys={incompatible.missing_keys}"
        )

    # Load pretrained visual encoder weights if provided
    loaded_lip = False
    loaded_face = False
    if not args.face_only and args.pretrained_lipreading and os.path.isfile(args.pretrained_lipreading):
        loaded_lip = model.visual_encoder._load_pretrained_lipreading(args.pretrained_lipreading)
    if not args.lip_only and args.pretrained_facial and os.path.isfile(args.pretrained_facial):
        loaded_face = model.visual_encoder._load_pretrained_facial(args.pretrained_facial)
    print(f"[main] Pretrained weights: lipreading={loaded_lip}, facial={loaded_face}")
    print(f"       lipreading path: {args.pretrained_lipreading or '(none)'}")
    print(f"       facial path    : {args.pretrained_facial or '(none)'}")
    if (loaded_lip or loaded_face) and not args.finetune_visual:
        model.visual_encoder.freeze_backbones()
        print("[main] Frozen loaded pretrained visual backbone(s)")
    if args.spatial_refiner_only:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.spatial_refiner.parameters():
            parameter.requires_grad = True
        frozen_trainable = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        print(
            "[main] Frozen all initialized modules; training Spatial Refiner only "
            f"({frozen_trainable:,} trainable parameters)"
        )
    if args.decoder_spatial_only:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.decoder_spatial_adapter.parameters():
            parameter.requires_grad = True
        frozen_trainable = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        print(
            "[main] Frozen all initialized modules; training Decoder Spatial Adapter only "
            f"({frozen_trainable:,} trainable parameters)"
        )
    if args.decoder_tail_finetune:
        if model.backend != "htdemucs":
            raise ValueError("--decoder-tail-finetune is currently implemented for HTDemucs only")
        for parameter in model.parameters():
            parameter.requires_grad = False
        htdemucs = model.htdemucs.model
        for block in list(htdemucs.decoder)[-args.decoder_tail_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for block in list(htdemucs.tdecoder)[-args.decoder_tail_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        if model.doa_enabled:
            for parameter in model.doa_module.parameters():
                parameter.requires_grad = True
        if hasattr(model, "decoder_spatial_adapter"):
            for parameter in model.decoder_spatial_adapter.parameters():
                parameter.requires_grad = True
        frozen_trainable = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        print(
            "[main] Fine-tuning HTDemucs decoder tail "
            f"(last {args.decoder_tail_blocks} F/T blocks), DoA head, and active decoder adapter "
            f"({frozen_trainable:,} trainable parameters)"
        )

    criterion = LUSeeLLoss(
        lambda_si_snr=cfg.train.lambda_si_snr,
        lambda_freq=cfg.train.lambda_freq,
        lambda_doa=cfg.train.lambda_doa,
        lambda_spatial_template=cfg.train.lambda_spatial_template,
        lambda_doa_reliability=cfg.train.lambda_doa_reliability,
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
    best_val_si_snri = float("-inf")
    best_val_doa_loss = float("inf")
    best_val_doa_acc = float("-inf")
    best_val_doa_mae = float("inf")
    epochs_without_improvement = 0
    train_state = {"global_step": 0}
    history = []
    history_path = os.path.join(args.save_dir, "history.json")
    if os.path.isfile(history_path):
        with open(history_path, "r", encoding="utf-8") as handle:
            history = json.load(handle)
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            plateau_scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val = float(ckpt.get("best_val", float("inf")))
        best_val_si_snri = float(ckpt.get("best_val_si_snri", float("-inf")))
        best_val_doa_loss = float(ckpt.get("best_val_doa_loss", float("inf")))
        best_val_doa_acc = float(ckpt.get("best_val_doa_acc", float("-inf")))
        best_val_doa_mae = float(ckpt.get("best_val_doa_mae", float("inf")))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        train_state["global_step"] = int(ckpt.get("global_step", 0))
        print(f"Resumed from {args.resume} (epoch {start_epoch})")

    print(
        f"[main] Optimization: effective_batch={cfg.train.batch_size * args.grad_accum}, "
        f"warmup_steps={cfg.train.lr_warmup_steps}"
    )
    stop_reason = "max_epochs"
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
            f"train_si_snr={train_metrics['si_snr']:.4f}dB "
            f"train_si_snri={train_metrics['si_snri']:.4f}dB "
            f"train_freq={train_metrics['freq']:.4f} "
            f"train_doa={train_metrics['doa']:.4f} "
            f"train_verify={train_metrics['reliability']:.4f} "
            f"train_doa_acc5={train_metrics['doa_acc']:.4f} "
            f"train_doa_mae={train_metrics['doa_mae']:.2f}deg "
            f"val_loss={val_metrics['total_loss']:.4f} "
            f"val_si_snr={val_metrics['si_snr']:.4f}dB "
            f"val_si_snri={val_metrics['si_snri']:.4f}dB "
            f"val_freq={val_metrics['freq']:.4f} "
            f"val_doa={val_metrics['doa']:.4f} "
            f"val_verify={val_metrics['reliability']:.4f} "
            f"val_doa_acc5={val_metrics['doa_acc']:.4f} "
            f"val_doa_mae={val_metrics['doa_mae']:.2f}deg"
        )

        improved = val_metrics["total_loss"] < best_val
        if improved:
            best_val = val_metrics["total_loss"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        improved_separation = val_metrics["si_snri"] > best_val_si_snri
        improved_doa_loss = (
            math.isfinite(val_metrics["doa"]) and val_metrics["doa"] < best_val_doa_loss
        )
        improved_doa_acc = (
            math.isfinite(val_metrics["doa_acc"])
            and val_metrics["doa_acc"] > best_val_doa_acc
        )
        improved_doa_mae = (
            math.isfinite(val_metrics["doa_mae"])
            and val_metrics["doa_mae"] < best_val_doa_mae
        )
        if improved_separation:
            best_val_si_snri = val_metrics["si_snri"]
        if improved_doa_loss:
            best_val_doa_loss = val_metrics["doa"]
        if improved_doa_acc:
            best_val_doa_acc = val_metrics["doa_acc"]
        if improved_doa_mae:
            best_val_doa_mae = val_metrics["doa_mae"]

        if train_state["global_step"] >= cfg.train.lr_warmup_steps:
            plateau_scheduler.step(val_metrics["total_loss"])

        history.append({
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_total_loss": train_metrics["total_loss"],
            "train_si_snr": train_metrics["si_snr"],
            "train_si_snri": train_metrics["si_snri"],
            "train_freq": train_metrics["freq"],
            "train_doa": train_metrics["doa"],
            "train_reliability": train_metrics["reliability"],
            "train_doa_acc5": train_metrics["doa_acc"],
            "train_doa_mae": train_metrics["doa_mae"],
            "val_total_loss": val_metrics["total_loss"],
            "val_si_snr": val_metrics["si_snr"],
            "val_si_snri": val_metrics["si_snri"],
            "val_freq": val_metrics["freq"],
            "val_doa": val_metrics["doa"],
            "val_reliability": val_metrics["reliability"],
            "val_doa_acc5": val_metrics["doa_acc"],
            "val_doa_mae": val_metrics["doa_mae"],
        })
        save_training_history(history, args.save_dir)
        save_training_summary(history, args.save_dir, stop_reason)

        checkpoint_extra = {
            "epoch": epoch,
            "global_step": train_state["global_step"],
            "best_val": best_val,
            "best_val_si_snri": best_val_si_snri,
            "best_val_doa_loss": best_val_doa_loss,
            "best_val_doa_acc": best_val_doa_acc,
            "best_val_doa_mae": best_val_doa_mae,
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
            save_checkpoint(
                model, None, os.path.join(args.save_dir, "best_total_model.pt"),
                epoch=epoch, selection_metric="val_total_loss",
                selection_value=val_metrics["total_loss"], config=cfg,
            )
        metric_checkpoints = (
            (improved_separation, "best_separation_model.pt", "val_si_snri", val_metrics["si_snri"]),
            (improved_doa_loss, "best_doa_loss_model.pt", "val_doa_loss", val_metrics["doa"]),
            (improved_doa_acc, "best_doa_acc_model.pt", "val_doa_acc5", val_metrics["doa_acc"]),
            (improved_doa_mae, "best_doa_mae_model.pt", "val_doa_mae", val_metrics["doa_mae"]),
        )
        for should_save, filename, metric_name, metric_value in metric_checkpoints:
            if should_save:
                save_checkpoint(
                    model, None, os.path.join(args.save_dir, filename),
                    epoch=epoch, selection_metric=metric_name,
                    selection_value=metric_value, config=cfg,
                )

        if epochs_without_improvement >= cfg.train.early_stop_patience:
            stop_reason = "early_stopping"
            save_training_summary(history, args.save_dir, stop_reason)
            print(f"[main] Early stopping at epoch {epoch}")
            break


if __name__ == "__main__":
    main()
