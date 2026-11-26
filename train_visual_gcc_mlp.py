"""Train the pure Visual/GCC MLP target-conditioned localization baselines."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from configs.config import Config
from dataset import build_dataloader, build_gcc_only_dataloader
from models.visual_gcc_mlp import VisualGCCMLP


def move(batch, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def circular_soft_kl(logits, target, sigma=5.0):
    bins = torch.arange(logits.shape[-1], device=logits.device, dtype=logits.dtype)[None]
    diff = torch.remainder(bins - target[:, None] + 180.0, 360.0) - 180.0
    q = torch.exp(-0.5 * (diff / sigma).square())
    q = q / q.sum(dim=-1, keepdim=True)
    return F.kl_div(F.log_softmax(logits, dim=-1), q, reduction="batchmean")


@torch.no_grad()
def metrics(logits, target):
    error = torch.remainder(logits.argmax(dim=-1).float() - target + 180.0, 360.0) - 180.0
    error = error.abs()
    return (error <= 5).sum().item(), error.sum().item(), target.numel()


def run_epoch(model, loader, optimizer, device, warmup_steps, state, log_every=100):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    total_error = 0.0
    for step, batch in enumerate(loader, 1):
        batch = move(batch, device)
        with torch.set_grad_enabled(training):
            logits = model(batch)["doa_pred"]
            loss = circular_soft_kl(logits, batch["doa_gt"])
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                state["step"] += 1
                scale = min(1.0, state["step"] / max(1, warmup_steps))
                for group in optimizer.param_groups:
                    group["lr"] = state["base_lr"] * scale
                optimizer.step()
        c, e, n = metrics(logits, batch["doa_gt"])
        total_loss += loss.item() * n
        correct += c
        total_error += e
        count += n
        if training and step % log_every == 0:
            print(f"step {step}/{len(loader)} loss={loss.item():.4f} acc5={c/n:.4f} mae={e/n:.2f} lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
    return {"doa_loss": total_loss / count, "doa_acc5": correct / count, "doa_mae": total_error / count}


def atomic_json(path, payload):
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(path + ".tmp", path)


def save_ckpt(path, model, optimizer, epoch, config, selection_metric, selection_value):
    payload = {"model": model.state_dict(), "epoch": epoch, "config": config,
               "selection_metric": selection_metric, "selection_value": selection_value}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--val-metadata", required=True)
    parser.add_argument("--mode", choices=sorted(VisualGCCMLP.MODES), required=True)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--pretrained-lipreading", default="")
    parser.add_argument("--pretrained-facial", default="")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--early-stop-patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    cfg = Config(); cfg.train.batch_size = args.batch_size; cfg.train.num_workers = args.num_workers
    loader_builder = build_gcc_only_dataloader if args.mode == "gcc_only" else build_dataloader
    train_loader = loader_builder(args.metadata, "train", cfg, shuffle=True, num_workers=args.num_workers, seed=args.seed)
    val_loader = loader_builder(args.val_metadata, "val", cfg, shuffle=False, center_crop_audio=True, num_workers=args.num_workers, seed=0)
    model = VisualGCCMLP(cfg, args.mode).to(device)
    if model.visual_encoder is not None:
        lip_ok = bool(args.pretrained_lipreading) and model.visual_encoder._load_pretrained_lipreading(args.pretrained_lipreading)
        face_ok = bool(args.pretrained_facial) and model.visual_encoder._load_pretrained_facial(args.pretrained_facial)
        if lip_ok and face_ok:
            model.visual_encoder.freeze_backbones()
        print(f"pretrained lip={lip_ok} face={face_ok}; frozen={lip_ok and face_ok}", flush=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    protocol = vars(args) | {
        "visual_encoder": "none" if args.mode == "gcc_only" else "frozen pretrained lipreading + identity",
        "objective": "circular_soft_kl_only",
        "selection": "val_doa_loss",
        "no_htdemucs": True,
        "dataset_io": "mixture+doa_only" if args.mode == "gcc_only" else "full_target_visual_sample",
    }
    atomic_json(os.path.join(args.save_dir, "protocol.json"), protocol)
    history, best_loss, wait = [], float("inf"), 0
    state = {"step": 0, "base_lr": args.lr}
    print(f"mode={args.mode} train={len(train_loader.dataset)} val={len(val_loader.dataset)} trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, train_loader, optimizer, device, args.warmup_steps, state)
        val = run_epoch(model, val_loader, None, device, args.warmup_steps, state)
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"], **{f"train_{k}":v for k,v in train.items()}, **{f"val_{k}":v for k,v in val.items()}}
        history.append(row)
        print(f"[Epoch {epoch}] train_doa={train['doa_loss']:.4f} train_acc5={train['doa_acc5']:.4f} train_mae={train['doa_mae']:.2f} val_doa={val['doa_loss']:.4f} val_acc5={val['doa_acc5']:.4f} val_mae={val['doa_mae']:.2f}", flush=True)
        with open(os.path.join(args.save_dir, "history.csv.tmp"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
        os.replace(os.path.join(args.save_dir, "history.csv.tmp"), os.path.join(args.save_dir, "history.csv"))
        atomic_json(os.path.join(args.save_dir, "history.json"), history)
        save_ckpt(os.path.join(args.save_dir, "latest.pt"), model, optimizer, epoch, cfg, "latest", val["doa_loss"])
        if val["doa_loss"] < best_loss:
            best_loss, wait = val["doa_loss"], 0
            save_ckpt(os.path.join(args.save_dir, "best_doa_loss_model.pt"), model, None, epoch, cfg, "val_doa_loss", best_loss)
        else:
            wait += 1
        summary = {"epochs_completed": epoch, "best_epoch": min(history, key=lambda r:r["val_doa_loss"])["epoch"], "best_val_doa_loss": best_loss, "last": row, "stop_reason": "running"}
        atomic_json(os.path.join(args.save_dir, "training_summary.json"), summary)
        if wait >= args.early_stop_patience:
            summary["stop_reason"] = "early_stopping"; atomic_json(os.path.join(args.save_dir, "training_summary.json"), summary); break

if __name__ == "__main__":
    main()
