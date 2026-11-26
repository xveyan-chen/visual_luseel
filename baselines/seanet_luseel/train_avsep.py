"""Train the official AV-SepFormer architecture on LuSeeL mixtures."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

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
from baselines.seanet_luseel.model_avsep import StereoIndependentAVSepFormer
from baselines.seanet_luseel.train import negative_si_snr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True); parser.add_argument("--split", default="train")
    parser.add_argument("--val-metadata", required=True); parser.add_argument("--val-split", default="val")
    parser.add_argument("--pretrained-lipreading", required=True); parser.add_argument("--save-dir", required=True)
    parser.add_argument("--epochs", type=int, default=120); parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8); parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--val-every", type=int, default=3); parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stop-patience", type=int, default=30)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument(
        "--amp", action="store_true",
        help="Enable mixed precision. Disabled by default for AV-SepFormer stability.",
    )
    return parser.parse_args()


def make_loader(path: str, split: str, args: argparse.Namespace, train: bool) -> DataLoader:
    ds = SEANetSpatialDataset(path, split=split, config=Config(), center_crop_audio=not train)
    kwargs = {"persistent_workers": True, "prefetch_factor": 2} if args.num_workers else {}
    return DataLoader(ds, batch_size=args.batch_size, shuffle=train, drop_last=train,
        num_workers=args.num_workers, pin_memory=True, worker_init_fn=_seed_worker,
        generator=torch.Generator().manual_seed(args.seed + int(not train)), **kwargs)


def build_lip_encoder(path: str, device: torch.device) -> VisualEncoder:
    cfg = Config().visual
    encoder = VisualEncoder(mouth_crop_size=cfg.mouth_crop_size, mouth_tcn_hidden=cfg.mouth_tcn_hidden,
        mouth_tcn_layers=cfg.mouth_tcn_layers, mouth_tcn_kernel=cfg.mouth_tcn_kernel,
        mouth_tcn_dropout=cfg.mouth_tcn_dropout, pretrained_lipreading=path).to(device)
    encoder.freeze_backbones(); encoder.eval()
    return encoder


@torch.inference_mode()
def validate(model, lip_encoder, loader, device):
    model.eval(); lip_encoder.eval(); out_scores, mix_scores = [], []
    for batch in loader:
        mixture = batch["mixture"].to(device, non_blocking=True)
        target = batch["binaural"].to(device, non_blocking=True)
        lips = lip_encoder.lip_encoder(batch["mouth_roi"].to(device, non_blocking=True))
        out_scores.append(_si_snr_per_sample(model(mixture, lips), target).cpu())
        mix_scores.append(_si_snr_per_sample(mixture, target).cpu())
    output, mixture = torch.cat(out_scores).mean().item(), torch.cat(mix_scores).mean().item()
    return {"si_snr": output, "si_snri": output - mixture}


def main() -> None:
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device, out_dir = torch.device("cuda"), Path(args.save_dir)
    # The visual frontend is frozen and input shapes are fixed (2.56 s clips),
    # so selecting the fastest cuDNN kernels is safe and improves throughput.
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "protocol.json", "w") as handle: json.dump(vars(args), handle, indent=2)
    train_loader, val_loader = make_loader(args.metadata,args.split,args,True), make_loader(args.val_metadata,args.val_split,args,False)
    lip_encoder, model = build_lip_encoder(args.pretrained_lipreading,device), StereoIndependentAVSepFormer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.val_every, gamma=0.97)
    scaler, best, stale, history = GradScaler(enabled=args.amp), -float("inf"), 0, []
    for epoch in range(1,args.epochs+1):
        model.train(); running = 0.0; optimizer.zero_grad(set_to_none=True)
        for step,batch in enumerate(train_loader,1):
            mix, target = batch["mixture"].to(device,non_blocking=True), batch["binaural"].to(device,non_blocking=True)
            with torch.no_grad(): lips = lip_encoder.lip_encoder(batch["mouth_roi"].to(device,non_blocking=True))
            with autocast(enabled=args.amp): raw_loss = negative_si_snr(model(mix,lips),target)
            if not torch.isfinite(raw_loss):
                raise FloatingPointError(
                    f"Non-finite AV-SepFormer loss at epoch={epoch}, step={step}; "
                    "aborting instead of continuing an invalid run."
                )
            scaler.scale(raw_loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            running += raw_loss.item()
            if step % 50 == 0 or step == len(train_loader): print(f"[Epoch {epoch}] step {step}/{len(train_loader)} loss={running/step:.4f}",flush=True)
        row={"epoch":epoch,"train_loss":running/len(train_loader),"lr":optimizer.param_groups[0]["lr"]}
        if epoch % args.val_every == 0:
            score=validate(model,lip_encoder,val_loader,device); row.update({f"val_{k}":v for k,v in score.items()})
            print(f"[Epoch {epoch}] val_si_snr={score['si_snr']:.3f} val_si_snri={score['si_snri']:.3f}",flush=True)
            if score["si_snri"]>best:
                best,stale=score["si_snri"],0; torch.save({"epoch":epoch,"model":model.state_dict(),"val":score},out_dir/"best_model.pt")
            else: stale += args.val_every
        history.append(row)
        with open(out_dir/"history.json","w") as handle: json.dump(history,handle,indent=2)
        with open(out_dir/"history.csv","w",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=sorted({k for r in history for k in r})); writer.writeheader(); writer.writerows(history)
        scheduler.step()
        if stale>=args.early_stop_patience: print(f"[main] Early stopping at epoch {epoch}",flush=True); break


if __name__ == "__main__": main()
