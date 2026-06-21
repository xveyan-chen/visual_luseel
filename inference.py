"""
Inference for LUSEEL visual-only binaural model.

Supports two modes:
    1) Reconstruction mode: given a sample, produce separated binaural waveform + DoA.
    2) Batch mode: run over a metadata JSON and write outputs to disk.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import soundfile as sf
from torch.utils.data import DataLoader

from configs.config import Config
from dataset import LUSEELDataset, build_dataloader
from models.luseel_binaural import LUSEELBinaural


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def inference_on_batch(model: LUSEELBinaural, batch: Dict, device: torch.device) -> Dict:
    model.eval()
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    with torch.no_grad():
        outputs = model(batch)
    result = {
        "est_wav": _to_numpy(outputs["est_wav"]),         # [B, 2, T]
        "doa_pred": _to_numpy(outputs["doa_pred"]),        # [B, 360]
        "visual": _to_numpy(outputs["visual"]),            # [B, 640, T_v]
    }
    if "mask" in outputs:
        result["mask"] = _to_numpy(outputs["mask"])
    return result


def save_outputs(outputs: Dict, out_dir: str, prefix: str = "sample"):
    os.makedirs(out_dir, exist_ok=True)
    for idx in range(outputs["est_wav"].shape[0]):
        wav = outputs["est_wav"][idx].T  # [2, T] -> [T, 2]
        sf.write(
            os.path.join(out_dir, f"{prefix}_{idx:04d}_binaural.wav"),
            wav,
            samplerate=16000,
        )
        doa = outputs["doa_pred"][idx]
        np.save(os.path.join(out_dir, f"{prefix}_{idx:04d}_doa.npy"), doa)


def run_batch_inference(
    model: LUSEELBinaural,
    dataloader: DataLoader,
    device: torch.device,
    out_dir: str,
):
    idx = 0
    for batch in dataloader:
        outputs = inference_on_batch(model, batch, device)
        save_outputs(outputs, out_dir, prefix=f"sample_{idx:06d}")
        idx += 1


def main():
    parser = argparse.ArgumentParser(description="LUSEEL Inference")
    parser.add_argument("--metadata", type=str, default=None, help="Metadata JSON for batch inference")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="inference_outputs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt.get("config", Config())
    model = LUSEELBinaural(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    if args.metadata:
        dataloader = build_dataloader(
            metadata_path=args.metadata,
            split=args.split,
            config=cfg,
            batch_size=args.batch_size,
            shuffle=False,
            center_crop_audio=True,
        )
        run_batch_inference(model, dataloader, device, args.out_dir)
    else:
        print("No --metadata provided; nothing to run.")


if __name__ == "__main__":
    main()
