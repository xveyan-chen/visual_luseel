#!/usr/bin/env python3
"""Validate generated spatial-mixture metadata and audio invariants."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf


def rms(value):
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64)) + 1e-12))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()
    root = args.dataset.resolve()
    payload = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    samples = payload["samples"]
    if args.max_samples is not None:
        samples = samples[:args.max_samples]
    snr_errors = []
    mixture_errors = []
    for sample in samples:
        arrays = []
        for key in ("mixture_file", "anchor_file", "interference_file"):
            path = root / sample[key]
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
            if rate != args.sample_rate or audio.shape[1] != 2:
                raise ValueError(f"Invalid audio format: {path}, {audio.shape}, {rate}")
            arrays.append(audio)
        mixture, anchor, interference = arrays
        if not (mixture.shape == anchor.shape == interference.shape):
            raise ValueError(f"Shape mismatch in sample {sample['id']}")
        mixture_errors.append(rms(mixture - anchor - interference) / rms(mixture))
        actual_snr = 20.0 * np.log10(rms(anchor) / rms(interference))
        snr_errors.append(abs(actual_snr - float(sample["snr_db"])))
        if sample["anchor_speaker"] == sample["interference_speaker"]:
            raise ValueError(f"Same-speaker mixture in sample {sample['id']}")
        for key in ("anchor_video", "interference_video", "anchor_mouth_roi", "interference_mouth_roi"):
            if not (root / sample[key]).exists():
                raise FileNotFoundError(root / sample[key])
        for key in ("anchor_mouth_roi", "interference_mouth_roi"):
            with h5py.File(root / sample[key], "r") as handle:
                data_key = "data" if "data" in handle else next(iter(handle.keys()))
                if handle[data_key].shape[0] < 64:
                    raise ValueError(f"Too few mouth frames: {root / sample[key]}")
    print(json.dumps({
        "samples_checked": len(samples),
        "max_relative_mixture_sum_error": max(mixture_errors, default=0.0),
        "mean_relative_mixture_sum_error": float(np.mean(mixture_errors)),
        "max_snr_metadata_error_db": max(snr_errors, default=0.0),
        "mean_snr_metadata_error_db": float(np.mean(snr_errors)),
    }, indent=2))


if __name__ == "__main__":
    main()
