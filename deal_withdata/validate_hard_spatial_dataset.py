#!/usr/bin/env python3
"""Validate 2/3-source datasets produced by spatial_mixer_hard.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf


def rms(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64)) + 1e-12))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()
    root = args.dataset.resolve()
    payload = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    config, samples = payload["generation"], payload["samples"]
    if args.max_samples is not None:
        samples = samples[:args.max_samples]
    mixture_errors, snr_errors, angle_errors = [], [], []
    angle_bins = [tuple(item) for item in config["angle_bins_deg"]]
    for sample in samples:
        mixture, rate = sf.read(root / sample["mixture_file"], dtype="float32", always_2d=True)
        anchor, anchor_rate = sf.read(root / sample["anchor_file"], dtype="float32", always_2d=True)
        interferences = [
            sf.read(root / path, dtype="float32", always_2d=True)[0]
            for path in sample["interference_files"]
        ]
        if rate != args.sample_rate or anchor_rate != args.sample_rate:
            raise ValueError(f"Unexpected sample rate in sample {sample['id']}")
        if mixture.shape[1] != 2 or mixture.shape != anchor.shape or any(item.shape != mixture.shape for item in interferences):
            raise ValueError(f"Invalid stereo shapes in sample {sample['id']}")
        interference_sum = np.sum(np.stack(interferences, axis=0), axis=0)
        mixture_errors.append(rms(mixture - anchor - interference_sum) / rms(mixture))
        snr = 20.0 * np.log10(rms(anchor) / rms(interference_sum))
        snr_errors.append(abs(snr - float(sample["snr_db"])))
        speakers = [sample["anchor_speaker"]] + [item["speaker"] for item in sample["interferences"]]
        if len(speakers) != len(set(speakers)):
            raise ValueError(f"Repeated speaker in sample {sample['id']}")
        nearest = float(sample["nearest_azimuth_diff"])
        requested = tuple(float(item) for item in sample["requested_angle_range_deg"])
        if requested not in angle_bins or not requested[0] <= nearest <= requested[1]:
            angle_errors.append(sample["id"])
        for key in ("anchor_video", "anchor_mouth_roi"):
            if not (root / sample[key]).exists():
                raise FileNotFoundError(root / sample[key])
        with h5py.File(root / sample["anchor_mouth_roi"], "r") as handle:
            data_key = "data" if "data" in handle else next(iter(handle.keys()))
            if handle[data_key].shape[0] < 64:
                raise ValueError(f"Too few mouth frames in sample {sample['id']}")
    if angle_errors:
        raise ValueError(f"Angle-bin mismatch in sample IDs: {angle_errors[:10]}")
    print(json.dumps({
        "samples_checked": len(samples),
        "num_sources": config["num_sources"],
        "max_relative_mixture_sum_error": max(mixture_errors, default=0.0),
        "mean_relative_mixture_sum_error": float(np.mean(mixture_errors)) if mixture_errors else 0.0,
        "max_snr_metadata_error_db": max(snr_errors, default=0.0),
        "mean_snr_metadata_error_db": float(np.mean(snr_errors)) if snr_errors else 0.0,
        "angle_bin_counts": {
            f"{low:g}-{high:g}": sum(tuple(sample["requested_angle_range_deg"]) == (low, high) for sample in samples)
            for low, high in angle_bins
        },
    }, indent=2))


if __name__ == "__main__":
    main()
