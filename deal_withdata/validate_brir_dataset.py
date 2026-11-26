#!/usr/bin/env python3
"""Fast integrity check for a BRIR-v1 generated split."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--check-audio", type=int, default=200)
    args = parser.parse_args()
    root = args.dataset.resolve()
    payload = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    config, samples = payload["generation"], payload["samples"]
    if config["speaker_count"] != 2 or config["noise"] != "none":
        raise ValueError("unexpected BRIR-v1 protocol")
    counts, sector_errors, sir_errors = {}, [], []
    for sample in samples:
        gap_bin = tuple(sample["requested_angle_range_deg"])
        counts[gap_bin] = counts.get(gap_bin, 0) + 1
        if sample["target_sector"] == sample["interference_sector"]:
            sector_errors.append(sample["id"])
        if not gap_bin[0] <= sample["azimuth_diff"] <= gap_bin[1] or not -3.01 <= sample["sir_db"] <= 3.01:
            sir_errors.append(sample["id"])
    if sector_errors or sir_errors:
        raise ValueError({"same_sector": sector_errors[:10], "invalid_gap_or_sir": sir_errors[:10]})
    checked = samples[: min(args.check_audio, len(samples))]
    mixture_errors = []
    for sample in checked:
        mix, sr = sf.read(root / sample["mixture_file"], dtype="float32", always_2d=True)
        target, target_sr = sf.read(root / sample["anchor_file"], dtype="float32", always_2d=True)
        interference, interference_sr = sf.read(root / sample["interference_file"], dtype="float32", always_2d=True)
        if sr != 16000 or target_sr != 16000 or interference_sr != 16000 or mix.shape != (41600, 2) or target.shape != mix.shape or interference.shape != mix.shape:
            raise ValueError(f"bad audio shape/rate: {sample['id']}")
        with h5py.File(root / sample["anchor_mouth_roi"], "r") as handle:
            if handle["data"].shape[0] != 64:
                raise ValueError(f"bad mouth frame count: {sample['id']}")
        if not (root / sample["anchor_video"]).exists():
            raise FileNotFoundError(root / sample["anchor_video"])
        mixture_errors.append(rms(mix - target - interference) / rms(mix))
    print(json.dumps({
        "samples": len(samples), "audio_checked": len(checked),
        "angle_bin_counts": {f"{a:g}-{b:g}": n for (a, b), n in sorted(counts.items())},
        "max_relative_mix_error": max(mixture_errors, default=0.0),
        "mean_relative_mix_error": float(np.mean(mixture_errors)) if mixture_errors else 0.0,
        "hrtf_subjects": config["num_hrtf_subjects"],
    }, indent=2))


if __name__ == "__main__":
    main()
