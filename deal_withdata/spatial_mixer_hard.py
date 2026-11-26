#!/usr/bin/env python3
"""Generate deterministic hard binaural target-extraction mixtures.

Unlike ``spatial_mixer.py``, this generator supports balanced angular/SNR
strata and either two or three sources.  It keeps the LUSEEL target-facing
metadata contract (mixture, anchor, anchor_video, anchor_mouth_roi,
anchor_azimuth) while retaining complete interference provenance for analysis.

The generator is deliberately separate from the v2 generator: existing v2
data and its reproducibility contract must never be changed by hard-set work.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from spatial_mixer import (
    SCHEMA_VERSION,
    atomic_json,
    build_inventory,
    circular_difference,
    link_or_copy,
    load_hrirs,
    pad_to,
    read_mono,
    render_binaural,
    rms,
    valid_source,
)


def parse_ranges(value: str, name: str) -> list[tuple[float, float]]:
    ranges = []
    for token in value.split(","):
        try:
            lower, upper = (float(item) for item in token.strip().split(":"))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"{name} must look like '5:15,15:30', got {value!r}"
            ) from exc
        if (name == "angle" and lower < 0) or upper <= lower:
            raise argparse.ArgumentTypeError(f"Invalid {name} range {token!r}")
        ranges.append((lower, upper))
    if not ranges:
        raise argparse.ArgumentTypeError(f"No {name} ranges supplied")
    return ranges


def choose_items(rng, inventory, count: int, min_samples: int, min_frames: int, attempts: int):
    for _ in range(attempts):
        candidates = rng.sample(inventory, count)
        if len({item["speaker"] for item in candidates}) != count:
            continue
        if all(valid_source(item, min_samples, min_frames) for item in candidates):
            return candidates
    raise RuntimeError(f"Could not select {count} valid distinct-speaker sources")


def choose_hrirs(
    rng,
    selected: np.ndarray,
    positions: np.ndarray,
    nearest_range: tuple[float, float],
    num_sources: int,
    far_min_angle: float,
    attempts: int,
):
    """Choose target, nearest interferer, and optional far interferer HRIRs."""
    lower, upper = nearest_range
    indices = [int(item) for item in selected]
    for _ in range(attempts):
        target = rng.choice(indices)
        target_azimuth = float(positions[target, 0] % 360.0)
        near_candidates = [
            index for index in indices
            if index != target
            and lower <= circular_difference(target_azimuth, float(positions[index, 0] % 360.0)) <= upper
        ]
        if not near_candidates:
            continue
        near = rng.choice(near_candidates)
        result = [target, near]
        if num_sources == 3:
            far_candidates = [
                index for index in indices
                if index not in result
                and circular_difference(target_azimuth, float(positions[index, 0] % 360.0)) >= far_min_angle
            ]
            if not far_candidates:
                continue
            result.append(rng.choice(far_candidates))
        diffs = [
            circular_difference(target_azimuth, float(positions[index, 0] % 360.0))
            for index in result[1:]
        ]
        return result, diffs
    raise RuntimeError(
        f"Could not sample {num_sources}-source HRIR geometry in nearest range {nearest_range}"
    )


def mix_sources(anchor: np.ndarray, interferences: list[np.ndarray], requested_snr: float):
    length = max([len(anchor)] + [len(item) for item in interferences])
    anchor = pad_to(anchor, length)
    interferences = [pad_to(item, length) for item in interferences]
    interference_sum = np.sum(np.stack(interferences, axis=0), axis=0)
    scale = rms(anchor) / (rms(interference_sum) * 10.0 ** (requested_snr / 20.0))
    interferences = [item * scale for item in interferences]
    interference_sum = np.sum(np.stack(interferences, axis=0), axis=0)
    mixture = anchor + interference_sum
    peak = float(np.max(np.abs(mixture)))
    common_gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0
    anchor *= common_gain
    interferences = [item * common_gain for item in interferences]
    interference_sum *= common_gain
    mixture *= common_gain
    actual_snr = 20.0 * math.log10(rms(anchor) / rms(interference_sum))
    return anchor, interferences, mixture, actual_snr, common_gain


def prepare_directories(output: Path, num_sources: int):
    names = {"mixture", "anchor", "anchor_video", "anchor_mouth_roi"}
    for source_index in range(num_sources - 1):
        suffix = "" if source_index == 0 else f"_{source_index}"
        names.update({f"interference{suffix}", f"interference{suffix}_video", f"interference{suffix}_mouth_roi"})
    for name in names:
        (output / name).mkdir(parents=True, exist_ok=True)


def relative_paths(tag: str, num_sources: int):
    paths = {
        "mixture": Path("mixture") / f"mixture_{tag}.wav",
        "anchor": Path("anchor") / f"anchor_{tag}.wav",
        "anchor_video": Path("anchor_video") / f"anchor_{tag}.mp4",
        "anchor_mouth": Path("anchor_mouth_roi") / f"anchor_{tag}.h5",
    }
    for source_index in range(num_sources - 1):
        suffix = "" if source_index == 0 else f"_{source_index}"
        paths[f"interference_{source_index}"] = Path(f"interference{suffix}") / f"interference{suffix}_{tag}.wav"
        paths[f"interference_{source_index}_video"] = Path(f"interference{suffix}_video") / f"interference{suffix}_{tag}.mp4"
        paths[f"interference_{source_index}_mouth"] = Path(f"interference{suffix}_mouth_roi") / f"interference{suffix}_{tag}.h5"
    return paths


def make_sample(index, args, inventory, positions, hrirs, selected):
    rng = random.Random(args.seed + index * 1_000_003)
    angle_bin_index = index % len(args.angle_bins)
    snr_bin_index = (index // len(args.angle_bins)) % len(args.snr_bins)
    angle_range = args.angle_bins[angle_bin_index]
    snr_range = args.snr_bins[snr_bin_index]
    min_samples = int(args.sample_rate * args.min_duration)
    items = choose_items(
        rng, inventory, args.num_sources, min_samples, args.min_frames, args.max_source_attempts
    )
    hrir_indices, angle_diffs = choose_hrirs(
        rng, selected, positions, angle_range, args.num_sources,
        args.far_min_angle, args.max_geometry_attempts,
    )
    requested_snr = rng.uniform(*snr_range)
    rendered = [
        render_binaural(read_mono(item["audio"], args.sample_rate), hrirs[hrir_index])
        for item, hrir_index in zip(items, hrir_indices)
    ]
    anchor, interferences, mixture, actual_snr, common_gain = mix_sources(
        rendered[0], rendered[1:], requested_snr
    )
    tag = f"{index:05d}"
    paths = relative_paths(tag, args.num_sources)
    sf.write(args.output / paths["anchor"], anchor, args.sample_rate, subtype="PCM_16")
    sf.write(args.output / paths["mixture"], mixture, args.sample_rate, subtype="PCM_16")
    link_or_copy(items[0]["video"], args.output / paths["anchor_video"], args.asset_mode)
    link_or_copy(items[0]["mouth"], args.output / paths["anchor_mouth"], args.asset_mode)

    interference_metadata = []
    for source_index, (item, hrir_index, waveform, angle_diff) in enumerate(
        zip(items[1:], hrir_indices[1:], interferences, angle_diffs)
    ):
        audio_key = f"interference_{source_index}"
        video_key = f"interference_{source_index}_video"
        mouth_key = f"interference_{source_index}_mouth"
        sf.write(args.output / paths[audio_key], waveform, args.sample_rate, subtype="PCM_16")
        link_or_copy(item["video"], args.output / paths[video_key], args.asset_mode)
        link_or_copy(item["mouth"], args.output / paths[mouth_key], args.asset_mode)
        interference_metadata.append({
            "source_index": source_index,
            "file": str(paths[audio_key]),
            "speaker": item["speaker"],
            "video_id": item["video_id"],
            "audio": str(item["audio"].resolve()),
            "video": str(paths[video_key]),
            "mouth_roi": str(paths[mouth_key]),
            "azimuth": round(float(positions[hrir_index, 0] % 360.0), 2),
            "elevation": round(float(positions[hrir_index, 1]), 2),
            "hrir_index": hrir_index,
            "azimuth_diff_to_anchor": round(angle_diff, 2),
        })

    first_interference = interference_metadata[0]
    return {
        "id": index,
        "mixture_file": str(paths["mixture"]),
        "anchor_file": str(paths["anchor"]),
        "interference_file": first_interference["file"],
        "interference_files": [item["file"] for item in interference_metadata],
        "num_sources": args.num_sources,
        "anchor_speaker": items[0]["speaker"],
        "anchor_video_id": items[0]["video_id"],
        "anchor_audio": str(items[0]["audio"].resolve()),
        "anchor_video": str(paths["anchor_video"]),
        "anchor_mouth_roi": str(paths["anchor_mouth"]),
        "anchor_azimuth": round(float(positions[hrir_indices[0], 0] % 360.0), 2),
        "anchor_elevation": round(float(positions[hrir_indices[0], 1]), 2),
        "anchor_hrir_index": hrir_indices[0],
        "interference_speaker": first_interference["speaker"],
        "interference_video_id": first_interference["video_id"],
        "interference_audio": first_interference["audio"],
        "interference_video": first_interference["video"],
        "interference_mouth_roi": first_interference["mouth_roi"],
        "interference_azimuth": first_interference["azimuth"],
        "interference_elevation": first_interference["elevation"],
        "interference_hrir_index": first_interference["hrir_index"],
        "interferences": interference_metadata,
        "azimuth_diff": round(min(angle_diffs), 2),
        "nearest_azimuth_diff": round(min(angle_diffs), 2),
        "requested_angle_range_deg": list(angle_range),
        "snr_db": round(actual_snr, 2),
        "requested_snr_db": round(requested_snr, 2),
        "requested_snr_range_db": list(snr_range),
        "common_gain": common_gain,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--mouth-roi", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num", type=int, required=True)
    parser.add_argument("--num-sources", type=int, choices=(2, 3), required=True)
    parser.add_argument("--angle-bins", type=lambda x: parse_ranges(x, "angle"), default="5:15,15:30,30:60,60:180")
    parser.add_argument("--snr-bins", type=lambda x: parse_ranges(x, "SNR"), default="-8:-5,-5:0,0:5")
    parser.add_argument("--far-min-angle", type=float, default=60.0)
    parser.add_argument("--sofa", type=Path, default=Path(__file__).with_name("subject_003.sofa"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--spatial-mode", choices=("horizontal", "all"), default="horizontal")
    parser.add_argument("--elevation-tolerance", type=float, default=1.0)
    parser.add_argument("--min-duration", type=float, default=2.56)
    parser.add_argument("--min-frames", type=int, default=64)
    parser.add_argument("--asset-mode", choices=("copy", "hardlink", "symlink"), default="symlink")
    parser.add_argument("--max-source-attempts", type=int, default=1000)
    parser.add_argument("--max-geometry-attempts", type=int, default=1000)
    parser.add_argument("--speaker-list", type=Path, default=None)
    parser.add_argument("--flush-every", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    for name in ("audio", "video", "mouth_roi", "output", "sofa"):
        setattr(args, name, getattr(args, name).resolve())
    prepare_directories(args.output, args.num_sources)
    inventory = build_inventory(args.audio, args.video, args.mouth_roi)
    if args.speaker_list:
        args.speaker_list = args.speaker_list.resolve()
        allowed = {line.strip() for line in args.speaker_list.read_text().splitlines() if line.strip()}
        inventory = [item for item in inventory if item["speaker"] in allowed]
    if len({item["speaker"] for item in inventory}) < args.num_sources:
        raise ValueError("Not enough speakers remain after applying --speaker-list")
    positions, hrirs, selected = load_hrirs(
        args.sofa, args.sample_rate, args.spatial_mode, args.elevation_tolerance
    )
    metadata_path = args.output / "metadata.json"
    samples = []
    if args.resume and metadata_path.exists():
        samples = json.loads(metadata_path.read_text(encoding="utf-8"))["samples"]
    elif metadata_path.exists():
        raise FileExistsError(f"{metadata_path} exists; use --resume or choose a new output")
    if len(samples) > args.num:
        raise ValueError("Existing sample count exceeds --num")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generator": str(Path(__file__).resolve()),
        "seed": args.seed,
        "sample_rate": args.sample_rate,
        "sofa": str(args.sofa),
        "spatial_mode": args.spatial_mode,
        "elevation_tolerance": args.elevation_tolerance,
        "num_sources": args.num_sources,
        "angle_bins_deg": [list(item) for item in args.angle_bins],
        "snr_bins_db": [list(item) for item in args.snr_bins],
        "far_min_angle_deg": args.far_min_angle if args.num_sources == 3 else None,
        "asset_mode": args.asset_mode,
        "workers": args.workers,
        "source_inventory_size": len(inventory),
        "speaker_list": str(args.speaker_list) if args.speaker_list else None,
        "speaker_count": len({item["speaker"] for item in inventory}),
    }
    atomic_json(args.output / "generation_config.json", manifest)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for block_start in range(len(samples), args.num, args.flush_every):
            indices = range(block_start, min(args.num, block_start + args.flush_every))
            generated = list(pool.map(
                lambda index: make_sample(index, args, inventory, positions, hrirs, selected), indices
            ))
            samples.extend(generated)
            atomic_json(metadata_path, {"generation": manifest, "samples": samples})
            print(f"[spatial_mixer_hard] {len(samples)}/{args.num}", flush=True)


if __name__ == "__main__":
    main()
