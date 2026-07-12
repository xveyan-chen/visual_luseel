#!/usr/bin/env python3
"""Create visual-conditioned two-speaker binaural mixtures.

The source trees must share VoxCeleb-style relative stems:
    speaker/video/utterance.wav
    speaker/video/utterance.mp4
    speaker/video/utterance.h5

The generated layout and metadata are directly consumable by LUSEELDataset.
Generation is deterministic per sample index and safe to resume.
"""

import argparse
import json
import math
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf
from pysofaconventions import SOFAFile
from scipy.signal import fftconvolve, resample_poly


SCHEMA_VERSION = 2


def atomic_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def circular_difference(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def build_inventory(audio_root: Path, video_root: Path, mouth_root: Path):
    audio = {path.relative_to(audio_root).with_suffix(""): path for path in audio_root.rglob("*.wav")}
    video = {path.relative_to(video_root).with_suffix(""): path for path in video_root.rglob("*.mp4")}
    mouth = {path.relative_to(mouth_root).with_suffix(""): path for path in mouth_root.rglob("*.h5")}
    stems = sorted(set(audio) & set(video) & set(mouth), key=str)
    if not stems:
        raise RuntimeError("No matching wav/mp4/h5 stems were found")
    return [
        {
            "stem": str(stem),
            "speaker": stem.parts[0],
            "video_id": stem.parts[1] if len(stem.parts) > 1 else "",
            "audio": audio[stem],
            "video": video[stem],
            "mouth": mouth[stem],
        }
        for stem in stems
    ]


def load_hrirs(sofa_path: Path, sample_rate: int, spatial_mode: str, elevation_tolerance: float):
    handle = SOFAFile(str(sofa_path), "r")
    try:
        positions = np.asarray(handle.getVariableValue("SourcePosition"), dtype=np.float64)
        hrirs = np.asarray(handle.getDataIR(), dtype=np.float64)
        sofa_rate = int(round(float(np.asarray(handle.getSamplingRate()).reshape(-1)[0])))
    finally:
        handle.close()
    if hrirs.ndim != 3 or hrirs.shape[1] != 2:
        raise ValueError(f"Expected SOFA IR shape [M,2,N], got {hrirs.shape}")
    if spatial_mode == "horizontal":
        selected = np.flatnonzero(np.abs(positions[:, 1]) <= elevation_tolerance)
        if len(selected) < 12:
            raise ValueError(
                f"Only {len(selected)} HRIRs satisfy elevation tolerance "
                f"{elevation_tolerance}°"
            )
    else:
        selected = np.arange(len(positions))
    if sofa_rate != sample_rate:
        ratio = Fraction(sample_rate, sofa_rate)
        hrirs = resample_poly(hrirs, ratio.numerator, ratio.denominator, axis=-1)
    return positions, hrirs.astype(np.float32), selected


def read_mono(path: Path, sample_rate: int) -> np.ndarray:
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if source_rate != sample_rate:
        ratio = Fraction(sample_rate, source_rate)
        audio = resample_poly(audio, ratio.numerator, ratio.denominator).astype(np.float32)
    audio = audio - float(audio.mean())
    return audio


def render_binaural(mono: np.ndarray, hrir: np.ndarray) -> np.ndarray:
    return np.stack(
        [fftconvolve(mono, hrir[ear], mode="full") for ear in range(2)], axis=1
    ).astype(np.float32)


def pad_to(signal: np.ndarray, length: int) -> np.ndarray:
    if len(signal) == length:
        return signal
    return np.pad(signal, ((0, length - len(signal)), (0, 0)))


def rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(signal, dtype=np.float64)) + 1e-12))


def mix_at_snr(anchor: np.ndarray, interference: np.ndarray, snr_db: float):
    length = max(len(anchor), len(interference))
    anchor = pad_to(anchor, length)
    interference = pad_to(interference, length)
    scale = rms(anchor) / (rms(interference) * 10.0 ** (snr_db / 20.0))
    interference = interference * scale
    mixture = anchor + interference
    peak = float(np.max(np.abs(mixture)))
    common_gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0
    anchor *= common_gain
    interference *= common_gain
    mixture *= common_gain
    actual_snr = 20.0 * math.log10(rms(anchor) / rms(interference))
    return anchor, interference, mixture, actual_snr, common_gain


def valid_source(item, min_samples: int, min_frames: int) -> bool:
    try:
        if sf.info(item["audio"]).frames < min_samples:
            return False
        with h5py.File(item["mouth"], "r") as handle:
            key = "data" if "data" in handle else next(iter(handle.keys()))
            return handle[key].shape[0] >= min_frames
    except Exception:
        return False


def link_or_copy(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    if mode == "copy":
        shutil.copy2(source, destination)
    elif mode == "symlink":
        destination.symlink_to(source.resolve())
    else:
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)


def select_hrir_pair(rng, selected, positions, minimum_separation):
    for _ in range(1000):
        anchor_index = int(rng.choice(selected))
        interference_index = int(rng.choice(selected))
        anchor_azimuth = float(positions[anchor_index, 0] % 360.0)
        interference_azimuth = float(positions[interference_index, 0] % 360.0)
        separation = circular_difference(anchor_azimuth, interference_azimuth)
        if separation >= minimum_separation:
            return anchor_index, interference_index, separation
    raise RuntimeError("Could not sample an HRIR pair with the requested separation")


def prepare_directories(output: Path):
    for name in (
        "mixture", "anchor", "interference", "anchor_video",
        "interference_video", "anchor_mouth_roi", "interference_mouth_roi",
    ):
        (output / name).mkdir(parents=True, exist_ok=True)


def make_sample(index, args, inventory, positions, hrirs, selected):
    # A per-index RNG makes resumed generation bitwise reproducible.
    rng = random.Random(args.seed + index * 1_000_003)
    min_samples = int(args.sample_rate * args.min_duration)
    anchor_item = interference_item = None
    for _ in range(args.max_source_attempts):
        candidate_a = rng.choice(inventory)
        candidate_b = rng.choice(inventory)
        if candidate_a["speaker"] == candidate_b["speaker"]:
            continue
        if not valid_source(candidate_a, min_samples, args.min_frames):
            continue
        if not valid_source(candidate_b, min_samples, args.min_frames):
            continue
        anchor_item, interference_item = candidate_a, candidate_b
        break
    if anchor_item is None:
        raise RuntimeError(f"Failed to find valid sources for sample {index}")

    anchor_hrir, interference_hrir, angle_difference = select_hrir_pair(
        rng, list(selected), positions, args.min_angle_separation
    )
    requested_snr = rng.uniform(args.snr_min, args.snr_max)
    anchor_mono = read_mono(anchor_item["audio"], args.sample_rate)
    interference_mono = read_mono(interference_item["audio"], args.sample_rate)
    anchor = render_binaural(anchor_mono, hrirs[anchor_hrir])
    interference = render_binaural(interference_mono, hrirs[interference_hrir])
    anchor, interference, mixture, actual_snr, common_gain = mix_at_snr(
        anchor, interference, requested_snr
    )

    tag = f"{index:05d}"
    paths = {
        "mixture": Path("mixture") / f"mixture_{tag}.wav",
        "anchor": Path("anchor") / f"anchor_{tag}.wav",
        "interference": Path("interference") / f"interference_{tag}.wav",
        "anchor_video": Path("anchor_video") / f"anchor_{tag}.mp4",
        "interference_video": Path("interference_video") / f"interference_{tag}.mp4",
        "anchor_mouth": Path("anchor_mouth_roi") / f"anchor_{tag}.h5",
        "interference_mouth": Path("interference_mouth_roi") / f"interference_{tag}.h5",
    }
    sf.write(args.output / paths["anchor"], anchor, args.sample_rate, subtype="PCM_16")
    sf.write(args.output / paths["interference"], interference, args.sample_rate, subtype="PCM_16")
    sf.write(args.output / paths["mixture"], mixture, args.sample_rate, subtype="PCM_16")
    link_or_copy(anchor_item["video"], args.output / paths["anchor_video"], args.asset_mode)
    link_or_copy(interference_item["video"], args.output / paths["interference_video"], args.asset_mode)
    link_or_copy(anchor_item["mouth"], args.output / paths["anchor_mouth"], args.asset_mode)
    link_or_copy(interference_item["mouth"], args.output / paths["interference_mouth"], args.asset_mode)

    return {
        "id": index,
        "mixture_file": str(paths["mixture"]),
        "anchor_file": str(paths["anchor"]),
        "interference_file": str(paths["interference"]),
        "anchor_speaker": anchor_item["speaker"],
        "anchor_video_id": anchor_item["video_id"],
        "anchor_audio": str(anchor_item["audio"].resolve()),
        "anchor_video": str(paths["anchor_video"]),
        "anchor_mouth_roi": str(paths["anchor_mouth"]),
        "anchor_azimuth": round(float(positions[anchor_hrir, 0] % 360.0), 2),
        "anchor_elevation": round(float(positions[anchor_hrir, 1]), 2),
        "anchor_hrir_index": anchor_hrir,
        "interference_speaker": interference_item["speaker"],
        "interference_video_id": interference_item["video_id"],
        "interference_audio": str(interference_item["audio"].resolve()),
        "interference_video": str(paths["interference_video"]),
        "interference_mouth_roi": str(paths["interference_mouth"]),
        "interference_azimuth": round(float(positions[interference_hrir, 0] % 360.0), 2),
        "interference_elevation": round(float(positions[interference_hrir, 1]), 2),
        "interference_hrir_index": interference_hrir,
        "azimuth_diff": round(angle_difference, 2),
        "snr_db": round(actual_snr, 2),
        "requested_snr_db": round(requested_snr, 2),
        "common_gain": common_gain,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--mouth-roi", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num", type=int, required=True)
    parser.add_argument("--sofa", type=Path, default=Path(__file__).with_name("subject_003.sofa"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--snr-min", type=float, default=-5.0)
    parser.add_argument("--snr-max", type=float, default=5.0)
    parser.add_argument("--min-angle-separation", type=float, default=60.0)
    parser.add_argument("--spatial-mode", choices=("horizontal", "all"), default="horizontal")
    parser.add_argument("--elevation-tolerance", type=float, default=1.0)
    parser.add_argument("--min-duration", type=float, default=2.56)
    parser.add_argument("--min-frames", type=int, default=64)
    parser.add_argument("--asset-mode", choices=("copy", "hardlink", "symlink"), default="hardlink")
    parser.add_argument("--max-source-attempts", type=int, default=1000)
    parser.add_argument(
        "--speaker-list",
        type=Path,
        default=None,
        help="Optional newline-delimited allowlist; both sources must be listed",
    )
    parser.add_argument("--flush-every", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    args.audio = args.audio.resolve()
    args.video = args.video.resolve()
    args.mouth_roi = args.mouth_roi.resolve()
    args.output = args.output.resolve()
    args.sofa = args.sofa.resolve()
    prepare_directories(args.output)
    inventory = build_inventory(args.audio, args.video, args.mouth_roi)
    allowed_speakers = None
    if args.speaker_list is not None:
        allowed_speakers = {
            line.strip()
            for line in args.speaker_list.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        inventory = [item for item in inventory if item["speaker"] in allowed_speakers]
        if len({item["speaker"] for item in inventory}) < 2:
            raise ValueError("speaker-list must retain at least two speakers")
    positions, hrirs, selected = load_hrirs(
        args.sofa, args.sample_rate, args.spatial_mode, args.elevation_tolerance
    )
    metadata_path = args.output / "metadata.json"
    samples = []
    if args.resume and metadata_path.exists():
        samples = json.loads(metadata_path.read_text(encoding="utf-8"))["samples"]
    elif metadata_path.exists():
        raise FileExistsError(f"{metadata_path} exists; pass --resume or use a new output")
    start = len(samples)
    if start > args.num:
        raise ValueError(f"Existing metadata has {start} samples, requested only {args.num}")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generator": str(Path(__file__).resolve()),
        "seed": args.seed,
        "sample_rate": args.sample_rate,
        "sofa": str(args.sofa),
        "spatial_mode": args.spatial_mode,
        "elevation_tolerance": args.elevation_tolerance,
        "snr_range_db": [args.snr_min, args.snr_max],
        "minimum_azimuth_separation_deg": args.min_angle_separation,
        "asset_mode": args.asset_mode,
        "workers": args.workers,
        "source_inventory_size": len(inventory),
        "speaker_list": str(args.speaker_list.resolve()) if args.speaker_list else None,
        "speaker_count": len({item["speaker"] for item in inventory}),
    }
    atomic_json(args.output / "generation_config.json", manifest)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for block_start in range(start, args.num, args.flush_every):
            indices = list(range(block_start, min(args.num, block_start + args.flush_every)))
            generated = list(pool.map(
                lambda index: make_sample(
                    index, args, inventory, positions, hrirs, selected
                ),
                indices,
            ))
            samples.extend(generated)
            atomic_json(metadata_path, {"generation": manifest, "samples": samples})
            print(f"[spatial_mixer] {len(samples)}/{args.num}", flush=True)


if __name__ == "__main__":
    main()
