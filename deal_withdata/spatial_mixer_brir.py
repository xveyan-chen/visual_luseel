#!/usr/bin/env python3
"""Generate trainable two-speaker visual binaural mixtures with BRIRs.

Protocol (BRIR-v1)
-------------------
* One target and one interferer; no additive environmental noise.
* Target/interferer SIR is uniform in [-3, 3] dB.
* Target and interferer occupy different one of eight 45-degree sectors.
* The actual target/interferer gap is balanced over 5--15, 15--30, 30--60,
  and 60--180 degrees.
* A split-specific measured HUTUBS HRTF is used with a random rectangular
  room and requested T60 in [0.1, 0.6] seconds.
* Long source audio is BRIR rendered first.  The final 2.6-s stereo signals
  and the corresponding *target* 64-frame mouth sequence are then cropped
  synchronously.  The identity video remains a symlink to the raw target
  video, because it is time invariant for this purpose.

The dataset layout and metadata are consumed directly by ``LUSEELDataset``.
BRIR wav files are temporary; setup files and full numerical room metadata are
retained so each sample can be regenerated without storing 120k BRIRs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

from spatial_mixer import atomic_json, build_inventory, link_or_copy


SCHEMA_VERSION = 3
FS = 16000
VIDEO_FPS = 25
NUM_MOUTH_FRAMES = 64
FINAL_SECONDS = 2.6
RENDER_SECONDS = 5.0
CROP_OFFSET_SECONDS = 0.25
ROOM = (7.0, 6.0, 3.0)
RECEIVER = (3.5, 3.0, 1.55)
ANGLE_BINS = ((5.0, 15.0), (15.0, 30.0), (30.0, 60.0), (60.0, 180.0))


def circular_gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


@lru_cache(maxsize=200_000)
def source_info(audio_path: str, mouth_path: str) -> tuple[float, int]:
    """Return usable common source duration and mouth-frame count."""
    audio_duration = sf.info(audio_path).duration
    with h5py.File(mouth_path, "r") as handle:
        key = "data" if "data" in handle else next(iter(handle.keys()))
        frames = int(handle[key].shape[0])
    return float(audio_duration), frames


def source_is_usable(item: dict) -> bool:
    try:
        duration, frames = source_info(str(item["audio"]), str(item["mouth"]))
    except (OSError, RuntimeError, KeyError):
        return False
    return duration >= RENDER_SECONDS and frames >= NUM_MOUTH_FRAMES


def choose_sources(rng: random.Random, inventory: list[dict], attempts: int) -> tuple[dict, dict]:
    for _ in range(attempts):
        target, interference = rng.sample(inventory, 2)
        if target["speaker"] == interference["speaker"]:
            continue
        if source_is_usable(target) and source_is_usable(interference):
            return target, interference
    raise RuntimeError("Could not select two valid, different-speaker sources")


def literal_matrix(value: float) -> str:
    row = " ".join(f"{value:.5f}" for _ in range(6))
    return ";\n                           ".join(row for _ in range(6))


def sabine_absorption(t60: float) -> float:
    x, y, z = ROOM
    volume = x * y * z
    surface_area = 2 * (x * y + x * z + y * z)
    # A deliberately conservative coefficient range prevents numerically
    # pathological rooms.  Requested/estimated T60 are retained separately.
    return float(np.clip(0.161 * volume / (surface_area * t60), 0.05, 0.82))


def write_setup(path: Path, output_stem: Path, hrtf: Path, source_xyz, absorption: float) -> None:
    path.write_text(
        f"""room.dimension = [{ROOM[0]:.3f} {ROOM[1]:.3f} {ROOM[2]:.3f}];
room.humidity = 0.42;
room.temperature = 20;
room.surface.frequency = [125 250 500 1000 2000 4000];
room.surface.absorption = [{literal_matrix(absorption)}];
room.surface.diffusion = [{literal_matrix(0.20)}];

options.fs = 44100;
options.responseduration = 1.0;
options.bandsperoctave = 1;
options.referencefrequency = 125;
options.airabsorption = true;
options.distanceattenuation = true;
options.subsampleaccuracy = false;
options.highpasscutoff = 0;
options.verbose = false;
options.simulatespecular = true;
options.reflectionorder = [8 8 8];
options.simulatediffuse = false;
options.numberofrays = 2000;
options.diffusetimestep = 0.010;
options.rayenergyfloordB = -80;
options.uncorrelatednoise = true;
options.outputname = '{output_stem}';

source(1).location = [{source_xyz[0]:.5f} {source_xyz[1]:.5f} {source_xyz[2]:.5f}];
source(1).orientation = [0 0 0];
source(1).description = 'omnidirectional';
receiver(1).location = [{RECEIVER[0]:.5f} {RECEIVER[1]:.5f} {RECEIVER[2]:.5f}];
receiver(1).orientation = [0 0 0];
receiver(1).description = 'SOFA {hrtf}';
""",
        encoding="utf-8",
    )


def sample_geometry(rng: random.Random, low: float, high: float):
    for _ in range(10_000):
        target_sector = rng.randrange(8)
        interference_sector = rng.choice([sector for sector in range(8) if sector != target_sector])
        target_azimuth = (target_sector + rng.random()) * 45.0
        interference_azimuth = (interference_sector + rng.random()) * 45.0
        gap = circular_gap(target_azimuth, interference_azimuth)
        in_bin = low <= gap < high or (high == 180.0 and low <= gap <= high)
        if not in_bin:
            continue
        target_distance, interference_distance = rng.uniform(1.15, 2.20), rng.uniform(1.15, 2.20)
        def position(azimuth, distance):
            angle = math.radians(azimuth)
            return (RECEIVER[0] + distance * math.cos(angle), RECEIVER[1] + distance * math.sin(angle), RECEIVER[2])
        return target_sector, interference_sector, target_azimuth, interference_azimuth, gap, position(target_azimuth, target_distance), position(interference_azimuth, interference_distance)
    raise RuntimeError(f"Could not sample different sectors in gap bin {low}:{high}")


def read_audio_segment(path: Path, start_seconds: float) -> np.ndarray:
    info = sf.info(path)
    start = int(round(start_seconds * info.samplerate))
    frames = int(math.ceil(RENDER_SECONDS * info.samplerate))
    audio, rate = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if rate != FS:
        ratio = Fraction(FS, rate)
        mono = resample_poly(mono, ratio.numerator, ratio.denominator).astype(np.float32)
    needed = int(RENDER_SECONDS * FS)
    if len(mono) < needed:
        raise ValueError(f"Segment became short after resampling: {path}")
    mono = mono[:needed]
    return (mono - mono.mean()).astype(np.float32)


def choose_target_start(rng: random.Random, target: dict) -> float:
    duration, mouth_frames = source_info(str(target["audio"]), str(target["mouth"]))
    # The final crop starts CROP_OFFSET_SECONDS after the rendered source
    # segment.  Its mouth frames must therefore exist in the original H5.
    required_visual_seconds = CROP_OFFSET_SECONDS + NUM_MOUTH_FRAMES / VIDEO_FPS
    usable = min(duration - RENDER_SECONDS, mouth_frames / VIDEO_FPS - required_visual_seconds)
    if usable < 0:
        raise ValueError("target has no audio/visual synchronized render window")
    return rng.uniform(0.0, usable)


def choose_interference_start(rng: random.Random, interference: dict) -> float:
    duration, _ = source_info(str(interference["audio"]), str(interference["mouth"]))
    return rng.uniform(0.0, duration - RENDER_SECONDS)


def render_source(mono: np.ndarray, brir_path: Path) -> np.ndarray:
    brir, rate = sf.read(brir_path, dtype="float32", always_2d=True)
    if rate != FS:
        ratio = Fraction(FS, rate)
        brir = resample_poly(brir, ratio.numerator, ratio.denominator, axis=0).astype(np.float32)
    return np.stack([fftconvolve(mono, brir[:, ear], mode="full") for ear in range(2)], axis=1).astype(np.float32)


def mix_crop(target: np.ndarray, interference: np.ndarray, requested_sir: float):
    start, length = int(CROP_OFFSET_SECONDS * FS), int(FINAL_SECONDS * FS)
    target, interference = target[start:start + length], interference[start:start + length]
    if len(target) != length or len(interference) != length:
        raise RuntimeError("BRIR rendered output is unexpectedly short")
    scale = rms(target) / (rms(interference) * 10.0 ** (requested_sir / 20.0))
    interference = interference * scale
    mixture = target + interference
    gain = min(1.0, 0.98 / max(float(np.abs(mixture).max()), 1e-8))
    target, interference, mixture = target * gain, interference * gain, mixture * gain
    actual_sir = 20.0 * math.log10(rms(target) / rms(interference))
    return target, interference, mixture, actual_sir, gain


def save_mouth_crop(source_mouth: Path, start_seconds: float, destination: Path) -> int:
    start_frame = int(round((start_seconds + CROP_OFFSET_SECONDS) * VIDEO_FPS))
    with h5py.File(source_mouth, "r") as source:
        key = "data" if "data" in source else next(iter(source.keys()))
        data = source[key][start_frame:start_frame + NUM_MOUTH_FRAMES]
    if len(data) != NUM_MOUTH_FRAMES:
        raise ValueError(f"Mouth crop is too short: {source_mouth}")
    with h5py.File(destination, "w") as output:
        output.create_dataset("data", data=data, compression="gzip", compression_opts=2)
    return start_frame


def prepare_output(root: Path) -> None:
    for directory in ("mixture", "anchor", "interference", "anchor_video", "anchor_mouth_roi", "setups"):
        (root / directory).mkdir(parents=True, exist_ok=True)


def make_sample(index: int, args, inventory: list[dict], hrtfs: list[Path]) -> dict:
    rng = random.Random(args.seed + index * 1_000_003)
    gap_bin = ANGLE_BINS[index % len(ANGLE_BINS)]
    target_item, interference_item = choose_sources(rng, inventory, args.max_source_attempts)
    target_start = choose_target_start(rng, target_item)
    interference_start = choose_interference_start(rng, interference_item)
    target_sector, interference_sector, target_az, interference_az, gap, target_xyz, interference_xyz = sample_geometry(rng, *gap_bin)
    requested_t60 = rng.uniform(0.1, 0.6)
    absorption = sabine_absorption(requested_t60)
    requested_sir = rng.uniform(-3.0, 3.0)
    hrtf = rng.choice(hrtfs)
    tag = f"{index:05d}"
    target_setup = args.output / "setups" / f"target_{tag}.m"
    interference_setup = args.output / "setups" / f"interference_{tag}.m"
    with tempfile.TemporaryDirectory(prefix=f"brir_{tag}_", dir=args.temp_dir) as temp:
        temp = Path(temp)
        target_stem, interference_stem = temp / "target", temp / "interference"
        write_setup(target_setup, target_stem, hrtf, target_xyz, absorption)
        write_setup(interference_setup, interference_stem, hrtf, interference_xyz, absorption)
        for setup in (target_setup, interference_setup):
            subprocess.run([str(args.sofamyroom), str(setup)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        target = render_source(read_audio_segment(target_item["audio"], target_start), Path(f"{target_stem}_receiver_0.wav"))
        interference = render_source(read_audio_segment(interference_item["audio"], interference_start), Path(f"{interference_stem}_receiver_0.wav"))
    target, interference, mixture, actual_sir, gain = mix_crop(target, interference, requested_sir)
    paths = {
        "mixture": Path("mixture") / f"mixture_{tag}.wav",
        "anchor": Path("anchor") / f"anchor_{tag}.wav",
        "interference": Path("interference") / f"interference_{tag}.wav",
        "video": Path("anchor_video") / f"anchor_{tag}.mp4",
        "mouth": Path("anchor_mouth_roi") / f"anchor_{tag}.h5",
    }
    sf.write(args.output / paths["mixture"], mixture, FS, subtype="PCM_24")
    sf.write(args.output / paths["anchor"], target, FS, subtype="PCM_24")
    sf.write(args.output / paths["interference"], interference, FS, subtype="PCM_24")
    link_or_copy(target_item["video"], args.output / paths["video"], "symlink")
    mouth_start = save_mouth_crop(target_item["mouth"], target_start, args.output / paths["mouth"])
    return {
        "id": index, "mixture_file": str(paths["mixture"]), "anchor_file": str(paths["anchor"]),
        "interference_file": str(paths["interference"]), "num_sources": 2,
        "anchor_speaker": target_item["speaker"], "anchor_video_id": target_item["video_id"],
        "anchor_audio": str(target_item["audio"].resolve()), "anchor_video": str(paths["video"]),
        "anchor_mouth_roi": str(paths["mouth"]), "anchor_azimuth": round(target_az, 3),
        "interference_speaker": interference_item["speaker"], "interference_video_id": interference_item["video_id"],
        "interference_audio": str(interference_item["audio"].resolve()), "interference_azimuth": round(interference_az, 3),
        "target_sector": target_sector, "interference_sector": interference_sector,
        "azimuth_diff": round(gap, 3), "requested_angle_range_deg": list(gap_bin),
        "requested_sir_db": round(requested_sir, 3), "sir_db": round(actual_sir, 3), "common_gain": gain,
        "requested_t60_s": round(requested_t60, 4), "sabine_absorption": round(absorption, 5),
        "room_dimensions_m": list(ROOM), "receiver_xyz_m": list(RECEIVER),
        "target_xyz_m": [round(value, 4) for value in target_xyz], "interference_xyz_m": [round(value, 4) for value in interference_xyz],
        "hrtf": str(hrtf), "target_source_start_s": round(target_start, 4),
        "interference_source_start_s": round(interference_start, 4), "target_mouth_start_frame": mouth_start,
        "target_setup": str(target_setup.relative_to(args.output)), "interference_setup": str(interference_setup.relative_to(args.output)),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--mouth-roi", type=Path, required=True)
    parser.add_argument("--hrtf-dir", type=Path, required=True)
    parser.add_argument("--sofamyroom", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--speaker-list", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--flush-every", type=int, default=25)
    parser.add_argument("--max-source-attempts", type=int, default=1000)
    parser.add_argument("--temp-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    for name in ("audio", "video", "mouth_roi", "hrtf_dir", "sofamyroom", "output", "temp_dir"):
        setattr(args, name, getattr(args, name).resolve())
    prepare_output(args.output)
    inventory = build_inventory(args.audio, args.video, args.mouth_roi)
    if args.speaker_list:
        allowed = {line.strip() for line in args.speaker_list.read_text(encoding="utf-8").splitlines() if line.strip()}
        inventory = [item for item in inventory if item["speaker"] in allowed]
    hrtfs = sorted(args.hrtf_dir.glob("*.sofa"))
    if len({item["speaker"] for item in inventory}) < 2 or not hrtfs:
        raise ValueError("Need at least two speakers and one HRTF")
    metadata_path = args.output / "metadata.json"
    samples = []
    if args.resume and metadata_path.exists():
        samples = json.loads(metadata_path.read_text(encoding="utf-8"))["samples"]
    elif metadata_path.exists():
        raise FileExistsError(f"{metadata_path} already exists; pass --resume")
    manifest = {
        "schema_version": SCHEMA_VERSION, "generator": str(Path(__file__).resolve()), "seed": args.seed,
        "sample_rate": FS, "audio_duration_s": FINAL_SECONDS, "mouth_frames": NUM_MOUTH_FRAMES,
        "video_fps": VIDEO_FPS, "speaker_count": 2, "noise": "none", "sir_range_db": [-3.0, 3.0],
        "t60_range_s": [0.1, 0.6], "angle_sectors": 8, "angle_bins_deg": [list(item) for item in ANGLE_BINS],
        "hrtf_dir": str(args.hrtf_dir), "num_hrtf_subjects": len(hrtfs), "room_simulator": str(args.sofamyroom),
        "source_inventory_size": len(inventory), "source_speaker_count": len({item["speaker"] for item in inventory}),
        "speaker_list": str(args.speaker_list) if args.speaker_list else None,
    }
    atomic_json(args.output / "generation_config.json", manifest)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for begin in range(len(samples), args.num, args.flush_every):
            indices = list(range(begin, min(args.num, begin + args.flush_every)))
            generated = list(pool.map(lambda item: make_sample(item, args, inventory, hrtfs), indices))
            samples.extend(generated)
            atomic_json(metadata_path, {"generation": manifest, "samples": samples})
            print(f"[spatial_mixer_brir] {len(samples)}/{args.num}", flush=True)


if __name__ == "__main__":
    main()
