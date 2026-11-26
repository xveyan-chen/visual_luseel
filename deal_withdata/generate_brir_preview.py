#!/usr/bin/env python3
"""Generate ten listenable two-speaker HRTF+room-BRIR preview mixtures.

This is intentionally a *preview* generator.  It renders a separate BRIR for
each source through SofaMyRoom, convolves long VoxCeleb audio, and only then
crops 2.6 seconds.  The formal 50k/5k/5k generator will additionally align
the target video/mouth features and use a locked split protocol.
"""

import argparse
import json
import math
import random
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly


FS = 16000
CROP_SECONDS = 2.6
ROOM = (7.0, 6.0, 3.0)
RECEIVER = (3.5, 3.0, 1.55)
SECTOR_WIDTH = 45.0
GAP_BINS = ((5.0, 15.0), (15.0, 30.0), (30.0, 60.0), (60.0, 180.0))


def circular_gap(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def read_crop(path, rng, seconds=5.0):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != FS:
        ratio = Fraction(FS, sr)
        x = resample_poly(x, ratio.numerator, ratio.denominator).astype(np.float32)
    length = int(seconds * FS)
    if len(x) < length:
        raise ValueError(f"short source: {path}")
    start = rng.randrange(0, len(x) - length + 1)
    x = x[start : start + length]
    return x - x.mean(), start / FS


def literal_matrix(value):
    row = " ".join(f"{value:.5f}" for _ in range(6))
    return ";\n                           ".join(row for _ in range(6))


def write_setup(path, output_stem, hrtf, source_xyz, absorption):
    text = f"""room.dimension = [{ROOM[0]:.3f} {ROOM[1]:.3f} {ROOM[2]:.3f}];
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
"""
    path.write_text(text, encoding="utf-8")


def sabine_absorption(t60):
    x, y, z = ROOM
    volume = x * y * z
    area = 2 * (x * y + x * z + y * z)
    return float(np.clip(0.161 * volume / (area * t60), 0.05, 0.82))


def sample_scene(rng, gap_low, gap_high):
    for _ in range(10000):
        target_sector = rng.randrange(8)
        interferer_sector = rng.choice([s for s in range(8) if s != target_sector])
        target_az = (target_sector + rng.random()) * SECTOR_WIDTH
        interferer_az = (interferer_sector + rng.random()) * SECTOR_WIDTH
        gap = circular_gap(target_az, interferer_az)
        if gap_low <= gap < gap_high or (gap_high == 180.0 and gap <= gap_high):
            distance_t = rng.uniform(1.15, 2.2)
            distance_i = rng.uniform(1.15, 2.2)
            def point(az, distance):
                rad = math.radians(az)
                return (RECEIVER[0] + distance * math.cos(rad),
                        RECEIVER[1] + distance * math.sin(rad),
                        RECEIVER[2])
            return target_sector, interferer_sector, target_az, interferer_az, gap, point(target_az, distance_t), point(interferer_az, distance_i)
    raise RuntimeError("could not sample requested sector/gap scene")


def choose_pair(files, rng):
    for _ in range(1000):
        a, b = rng.sample(files, 2)
        # VoxCeleb utterances have variable duration; render only sources with
        # enough uncompressed content for the long-render-then-crop protocol.
        try:
            valid = sf.info(a).duration >= 5.0 and sf.info(b).duration >= 5.0
        except RuntimeError:
            valid = False
        if valid and a.parts[-3] != b.parts[-3]:
            return a, b
    raise RuntimeError("could not choose distinct-speaker pair")


def run_brir(binary, setup, expected):
    subprocess.run([str(binary), str(setup)], check=True, stdout=subprocess.DEVNULL)
    if not expected.exists():
        raise RuntimeError(f"SofaMyRoom did not write {expected}")


def render(audio, brir):
    return np.stack([fftconvolve(audio, brir[:, ear], mode="full") for ear in range(2)], axis=1).astype(np.float32)


def resample_brir(path):
    brir, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != FS:
        ratio = Fraction(FS, sr)
        brir = resample_poly(brir, ratio.numerator, ratio.denominator, axis=0).astype(np.float32)
    return brir


def crop_and_mix(target, interference, sir_db):
    crop = int(CROP_SECONDS * FS)
    start = int(0.25 * FS)
    target = target[start : start + crop]
    interference = interference[start : start + crop]
    if len(target) != crop or len(interference) != crop:
        raise RuntimeError("rendered source is too short after crop")
    scale = rms(target) / (rms(interference) * 10 ** (sir_db / 20.0))
    interference = interference * scale
    mixture = target + interference
    gain = min(1.0, 0.98 / max(float(np.abs(mixture).max()), 1e-8))
    target, interference, mixture = target * gain, interference * gain, mixture * gain
    return target, interference, mixture, 20 * math.log10(rms(target) / rms(interference))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--hrtf-dir", type=Path, required=True)
    p.add_argument("--sofamyroom", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num", type=int, default=10)
    p.add_argument("--seed", type=int, default=20260727)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for directory in ("mixture", "target", "interference", "brir", "setups"):
        (args.output / directory).mkdir(exist_ok=True)
    files = sorted(args.audio.rglob("*.wav"))
    hrtfs = sorted(args.hrtf_dir.glob("*.sofa"))
    if not files or not hrtfs:
        raise RuntimeError("audio or HRTF inventory is empty")
    records = []
    for index in range(args.num):
        rng = random.Random(args.seed + index * 100003)
        target_file, interference_file = choose_pair(files, rng)
        gap_low, gap_high = GAP_BINS[index % len(GAP_BINS)]
        ts, is_, ta, ia, gap, tp, ip = sample_scene(rng, gap_low, gap_high)
        t60 = 0.10 + 0.50 * rng.random()
        absorption = sabine_absorption(t60)
        hrtf = rng.choice(hrtfs)
        tag = f"{index:02d}"
        target_stem = args.output / "brir" / f"target_{tag}"
        interference_stem = args.output / "brir" / f"interference_{tag}"
        target_setup = args.output / "setups" / f"target_{tag}.m"
        interference_setup = args.output / "setups" / f"interference_{tag}.m"
        write_setup(target_setup, target_stem, hrtf, tp, absorption)
        write_setup(interference_setup, interference_stem, hrtf, ip, absorption)
        target_brir_path = Path(f"{target_stem}_receiver_0.wav")
        interference_brir_path = Path(f"{interference_stem}_receiver_0.wav")
        run_brir(args.sofamyroom, target_setup, target_brir_path)
        run_brir(args.sofamyroom, interference_setup, interference_brir_path)
        target_audio, target_offset = read_crop(target_file, rng)
        interference_audio, interference_offset = read_crop(interference_file, rng)
        target = render(target_audio, resample_brir(target_brir_path))
        interference = render(interference_audio, resample_brir(interference_brir_path))
        requested_sir = rng.uniform(-3.0, 3.0)
        target, interference, mixture, actual_sir = crop_and_mix(target, interference, requested_sir)
        for name, audio in (("target", target), ("interference", interference), ("mixture", mixture)):
            sf.write(args.output / name / f"{name}_{tag}.wav", audio, FS, subtype="PCM_24")
        records.append({
            "id": index, "mixture": f"mixture/mixture_{tag}.wav", "target": f"target/target_{tag}.wav",
            "interference": f"interference/interference_{tag}.wav", "target_audio": str(target_file),
            "interference_audio": str(interference_file), "target_offset_s": round(target_offset, 3),
            "interference_offset_s": round(interference_offset, 3), "hrtf": str(hrtf), "requested_t60_s": round(t60, 3),
            "sabine_absorption": round(absorption, 4), "target_sector": ts, "interference_sector": is_,
            "target_azimuth_deg": round(ta, 2), "interference_azimuth_deg": round(ia, 2),
            "angle_gap_deg": round(gap, 2), "requested_sir_db": round(requested_sir, 2), "actual_sir_db": round(actual_sir, 2),
            "target_brir": str(target_brir_path.relative_to(args.output)), "interference_brir": str(interference_brir_path.relative_to(args.output)),
        })
        print(f"[preview] {index + 1}/{args.num} gap={gap:.1f}deg t60={t60:.2f}s sir={actual_sir:.2f}dB", flush=True)
    (args.output / "metadata.json").write_text(json.dumps({"protocol": {"speaker_count": 2, "sample_rate": FS, "duration_s": CROP_SECONDS, "sir_range_db": [-3, 3], "t60_range_s": [0.1, 0.6], "sectors": 8, "note": "Preview only; rendered long source then cropped."}, "samples": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
