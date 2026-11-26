#!/usr/bin/env python3
"""Create deterministic, disjoint speaker lists for train and validation."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260707)
    args = parser.parse_args()
    speakers = sorted(path.name for path in args.audio.iterdir() if path.is_dir())
    if not speakers or not 0.0 < args.val_ratio < 1.0:
        raise ValueError("Invalid speakers or val-ratio")
    ranked = sorted(
        speakers,
        key=lambda speaker: hashlib.sha256(
            f"{args.seed}:{speaker}".encode("utf-8")
        ).hexdigest(),
    )
    val_count = max(1, round(len(ranked) * args.val_ratio))
    val = sorted(ranked[:val_count])
    train = sorted(ranked[val_count:])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "train_speakers.txt").write_text("\n".join(train) + "\n")
    (args.output / "val_speakers.txt").write_text("\n".join(val) + "\n")
    (args.output / "speaker_split.json").write_text(
        json.dumps({
            "seed": args.seed,
            "val_ratio": args.val_ratio,
            "train_speakers": len(train),
            "val_speakers": len(val),
            "overlap": len(set(train) & set(val)),
        }, indent=2) + "\n"
    )
    print(f"train={len(train)} val={len(val)} overlap=0")


if __name__ == "__main__":
    main()
