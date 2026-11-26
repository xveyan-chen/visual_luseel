"""Read-only diagnostics for a decoder-input spatial adapter checkpoint.

Reports the per-sample gate and relative feature perturbation.  This is an
evaluation-only tool: it neither changes checkpoint weights nor writes into a
training run directory.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import LUSEELDataset
from inference import IndexedDataset, _circular_error, load_model


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
        "p05": float(np.quantile(array, 0.05)),
        "p95": float(np.quantile(array, 0.95)),
    }


def _angle_bucket(angle: float) -> str:
    for low, high in ((0, 15), (15, 30), (30, 60), (60, 180)):
        if low <= angle <= high:
            return f"{low}-{high}"
    return "other"


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Optional small subset for a smoke test")
    parser.add_argument(
        "--decoder-spatial-override",
        choices=("uniform", "gt", "wrong", "predicted"),
        default=None,
        help="Evaluate a fixed posterior source without changing checkpoint weights",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    model, config, checkpoint = load_model(args.checkpoint, device)
    if not hasattr(model, "decoder_spatial_adapter"):
        raise ValueError("Checkpoint has no decoder spatial adapter")
    if args.decoder_spatial_override is not None:
        model.decoder_spatial_mode = args.decoder_spatial_override

    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    samples = metadata["samples"]
    dataset = LUSEELDataset(
        metadata_path=args.metadata, split="test", config=config, center_crop_audio=True
    )
    sample_count = len(dataset) if args.max_samples is None else min(len(dataset), args.max_samples)
    loader = DataLoader(
        IndexedDataset(dataset, range(sample_count)), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    records: list[dict[str, float | int | str]] = []
    for batch_id, batch in enumerate(loader, start=1):
        device_batch = {
            key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        outputs = model(device_batch)
        diagnostics = outputs.get("decoder_spatial_diagnostics")
        if not diagnostics:
            raise RuntimeError("Adapter diagnostics were not emitted by the model")
        posterior = torch.softmax(outputs["doa_pred"], dim=-1)
        predicted = posterior.argmax(dim=-1).float()
        error = _circular_error(predicted, device_batch["doa_gt"].float())
        for offset, sample_index in enumerate(batch["sample_index"].tolist()):
            item = samples[sample_index]
            near_angle = float(item.get("nearest_azimuth_diff", item.get("azimuth_diff", -1)))
            record: dict[str, float | int | str] = {
                "sample_index": sample_index,
                "nearest_angle_deg": near_angle,
                "angle_bucket": _angle_bucket(near_angle),
                "sir_db": float(item.get("snr_db", float("nan"))),
                "doa_error_deg": float(error[offset]),
                "doa_within_5deg": int(error[offset] <= 5.0),
            }
            for key, value in diagnostics.items():
                record[key] = float(value[offset])
            records.append(record)
        if batch_id % 25 == 0:
            print(f"[diagnose] batch={batch_id}/{len(loader)} samples={len(records)}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    numeric_keys = [key for key in records[0] if key.startswith("adapter_")]
    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_bucket[str(record["angle_bucket"])].append(record)
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "decoder_spatial_mode": model.decoder_spatial_mode,
        "num_samples": len(records),
        "overall": {key: _summary([float(row[key]) for row in records]) for key in numeric_keys},
        "by_nearest_angle_bucket": {
            bucket: {
                "num_samples": len(rows),
                "doa_acc5": float(np.mean([row["doa_within_5deg"] for row in rows])),
                "doa_mae_deg": float(np.mean([row["doa_error_deg"] for row in rows])),
                **{key: _summary([float(row[key]) for row in rows]) for key in numeric_keys},
            }
            for bucket, rows in sorted(by_bucket.items())
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
