"""Inference and evaluation for visual-conditioned LuSeeL HTDemucs."""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from configs.config import Config
from dataset import LUSEELDataset
from models.luseel_binaural import LUSEELBinaural


DEFAULT_CHECKPOINT = str(
    Path(__file__).resolve().parent
    / "checkpoints/hard2_selfverify_seed42/best_separation_model.pt"
)


class IndexedDataset(Dataset):
    """Expose stable metadata indices alongside dataset samples."""

    def __init__(self, dataset: Dataset, indices: Iterable[int]):
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        sample_index = self.indices[item]
        sample = self.dataset[sample_index]
        sample["sample_index"] = torch.tensor(sample_index, dtype=torch.long)
        return sample


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _si_snr_per_sample(
    estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Return channel-averaged SI-SNR for each item in a batch."""
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    projection = (
        (estimate * target).sum(dim=-1, keepdim=True)
        / (target.square().sum(dim=-1, keepdim=True) + eps)
        * target
    )
    noise = estimate - projection
    ratio = projection.square().sum(dim=-1) / (noise.square().sum(dim=-1) + eps)
    values = 10.0 * torch.log10(ratio + eps)
    return values.clamp(-60.0, 60.0).mean(dim=1)


def _circular_error(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((predicted - target + 180.0) % 360.0 - 180.0).abs()


@torch.inference_mode()
def inference_on_batch(
    model: LUSEELBinaural, batch: Dict, device: torch.device
) -> Dict[str, np.ndarray]:
    device_batch = {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }
    outputs = model(device_batch)

    estimate = outputs["est_wav"]
    mixture = device_batch["mixture"]
    target = device_batch["binaural"]
    output_si_snr = _si_snr_per_sample(estimate, target)
    mixture_si_snr = _si_snr_per_sample(mixture, target)

    result = {
        "sample_index": _to_numpy(device_batch["sample_index"]),
        "estimate": _to_numpy(estimate),
        "mixture": _to_numpy(mixture),
        "target": _to_numpy(target),
        "si_snr": _to_numpy(output_si_snr),
        "mixture_si_snr": _to_numpy(mixture_si_snr),
        "si_snri": _to_numpy(output_si_snr - mixture_si_snr),
    }
    doa_logits = outputs.get("doa_pred")
    if doa_logits is not None:
        doa_distribution = torch.softmax(doa_logits, dim=-1)
        predicted_doa = doa_distribution.argmax(dim=-1).float()
        target_doa = device_batch["doa_gt"].float()
        result.update({
            "doa_distribution": _to_numpy(doa_distribution),
            "predicted_doa": _to_numpy(predicted_doa),
            "target_doa": _to_numpy(target_doa),
            "doa_confidence": _to_numpy(doa_distribution.max(dim=-1).values),
            "doa_error": _to_numpy(_circular_error(predicted_doa, target_doa)),
        })
    reliability_logits = outputs.get("doa_reliability_logits")
    if reliability_logits is not None:
        result["doa_reliability"] = _to_numpy(torch.sigmoid(reliability_logits))
    return result


def _write_audio(path: Path, waveform: np.ndarray, sample_rate: int) -> None:
    # FLOAT avoids clipping or quantization while inspecting model outputs.
    sf.write(path, waveform.T, samplerate=sample_rate, subtype="FLOAT")


def save_sample(
    outputs: Dict[str, np.ndarray],
    batch_offset: int,
    out_dir: Path,
    sample_rate: int,
    save_references: bool,
    save_doa_distribution: bool,
    write_outputs: bool = True,
) -> Dict:
    sample_index = int(outputs["sample_index"][batch_offset])
    sample_dir = out_dir / f"sample_{sample_index:05d}"
    if write_outputs:
        sample_dir.mkdir(parents=True, exist_ok=True)
        _write_audio(
            sample_dir / "estimate_binaural.wav",
            outputs["estimate"][batch_offset],
            sample_rate,
        )
        if save_references:
            _write_audio(
                sample_dir / "mixture_binaural.wav",
                outputs["mixture"][batch_offset],
                sample_rate,
            )
            _write_audio(
                sample_dir / "target_binaural.wav",
                outputs["target"][batch_offset],
                sample_rate,
            )
        if save_doa_distribution and "doa_distribution" in outputs:
            np.save(
                sample_dir / "doa_distribution.npy",
                outputs["doa_distribution"][batch_offset],
            )

    record = {
        "sample_index": sample_index,
        "si_snr_db": float(outputs["si_snr"][batch_offset]),
        "mixture_si_snr_db": float(outputs["mixture_si_snr"][batch_offset]),
        "si_snri_db": float(outputs["si_snri"][batch_offset]),
    }
    if "predicted_doa" in outputs:
        record.update({
            "predicted_doa_deg": float(outputs["predicted_doa"][batch_offset]),
            "target_doa_deg": float(outputs["target_doa"][batch_offset]),
            "doa_error_deg": float(outputs["doa_error"][batch_offset]),
            "doa_within_5deg": bool(outputs["doa_error"][batch_offset] <= 5.0),
            "doa_confidence": float(outputs["doa_confidence"][batch_offset]),
        })
    if "doa_reliability" in outputs:
        record["doa_reliability"] = float(outputs["doa_reliability"][batch_offset])
    if write_outputs:
        record["estimated_audio"] = str(sample_dir / "estimate_binaural.wav")
        with open(sample_dir / "result.json", "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, ensure_ascii=False)
    return record


def _trimmed_mean(values: List[float], trim_percent: float) -> float:
    array = np.sort(np.asarray(values, dtype=np.float64))
    trim_count = int(len(array) * trim_percent / 100.0)
    if trim_count == 0:
        return float(array.mean())
    if trim_count * 2 >= len(array):
        raise ValueError("trim-percent removes every sample")
    return float(array[trim_count:-trim_count].mean())


def _distribution_summary(
    records: List[Dict], key: str, trim_percent: float
) -> Dict[str, float]:
    values = [float(item[key]) for item in records]
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "trimmed_mean": _trimmed_mean(values, trim_percent),
    }


def save_summary(
    records: List[Dict],
    out_dir: Path,
    checkpoint: str,
    trim_percent: float,
    save_records: bool = True,
    doa_feedback_mode: str = "none",
    spatial_refiner_mode: str = "none",
    decoder_spatial_mode: str = "none",
) -> Dict:
    if save_records:
        csv_path = out_dir / "results.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    summary = {
        "checkpoint": str(Path(checkpoint).resolve()),
        "num_samples": len(records),
        "trim_percent_each_tail": trim_percent,
        "doa_feedback_mode": doa_feedback_mode,
        "spatial_refiner_mode": spatial_refiner_mode,
        "decoder_spatial_mode": decoder_spatial_mode,
        "si_snr_db": _distribution_summary(records, "si_snr_db", trim_percent),
        "mixture_si_snr_db": _distribution_summary(
            records, "mixture_si_snr_db", trim_percent
        ),
        "si_snri_db": _distribution_summary(records, "si_snri_db", trim_percent),
    }
    if "doa_error_deg" in records[0]:
        summary.update({
            "doa_accuracy_5deg": float(
                np.mean([item["doa_within_5deg"] for item in records])
            ),
            "mean_doa_error_deg": float(
                np.mean([item["doa_error_deg"] for item in records])
            ),
            "median_doa_error_deg": float(
                np.median([item["doa_error_deg"] for item in records])
            ),
            "trimmed_mean_doa_error_deg": _trimmed_mean(
                [item["doa_error_deg"] for item in records], trim_percent
            ),
        })
    if "doa_reliability" in records[0]:
        targets = np.asarray([item["doa_within_5deg"] for item in records], dtype=np.float64)
        prediction = np.asarray([item["doa_reliability"] for item in records], dtype=np.float64)
        summary.update({
            "doa_reliability": _distribution_summary(records, "doa_reliability", trim_percent),
            "doa_reliability_brier": float(np.mean((prediction - targets) ** 2)),
        })
    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return summary


def load_model(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", Config())
    model = LUSEELBinaural(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    return model, config, checkpoint


def main():
    parser = argparse.ArgumentParser(description="LuSeeL HTDemucs inference")
    parser.add_argument("--metadata", required=True, help="Test metadata JSON")
    parser.add_argument("--split", default="test")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", default="inference_outputs_htdemucs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sample-index", type=int, default=None,
                        help="Infer exactly one metadata sample")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit sequential batch inference")
    parser.add_argument("--save-references", action="store_true",
                        help="Also save mixture and clean target wav files")
    parser.add_argument("--save-doa-distribution", action="store_true")
    parser.add_argument(
        "--doa-feedback-override",
        choices=("none", "gt", "wrong", "predicted"),
        default=None,
        help=(
            "Override only the posterior source at evaluation time while keeping "
            "the checkpoint weights fixed (e.g. evaluate a GT model with wrong DoA)"
        ),
    )
    parser.add_argument(
        "--spatial-refiner-override",
        choices=("none", "gt", "wrong", "predicted"),
        default=None,
        help="Override only the posterior source used by the spatial refiner",
    )
    parser.add_argument(
        "--decoder-spatial-override",
        choices=("none", "uniform", "gt", "wrong", "predicted"),
        default=None,
        help="Override only the posterior source used by the decoder-input spatial adapter",
    )
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Only write summary.json; no audio, sample directories, CSV, or per-sample logs",
    )
    parser.add_argument(
        "--save-records",
        action="store_true",
        help="Write results.csv even with --metrics-only (needed for paired tests)",
    )
    parser.add_argument(
        "--trim-percent",
        type=float,
        default=5.0,
        help="Percentage removed from each tail for trimmed means (default: 5)",
    )
    args = parser.parse_args()

    if not 0.0 <= args.trim_percent < 50.0:
        raise ValueError("trim-percent must be in [0, 50)")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[inference] CUDA unavailable; falling back to CPU")
        device = torch.device("cpu")

    model, config, checkpoint = load_model(args.checkpoint, device)
    if args.doa_feedback_override is not None:
        if not hasattr(model, "doa_feedback_adapter") and args.doa_feedback_override != "none":
            raise ValueError(
                "Checkpoint has no DoA feedback adapter; a feedback mode cannot be enabled"
            )
        model.doa_feedback_mode = args.doa_feedback_override
    if args.spatial_refiner_override is not None:
        if not hasattr(model, "spatial_refiner") and args.spatial_refiner_override != "none":
            raise ValueError(
                "Checkpoint has no spatial refiner; a spatial-refiner mode cannot be enabled"
            )
        model.spatial_refiner_mode = args.spatial_refiner_override
    if args.decoder_spatial_override is not None:
        if not hasattr(model, "decoder_spatial_adapter") and args.decoder_spatial_override != "none":
            raise ValueError("Checkpoint has no decoder spatial adapter")
        model.decoder_spatial_mode = args.decoder_spatial_override
    print(
        f"[inference] checkpoint={args.checkpoint} "
        f"epoch={checkpoint.get('epoch', 'unknown')} device={device} "
        f"doa_feedback={model.doa_feedback_mode} "
        f"spatial_refiner={model.spatial_refiner_mode} "
        f"decoder_spatial={model.decoder_spatial_mode}"
    )

    base_dataset = LUSEELDataset(
        metadata_path=args.metadata,
        split=args.split,
        config=config,
        center_crop_audio=True,
    )
    if args.sample_index is not None:
        if not 0 <= args.sample_index < len(base_dataset):
            raise IndexError(
                f"sample-index {args.sample_index} outside [0, {len(base_dataset) - 1}]"
            )
        indices = [args.sample_index]
    else:
        count = len(base_dataset)
        if args.max_samples is not None:
            count = min(count, max(args.max_samples, 0))
        indices = range(count)
    if not indices:
        raise ValueError("No samples selected for inference")

    dataloader = DataLoader(
        IndexedDataset(base_dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []
    for batch_number, batch in enumerate(dataloader, start=1):
        outputs = inference_on_batch(model, batch, device)
        for offset in range(outputs["estimate"].shape[0]):
            record = save_sample(
                outputs,
                offset,
                out_dir,
                config.audio.sample_rate,
                args.save_references,
                args.save_doa_distribution,
                write_outputs=not args.metrics_only,
            )
            records.append(record)
            message = (
                f"[inference] sample={record['sample_index']} "
                f"SI-SNR={record['si_snr_db']:.2f}dB "
                f"SI-SNRi={record['si_snri_db']:.2f}dB"
            )
            if "predicted_doa_deg" in record:
                message += (
                    f" DoA={record['predicted_doa_deg']:.0f}° "
                    f"GT={record['target_doa_deg']:.1f}°"
                )
            if not args.metrics_only:
                print(message)

    summary = save_summary(
        records,
        out_dir,
        args.checkpoint,
        trim_percent=args.trim_percent,
        save_records=(not args.metrics_only or args.save_records),
        doa_feedback_mode=model.doa_feedback_mode,
        spatial_refiner_mode=model.spatial_refiner_mode,
        decoder_spatial_mode=model.decoder_spatial_mode,
    )
    print(f"[inference] summary={json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
