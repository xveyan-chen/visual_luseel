"""
Dataset for LUSEEL visual-only binaural audio generation.

Expected metadata JSON format (one entry per sample):
[
    {
        "video_path": "...",
        "audio_path": "...",
        "doa_gt": 45.0,
        "mouth_crop_size": [88, 88],
        "id_frame_size": [112, 112],
        ...
    }
]

If `mouth_roi_path` and `id_frame_path` are provided, they will be used
directly; otherwise they are extracted from `video_path`.
"""

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from configs.config import Config, TrainConfig


def _seed_worker(worker_id: int) -> None:
    """Seed Python/NumPy from the deterministic PyTorch worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_binaural_waveform(
    audio_path: str,
    sample_rate: int = 16000,
    clip_length: float = 2.0,
    mono: bool = False,
    center_crop: bool = False,
) -> np.ndarray:
    """Load a binaural waveform from file and return [2, T] float32."""
    import soundfile as sf  # lazy import to keep base deps light

    info = sf.info(audio_path)
    if info.samplerate != sample_rate:
        raise ValueError(
            f"Expected sample rate {sample_rate}, got {info.samplerate} for {audio_path}"
        )
    wav, _ = sf.read(audio_path, dtype="float32", always_2d=True)
    # wav shape: [T, channels] or [T] (mono files are expanded to [T, 1])
    if wav.ndim == 1:
        wav = wav[:, None]
    if wav.shape[1] == 1 and not mono:
        # Duplicate mono to fake stereo (not ideal, but prevents crash)
        wav = np.repeat(wav, 2, axis=1)
    if wav.shape[1] != 2:
        raise ValueError(f"Expected 2 channels, got {wav.shape[1]} for {audio_path}")

    target_len = int(sample_rate * clip_length)
    if wav.shape[0] < target_len:
        pad = target_len - wav.shape[0]
        wav = np.pad(wav, ((0, pad), (0, 0)), mode="constant")
    elif wav.shape[0] > target_len:
        if center_crop:
            start = (wav.shape[0] - target_len) // 2
        else:
            start = random.randint(0, wav.shape[0] - target_len)
        wav = wav[start : start + target_len]

    # [T, 2] -> [2, T]
    return wav.T.astype(np.float32)


def extract_mouth_roi(
    frame: np.ndarray,
    landmarks: Optional[np.ndarray] = None,
    crop_size: Tuple[int, int] = (88, 88),
) -> np.ndarray:
    """Crop mouth region from a single frame.

    If facial landmarks are provided, use them to center the crop;
    otherwise fall back to the center-bottom region of the frame.
    """
    h, w = frame.shape[:2]
    if landmarks is not None and len(landmarks) >= 2:
        # landmarks: expected to contain mouth points; take mean as center
        mouth_pts = landmarks  # [N, 2]
        cx = int(mouth_pts[:, 0].mean())
        cy = int(mouth_pts[:, 1].mean())
    else:
        cx, cy = w // 2, int(h * 0.7)

    half_w = crop_size[1] // 2
    half_h = crop_size[0] // 2
    x1 = max(cx - half_w, 0)
    y1 = max(cy - half_h, 0)
    x2 = min(cx + half_w, w)
    y2 = min(cy + half_h, h)

    crop = frame[y1:y2, x1:x2]
    if crop.shape[0] != crop_size[0] or crop.shape[1] != crop_size[1]:
        crop = cv2.resize(crop, (crop_size[1], crop_size[0]), interpolation=cv2.INTER_AREA)
    return crop


def load_video_frames(
    video_path: str,
    num_frames: int = 16,
    mouth_crop_size: Tuple[int, int] = (88, 88),
    id_frame_size: Tuple[int, int] = (112, 112),
) -> Tuple[np.ndarray, np.ndarray]:
    """Load frames from a video file.

    Returns:
        mouth_roi: [T, H, W] grayscale mouth crops
        id_frame:  [3, H, W] RGB identity face frame (center frame)
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError(f"No frames found in {video_path}")

    # Uniformly sample num_frames
    indices = np.linspace(0, total - 1, num_frames, dtype=int).tolist()

    mouth_frames: List[np.ndarray] = []
    id_frame = None
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Failed to read frame {idx} from {video_path}")
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Mouth ROI (center-bottom heuristic)
        mouth = extract_mouth_roi(frame_rgb, crop_size=mouth_crop_size)
        mouth_gray = cv2.cvtColor(mouth, cv2.COLOR_RGB2GRAY)
        mouth_frames.append(mouth_gray)

        # Identity frame: use the middle frame of the video
        if idx == indices[len(indices) // 2]:
            id_frame = cv2.resize(frame_rgb, (id_frame_size[1], id_frame_size[0]), interpolation=cv2.INTER_AREA)

    cap.release()

    if id_frame is None:
        raise ValueError(f"Failed to extract identity frame from {video_path}")

    mouth_roi = np.stack(mouth_frames, axis=0)  # [T, H, W]
    id_frame = id_frame.transpose(2, 0, 1)      # [3, H, W]
    return mouth_roi, id_frame


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class LUSEELDataset(Dataset):
    """PyTorch Dataset for LUSEEL visual-only binaural generation.

    Supports two metadata formats:

    1. Legacy format (single sample per entry):
        {"video_path": "...", "audio_path": "...", "doa_gt": 45.0}
       - audio_path: target binaural audio

    2. Spatial mixtures format (anchor/interference):
        {
          "mixture_file": "...",          # input: binaural mixture
          "anchor_audio": "...",          # target: clean anchor audio
          "anchor_mouth_roi": "...",      # h5 file with mouth ROI frames
          "anchor_video": "...",          # video for identity frame
          "anchor_azimuth": 45.0          # DoA ground truth
        }
       - Paths can be relative (to metadata dir) or absolute
    """

    def __init__(
        self,
        metadata_path: str,
        split: str = "train",
        config: Optional[Config] = None,
        transform: Optional[Dict[str, transforms.Compose]] = None,
        cache_audio: bool = False,
        center_crop_audio: bool = False,
    ):
        """
        Args:
            metadata_path: path to JSON metadata file
            split: one of {"train", "val", "test"} (used for split-specific subsets)
            config: LUSEEL Config dataclass
            transform: optional dict with keys "mouth" and "id" for per-stream transforms
            cache_audio: if True, cache decoded waveforms in memory (memory-heavy)
            center_crop_audio: if True, center-crop audio instead of random crop
        """
        super().__init__()
        self.config = config or Config()
        self.train_config: TrainConfig = self.config.train
        self.split = split
        self.cache_audio = cache_audio
        self.center_crop_audio = center_crop_audio
        self._audio_cache: Dict[str, np.ndarray] = {}

        # Resolve metadata path (handle both absolute and relative)
        self.metadata_path = Path(metadata_path).resolve()
        self.metadata_dir = self.metadata_path.parent

        with open(metadata_path, "r") as f:
            all_samples = json.load(f)

        # Handle both list format and dict with "samples" key
        if isinstance(all_samples, dict) and "samples" in all_samples:
            all_samples = all_samples["samples"]

        # Filter by split if entries carry a "split" field
        if isinstance(all_samples, list) and all_samples and "split" in all_samples[0]:
            samples = [s for s in all_samples if s.get("split") == split]
        else:
            samples = all_samples

        if len(samples) == 0:
            raise ValueError(f"No samples found for split={split} in {metadata_path}")
        self.samples = samples

        self.num_frames = self.config.visual.num_frames
        self.video_fps = self.config.visual.video_fps
        self.mouth_crop_size = self.config.visual.mouth_crop_size
        self.id_frame_size = self.config.visual.identity_frame_size
        self.clip_length = self.train_config.clip_length
        self.sample_rate = self.config.audio.sample_rate

        # Match the preprocessing used by the pretrained VisualVoice encoders.
        self.mouth_transform = (
            transform.get("mouth") if transform and "mouth" in transform else
            transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.421], std=[0.165]),
            ])
        )
        self.id_transform = (
            transform.get("id") if transform and "id" in transform else
            transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
        )

    # ------------------------------------------------------------------
    # Core I/O
    # ------------------------------------------------------------------

    def _resolve_path(self, path: str) -> str:
        """Resolve a path that may be relative (to metadata dir) or absolute."""
        p = Path(path)
        if p.is_absolute():
            return str(p)
        return str(self.metadata_dir / p)

    def _get_crop_start(self, audio_len: int) -> int:
        """Compute crop start index for a given audio length, respecting clip_length."""
        target_len = int(self.sample_rate * self.clip_length)
        if audio_len <= target_len:
            return 0
        if self.center_crop_audio:
            return (audio_len - target_len) // 2
        return random.randint(0, audio_len - target_len)

    def _load_audio(self, audio_path: str, start: Optional[int] = None) -> torch.Tensor:
        resolved = self._resolve_path(audio_path)
        import soundfile as sf
        if self.cache_audio and resolved in self._audio_cache:
            wav = self._audio_cache[resolved]
        else:
            wav = load_binaural_waveform(
                resolved,
                sample_rate=self.sample_rate,
                clip_length=self.clip_length,
                center_crop=self.center_crop_audio,
            )
            if self.cache_audio:
                self._audio_cache[resolved] = wav
        if start is not None:
            # Use start from __getitem__ to ensure mixture and binaural share the same crop.
            target_len = int(self.sample_rate * self.clip_length)
            wav = wav[:, start : start + target_len]
        return torch.from_numpy(wav.copy())  # [2, T]

    def _load_mouth_roi_from_h5(self, h5_path: str) -> np.ndarray:
        """Load mouth ROI frames from an h5 file.

        Expected h5 structure:
            'data': [T, H, W] uint8 grayscale frames
            (or similar - auto-detects array shape)
        """
        resolved = self._resolve_path(h5_path)
        import h5py

        with h5py.File(resolved, "r") as hf:
            # Try common key names
            if "data" in hf:
                data = hf["data"][:]
            elif "mouth_roi" in hf:
                data = hf["mouth_roi"][:]
            elif "frames" in hf:
                data = hf["frames"][:]
            else:
                # Fallback: use the first array found
                keys = list(hf.keys())
                if not keys:
                    raise KeyError(f"No datasets found in {resolved}")
                data = hf[keys[0]][:]

        # Ensure shape is [T, H, W]
        if data.ndim == 4 and data.shape[-1] == 1:
            data = data.squeeze(-1)
        elif data.ndim == 3 and data.shape[-1] in (1, 3):
            # If last dim is channels, check if it's grayscale
            if data.shape[-1] == 1:
                data = data.squeeze(-1)
            elif data.shape[-1] == 3:
                # Convert RGB to grayscale
                data = data.mean(axis=-1).astype(data.dtype)
        elif data.ndim != 3:
            raise ValueError(
                f"Unexpected h5 data shape {data.shape} in {resolved}, expected [T, H, W]"
            )

        H_out, W_out = self.mouth_crop_size
        if data.shape[1:] != (H_out, W_out):
            data = np.stack([
                cv2.resize(frame, (W_out, H_out), interpolation=cv2.INTER_AREA)
                for frame in data
            ], axis=0)

        return data  # [T, H_out, W_out] uint8

    def _load_id_frame_from_video(self, video_path: str) -> np.ndarray:
        """Load just the identity (center) frame from a video."""
        resolved = self._resolve_path(video_path)
        cap = cv2.VideoCapture(resolved)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise ValueError(f"No frames found in {resolved}")

        # Read the middle frame
        mid_idx = total // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f"Failed to read frame {mid_idx} from {resolved}")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        id_frame = cv2.resize(
            frame_rgb, (self.id_frame_size[1], self.id_frame_size[0]),
            interpolation=cv2.INTER_AREA
        )
        return id_frame  # [H, W, 3] uint8 RGB

    def _load_visual(
        self,
        sample: Dict,
        frame_start: int = 0,
        mouth_roi: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load visual inputs from sample dict.

        Supports two formats:
        - Legacy: sample["video_path"] -> load both mouth ROI and id frame from video
        - Spatial mixtures: sample["anchor_mouth_roi"] (h5) + sample["anchor_video"] (mp4)
        """
        if "anchor_mouth_roi" in sample and "anchor_video" in sample:
            # Spatial mixtures format: h5 for mouth ROI, video only for id frame
            if mouth_roi is None:
                mouth_roi = self._load_mouth_roi_from_h5(sample["anchor_mouth_roi"])
            id_frame_rgb = self._load_id_frame_from_video(sample["anchor_video"])  # [H, W, 3] uint8
            # Consecutive frames aligned to the selected audio segment. Uniform
            # sampling across the full video destroys lip/audio synchronization.
            mouth_roi = mouth_roi[frame_start : frame_start + self.num_frames]
            if mouth_roi.shape[0] != self.num_frames:
                raise ValueError(
                    f"Need {self.num_frames} mouth frames from {frame_start}, "
                    f"got {mouth_roi.shape[0]}"
                )
            # ToTensor only supports 2D/3D inputs, so apply per-frame for video sequences
            mouth_frames = [self.mouth_transform(Image.fromarray(f)) for f in mouth_roi]
            mouth_tensor = torch.stack(mouth_frames, dim=0).squeeze(1)  # [T, H, W]
            id_tensor = self.id_transform(id_frame_rgb)  # [3, H, W]
        else:
            # Legacy format: load everything from video
            video_path = sample["video_path"]
            mouth_roi, id_frame = load_video_frames(
                video_path,
                num_frames=self.num_frames,
                mouth_crop_size=self.mouth_crop_size,
                id_frame_size=self.id_frame_size,
            )
            # ToTensor only supports 2D/3D inputs, so apply per-frame for video sequences
            mouth_frames = [self.mouth_transform(Image.fromarray(f)) for f in mouth_roi]
            mouth_tensor = torch.stack(mouth_frames, dim=0).squeeze(1)  # [T, H, W]
            id_tensor = self.id_transform(id_frame)  # [3, H, W]
        return mouth_tensor, id_tensor

    # ------------------------------------------------------------------
    # Dataset API
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        import soundfile as sf
        mix_path = self._resolve_path(sample["mixture_file"])
        mix_wav, mix_sr = sf.read(mix_path, dtype="float32", always_2d=True)

        anc_path = self._resolve_path(sample["anchor_file"])
        anc_wav, anc_sr = sf.read(anc_path, dtype="float32", always_2d=True)
        if mix_sr != self.sample_rate or anc_sr != self.sample_rate:
            raise ValueError(
                f"Expected {self.sample_rate} Hz, got mixture={mix_sr}, anchor={anc_sr}"
            )
        if mix_wav.shape[1] != 2 or anc_wav.shape[1] != 2:
            raise ValueError(
                f"Expected stereo audio, got mixture={mix_wav.shape}, anchor={anc_wav.shape}"
            )

        mouth_all = self._load_mouth_roi_from_h5(sample["anchor_mouth_roi"])
        target_len = int(self.sample_rate * self.clip_length)
        min_audio_len = min(len(mix_wav), len(anc_wav))
        max_audio_start = min_audio_len - target_len
        max_visual_start = int(
            max(0, mouth_all.shape[0] - self.num_frames)
            / self.video_fps
            * self.sample_rate
        )
        max_start = min(max_audio_start, max_visual_start)
        if max_start < 0:
            raise ValueError(
                f"Sample {idx} is too short: audio={min_audio_len}, "
                f"mouth_frames={mouth_all.shape[0]}"
            )

        # Avoid numerically ill-conditioned SI-SNR on silent target windows.
        attempts = max(1, self.train_config.activity_search_attempts)
        if self.center_crop_audio:
            center = max_start // 2
            grid = np.linspace(0, max_start, attempts, dtype=np.int64).tolist()
            candidates = sorted(set(grid + [center]), key=lambda x: abs(x - center))
        else:
            candidates = [random.randint(0, max_start) for _ in range(attempts)]

        start = candidates[0]
        best_rms = -1.0
        for candidate in candidates:
            target_candidate = anc_wav[candidate : candidate + target_len]
            rms = float(np.sqrt(np.mean(target_candidate ** 2)))
            if rms > best_rms:
                start, best_rms = candidate, rms
            if rms >= self.train_config.min_target_rms:
                start = candidate
                break

        frame_start = int(round(start / self.sample_rate * self.video_fps))
        # Rounding can move the final frame one step past the valid boundary.
        frame_start = min(frame_start, mouth_all.shape[0] - self.num_frames)
        mouth_roi, id_frame = self._load_visual(
            sample, frame_start=frame_start, mouth_roi=mouth_all
        )

        mix = torch.from_numpy(mix_wav[start : start + target_len].T.copy())
        binaural = torch.from_numpy(anc_wav[start : start + target_len].T.copy())
        mixture = mix
        doa_gt = sample.get("anchor_azimuth")

        if doa_gt is None:
            raise KeyError(f"Missing DoA GT in sample {idx}: {sample}")

        return {
            "mouth_roi": mouth_roi,   # [T_v, H, W]  (grayscale uint8 or float after ToTensor)
            "id_frame": id_frame,      # [3, H, W]    (RGB)
            "mixture": mixture,        # [2, T_audio] input binaural mixture
            "binaural": binaural,      # [2, T_audio] target clean binaural
            "doa_gt": torch.tensor(float(doa_gt), dtype=torch.float32),
        }


class GCCOnlySpatialDataset(LUSEELDataset):
    """Minimal dataset for an audio-only GCC-PHAT localization baseline.

    Unlike :class:`LUSEELDataset`, this class intentionally never opens the
    clean target, mouth-ROI HDF5, or identity-frame files.  DoA is constant for
    a synthetic mixture, so an independently sampled mixture crop remains a
    valid GCC-PHAT/azimuth training pair.  This avoids spending most of a
    lightweight GCC-only MLP run on unused visual I/O.
    """

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        import soundfile as sf

        mix_path = self._resolve_path(sample["mixture_file"])
        mix_wav, mix_sr = sf.read(mix_path, dtype="float32", always_2d=True)
        if mix_sr != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate} Hz, got {mix_sr} for {mix_path}")
        if mix_wav.shape[1] != 2:
            raise ValueError(f"Expected stereo mixture, got {mix_wav.shape} for {mix_path}")

        target_len = int(self.sample_rate * self.clip_length)
        max_start = len(mix_wav) - target_len
        if max_start < 0:
            raise ValueError(f"Sample {idx} is too short: mixture={len(mix_wav)}")
        start = max_start // 2 if self.center_crop_audio else random.randint(0, max_start)
        doa_gt = sample.get("anchor_azimuth")
        if doa_gt is None:
            raise KeyError(f"Missing DoA GT in sample {idx}: {sample}")
        return {
            "mixture": torch.from_numpy(mix_wav[start:start + target_len].T.copy()),
            "doa_gt": torch.tensor(float(doa_gt), dtype=torch.float32),
        }


def build_dataloader(
    metadata_path: str,
    split: str = "train",
    config: Optional[Config] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    shuffle: bool = True,
    center_crop_audio: bool = False,
    seed: int = 0,
) -> DataLoader:
    """Convenience constructor returning a DataLoader for the given split."""
    cfg = config or Config()
    train_cfg = cfg.train
    ds = LUSEELDataset(
        metadata_path=metadata_path,
        split=split,
        config=cfg,
        center_crop_audio=center_crop_audio,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_kwargs = {}
    resolved_workers = num_workers if num_workers is not None else train_cfg.num_workers
    if resolved_workers > 0:
        loader_kwargs.update(
            persistent_workers=True,
            prefetch_factor=2,
        )
    return DataLoader(
        ds,
        batch_size=batch_size or train_cfg.batch_size,
        shuffle=shuffle,
        num_workers=resolved_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(split == "train"),
        worker_init_fn=_seed_worker,
        generator=generator,
        **loader_kwargs,
    )


def build_gcc_only_dataloader(
    metadata_path: str,
    split: str = "train",
    config: Optional[Config] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    shuffle: bool = True,
    center_crop_audio: bool = False,
    seed: int = 0,
) -> DataLoader:
    """Build a loader that skips unused visual/target files for GCC-only DoA."""
    cfg = config or Config()
    resolved_workers = num_workers if num_workers is not None else cfg.train.num_workers
    dataset = GCCOnlySpatialDataset(
        metadata_path=metadata_path,
        split=split,
        config=cfg,
        center_crop_audio=center_crop_audio,
    )
    generator = torch.Generator().manual_seed(seed)
    loader_kwargs = {}
    if resolved_workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(
        dataset,
        batch_size=batch_size or cfg.train.batch_size,
        shuffle=shuffle,
        num_workers=resolved_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(split == "train"),
        worker_init_fn=_seed_worker,
        generator=generator,
        **loader_kwargs,
    )
