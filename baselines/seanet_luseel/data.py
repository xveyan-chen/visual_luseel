"""Dataset bridge from spatial-mixture metadata to the SEANet baseline."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from PIL import Image

from dataset import LUSEELDataset


class SEANetSpatialDataset(LUSEELDataset):
    """Reuse LuSeeL synchronized crops without loading unused identity frames."""

    def _load_visual(
        self,
        sample: Dict,
        frame_start: int = 0,
        mouth_roi=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if "anchor_mouth_roi" not in sample:
            raise KeyError("SEANet baseline requires spatial-mixture mouth ROI metadata")
        if mouth_roi is None:
            mouth_roi = self._load_mouth_roi_from_h5(sample["anchor_mouth_roi"])
        mouth_roi = mouth_roi[frame_start : frame_start + self.num_frames]
        if mouth_roi.shape[0] != self.num_frames:
            raise ValueError(
                f"Need {self.num_frames} mouth frames from {frame_start}, got {mouth_roi.shape[0]}"
            )
        frames = [self.mouth_transform(Image.fromarray(frame)) for frame in mouth_roi]
        mouth = torch.stack(frames, dim=0).squeeze(1)
        # Kept only to preserve the parent Dataset return schema. It is never
        # passed to SEANet and no video/identity frame is read from disk.
        return mouth, torch.empty(0, dtype=mouth.dtype)
