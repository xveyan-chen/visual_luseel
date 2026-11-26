"""Stereo-independent wrapper for the official AV-SepFormer implementation."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn


OFFICIAL_ROOT = Path(__file__).resolve().parents[2] / "SEANet" / "SEANet"
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

from model.avsep import avsep  # noqa: E402


class StereoIndependentAVSepFormer(nn.Module):
    """Official AV-SepFormer applied independently to the two ears.

    The two passes share all parameters. Thus output remains binaural while the
    baseline cannot exploit IPD, ILD, GCC, DoA, or any cross-ear feature.
    """

    def __init__(self) -> None:
        super().__init__()
        self.network = avsep()

    def forward(self, mixture: torch.Tensor, lip_features: torch.Tensor) -> torch.Tensor:
        if mixture.ndim != 3 or mixture.shape[1] != 2:
            raise ValueError(f"Expected mixture [B,2,T], got {tuple(mixture.shape)}")
        if lip_features.ndim != 3 or lip_features.shape[1] != 512:
            raise ValueError(f"Expected lip [B,512,T_v], got {tuple(lip_features.shape)}")
        batch, _, length = mixture.shape
        mono = mixture.reshape(batch * 2, length)
        visual = lip_features.repeat_interleave(2, dim=0).transpose(1, 2)
        estimate = self.network(mono, visual)
        return estimate.reshape(batch, 2, length)
