"""Stereo-independent wrapper around the official SEANet implementation.

The wrapped network is intentionally not given GCC, IPD/ILD, DoA labels, or
identity frames.  It processes the two mixture channels independently with
shared weights and the same target-speaker lip feature sequence.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn


OFFICIAL_ROOT = Path(__file__).resolve().parents[2] / "SEANet" / "SEANet"
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

from model.seanet import seanet  # noqa: E402


class StereoIndependentSEANet(nn.Module):
    """Apply official mono SEANet independently to left/right ears.

    This preserves a stereo target and lets evaluation use the same binaural
    SI-SNRi protocol as LuSeeL, while ensuring the baseline cannot exploit any
    relationship between the ears.
    """

    def __init__(self) -> None:
        super().__init__()
        self.network = seanet(256, 40, 64, 128, 100, 6)
        self.num_stages = int(self.network.R)

    def forward(
        self, mixture: torch.Tensor, lip_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return all stage target/non-target estimates.

        Args:
            mixture: [B, 2, T]
            lip_features: [B, 512, T_v]
        Returns:
            target_stages, residual_stages: [R, B, 2, T]
        """
        if mixture.ndim != 3 or mixture.shape[1] != 2:
            raise ValueError(f"Expected mixture [B,2,T], got {tuple(mixture.shape)}")
        if lip_features.ndim != 3 or lip_features.shape[1] != 512:
            raise ValueError(
                f"Expected frozen lip features [B,512,T_v], got {tuple(lip_features.shape)}"
            )

        batch, _, length = mixture.shape
        mono = mixture.reshape(batch * 2, length)
        visual = lip_features.repeat_interleave(2, dim=0).transpose(1, 2)
        target, residual = self.network(mono, visual, M=batch * 2)
        target = target.reshape(self.num_stages, batch, 2, length)
        residual = residual.reshape(self.num_stages, batch, 2, length)
        return target, residual
