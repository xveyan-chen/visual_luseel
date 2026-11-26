"""Pure target-conditioned localization baselines.

These models intentionally do *not* instantiate HTDemucs or consume its
intermediate spectral features.  They implement an early-fusion counterpart
to MLP-GCC / MLP-AVC: target visual evidence and mixture GCC-PHAT are mapped
directly to a 360-way DoA posterior by an MLP.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from configs.config import Config
from .doa_module import GCCPHATEncoder
from .visual_encoder import VisualEncoder


class VisualGCCMLP(nn.Module):
    """Visual-only, GCC-only, and early-fusion visual+GCC DoA baselines.

    The two branches are always constructed and projected to 512 dimensions;
    an ablation zeroes the unavailable branch immediately before fusion.  This
    keeps the classifier capacity identical across the three variants.
    """

    MODES = {"visual_only", "gcc_only", "visual_gcc"}

    def __init__(self, config: Config, mode: str = "visual_gcc"):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unknown VisualGCCMLP mode: {mode}")
        self.config = config
        self.mode = mode
        visual_cfg = config.visual
        self.use_visual = mode != "gcc_only"

        # GCC-only deliberately avoids constructing/loading the visual encoder.
        if self.use_visual:
            self.visual_encoder = VisualEncoder(
                mouth_crop_size=visual_cfg.mouth_crop_size,
                id_embed_dim=visual_cfg.identity_embed_dim,
                output_dim=visual_cfg.visual_embed_dim,
                mouth_tcn_hidden=visual_cfg.mouth_tcn_hidden,
                mouth_tcn_layers=visual_cfg.mouth_tcn_layers,
                mouth_tcn_kernel=visual_cfg.mouth_tcn_kernel,
                mouth_tcn_dropout=visual_cfg.mouth_tcn_dropout,
                use_identity=visual_cfg.use_identity,
            )
        else:
            self.visual_encoder = None

        self.gcc_encoder = GCCPHATEncoder(n_fft=512, hop_length=160)
        self.visual_projection = nn.Sequential(
            nn.LayerNorm(visual_cfg.visual_embed_dim),
            nn.Linear(visual_cfg.visual_embed_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.gcc_projection = nn.Sequential(
            nn.LayerNorm(config.doa.gcc_lags),
            nn.Linear(config.doa.gcc_lags, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        # About 2.4M parameters, comparable to the thesis MLP-GCC family.
        self.doa_mlp = nn.Sequential(
            nn.Linear(1024, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(512, config.doa.num_bins),
        )

    def _center_lags(self, gcc: torch.Tensor) -> torch.Tensor:
        expected = self.config.doa.gcc_lags
        if gcc.shape[-1] == expected:
            return gcc
        start = (gcc.shape[-1] - expected) // 2
        return gcc[:, start:start + expected]

    def forward(self, batch: dict) -> dict:
        mixture = batch["mixture"]
        gcc = self.gcc_projection(self._center_lags(self.gcc_encoder(mixture)))

        if self.use_visual:
            visual_sequence = self.visual_encoder(batch["mouth_roi"], batch["id_frame"])
            visual = self.visual_projection(visual_sequence.mean(dim=-1))
        else:
            visual = torch.zeros_like(gcc)

        if self.mode == "visual_only":
            gcc = torch.zeros_like(gcc)
        logits = self.doa_mlp(torch.cat([visual, gcc], dim=-1))
        return {"doa_pred": logits, "visual_feature": visual, "gcc_feature": gcc}
