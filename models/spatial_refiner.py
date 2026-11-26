"""Posterior-guided binaural time-frequency spatial refinement.

The module turns a DoA posterior into a frequency-dependent IPD/ILD template.
It compares that template to mixture spatial cues and predicts a bounded
complex residual for the initial separator estimate. This makes directional
conditioning operate directly on binaural acoustic structure rather than as a
global decoder-side FiLM hint that can be ignored.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PosteriorGuidedSpatialRefiner(nn.Module):
    """Refine an estimated binaural waveform with posterior-selected cues."""

    def __init__(
        self,
        num_bins: int = 360,
        channels: int = 48,
        n_fft: int = 512,
        hop_length: int = 160,
        residual_scale: float = 0.25,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.residual_scale = residual_scale
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

        # [azimuth, {cos(IPD), sin(IPD), tanh(ILD)}, frequency]. The neutral
        # initialization represents no preferred interaural difference; the
        # template loss grounds every angle in target binaural acoustics.
        self.angle_templates = nn.Parameter(torch.zeros(num_bins, 3, n_fft // 2 + 1))
        with torch.no_grad():
            self.angle_templates[:, 0].fill_(1.0)

        # Input: initial estimate complex components (4), mixture spatial
        # cues (3), and cue-template mismatch (3).
        self.in_block = nn.Sequential(
            nn.Conv2d(10, channels, kernel_size=3, padding=1),
            nn.GroupNorm(6 if channels % 6 == 0 else 1, channels),
            nn.GELU(),
        )
        self.mid_block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(6 if channels % 6 == 0 else 1, channels),
            nn.GELU(),
        )
        self.posterior_film = nn.Sequential(
            nn.Linear(num_bins, channels),
            nn.GELU(),
            nn.Linear(channels, channels * 2),
        )
        self.out = nn.Conv2d(channels, 4, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _stft(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return [B, 2, F, frames] complex STFT."""
        specs = [
            torch.stft(
                waveform[:, ear], n_fft=self.n_fft, hop_length=self.hop_length,
                win_length=self.n_fft, window=self.window.to(waveform),
                return_complex=True,
            )
            for ear in range(2)
        ]
        return torch.stack(specs, dim=1)

    @staticmethod
    def _cues(spec: torch.Tensor) -> tuple:
        """Return normalized IPD/ILD cues and an energy confidence weight."""
        left, right = spec[:, 0], spec[:, 1]
        ipd = torch.angle(left) - torch.angle(right)
        ild = torch.tanh(torch.log(left.abs().clamp_min(1e-5)) - torch.log(right.abs().clamp_min(1e-5)))
        cues = torch.stack([torch.cos(ipd), torch.sin(ipd), ild], dim=1)
        weight = (left.abs() * right.abs()).clamp_min(1e-6)
        return cues, weight

    def _template_target(self, target: torch.Tensor) -> torch.Tensor:
        target_cues, weight = self._cues(self._stft(target))
        weighted = (target_cues * weight.unsqueeze(1)).sum(dim=-1)
        return weighted / weight.sum(dim=-1).unsqueeze(1).clamp_min(1e-6)

    def forward(
        self,
        estimate: torch.Tensor,
        mixture: torch.Tensor,
        posterior: torch.Tensor,
        target: torch.Tensor | None = None,
    ) -> tuple:
        """Return refined waveform, complex spectrum, and template loss."""
        estimate_spec = self._stft(estimate)
        mixture_spec = self._stft(mixture)
        mixture_cues, _ = self._cues(mixture_spec)
        template = torch.einsum("bk,kcf->bcf", posterior, self.angle_templates)
        template_time = template.unsqueeze(-1).expand(-1, -1, -1, mixture_cues.shape[-1])
        mismatch = mixture_cues - template_time

        estimate_features = torch.cat(
            [
                estimate_spec[:, 0].real.unsqueeze(1),
                estimate_spec[:, 0].imag.unsqueeze(1),
                estimate_spec[:, 1].real.unsqueeze(1),
                estimate_spec[:, 1].imag.unsqueeze(1),
            ],
            dim=1,
        )
        features = torch.cat([estimate_features, mixture_cues, mismatch], dim=1)
        hidden = self.in_block(features)
        gamma, beta = self.posterior_film(posterior).chunk(2, dim=-1)
        hidden = hidden * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        hidden = hidden + self.mid_block(hidden)
        delta = self.residual_scale * torch.tanh(self.out(hidden))

        refined_specs = []
        for ear in range(2):
            base = estimate_spec[:, ear]
            real_scale = 1.0 + delta[:, ear * 2]
            imag_scale = delta[:, ear * 2 + 1]
            refined_specs.append(base * torch.complex(real_scale, imag_scale))
        refined_spec = torch.stack(refined_specs, dim=1)
        refined = torch.stack(
            [
                torch.istft(
                    refined_spec[:, ear], n_fft=self.n_fft, hop_length=self.hop_length,
                    win_length=self.n_fft, window=self.window.to(estimate),
                    length=estimate.shape[-1],
                )
                for ear in range(2)
            ],
            dim=1,
        )
        if target is None:
            template_loss = estimate.new_zeros(())
        else:
            template_loss = F.smooth_l1_loss(template, self._template_target(target))
        return refined, refined_spec, template_loss
