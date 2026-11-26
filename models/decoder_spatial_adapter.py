"""DoA-conditioned spatial modulation at the HTDemucs decoder input."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class DecoderSpatialAdapter(nn.Module):
    """Inject posterior-selected IPD/ILD evidence before HTDemucs decoding.

    The adapter operates on the 2-D frequency representation emitted by the
    cross transformer, i.e. immediately before the upstream HTDemucs decoder
    reconstructs waveform features.  Its zero-initialized residual preserves
    the pretrained separator at initialization.
    """

    def __init__(
        self,
        num_bins: int = 360,
        feature_dim: int = 384,
        hidden_channels: int = 64,
        n_fft: int = 512,
        hop_length: int = 160,
        residual_scale: float = 0.25,
        confidence_gating: bool = False,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.residual_scale = residual_scale
        self.confidence_gating = confidence_gating
        # Updated on every forward call for evaluation diagnostics. These
        # tensors are detached, so collecting them never changes gradients or
        # the separator output.
        self.last_diagnostics: dict[str, torch.Tensor] = {}
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

        # [azimuth, cos(IPD)/sin(IPD)/tanh(ILD), frequency].
        self.angle_templates = nn.Parameter(torch.zeros(num_bins, 3, n_fft // 2 + 1))
        with torch.no_grad():
            self.angle_templates[:, 0].fill_(1.0)
        self.spatial_net = nn.Sequential(
            nn.Conv2d(6, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8 if hidden_channels % 8 == 0 else 1, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, feature_dim, kernel_size=1),
        )
        self.posterior_film = nn.Sequential(
            nn.Linear(num_bins, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim * 2),
        )
        # Exact identity at initialization, while retaining gradients to the
        # final projections on the first update.
        nn.init.zeros_(self.spatial_net[-1].weight)
        nn.init.zeros_(self.spatial_net[-1].bias)
        nn.init.zeros_(self.posterior_film[-1].weight)
        nn.init.zeros_(self.posterior_film[-1].bias)

    def _stft(self, waveform: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            torch.stft(
                waveform[:, ear], n_fft=self.n_fft, hop_length=self.hop_length,
                win_length=self.n_fft, window=self.window.to(waveform),
                return_complex=True,
            )
            for ear in range(2)
        ], dim=1)

    @staticmethod
    def _cues(spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        left, right = spec[:, 0], spec[:, 1]
        ipd = torch.angle(left) - torch.angle(right)
        ild = torch.tanh(torch.log(left.abs().clamp_min(1e-5)) - torch.log(right.abs().clamp_min(1e-5)))
        cues = torch.stack([torch.cos(ipd), torch.sin(ipd), ild], dim=1)
        return cues, (left.abs() * right.abs()).clamp_min(1e-6)

    def _target_template(self, target: torch.Tensor) -> torch.Tensor:
        cues, weight = self._cues(self._stft(target))
        weighted = (cues * weight.unsqueeze(1)).sum(dim=-1)
        return weighted / weight.sum(dim=-1).unsqueeze(1).clamp_min(1e-6)

    def forward(
        self,
        f_sequence: torch.Tensor,
        t_sequence: torch.Tensor,
        posterior: torch.Tensor,
        mixture: torch.Tensor,
        frequency_bins: int,
        time_frames: int,
        target: torch.Tensor | None = None,
        reliability: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Modulate [B,T*F,C] decoder input using spatial evidence."""
        batch, _, feature_dim = f_sequence.shape
        f_map = rearrange(
            f_sequence, "b (t f) c -> b c f t", t=time_frames, f=frequency_bins
        )
        mixture_cues, _ = self._cues(self._stft(mixture))
        mixture_cues = F.interpolate(
            mixture_cues, size=(frequency_bins, time_frames), mode="bilinear", align_corners=False
        )
        template = torch.einsum("bk,kcf->bcf", posterior, self.angle_templates)
        template_for_loss = template
        template_map = F.interpolate(
            template.unsqueeze(-1), size=(frequency_bins, time_frames), mode="bilinear", align_corners=False
        )
        evidence = torch.cat([mixture_cues, mixture_cues - template_map], dim=1)
        residual = self.spatial_net(evidence)
        gamma, beta = self.posterior_film(posterior).chunk(2, dim=-1)
        raw_residual = residual
        raw_gamma, raw_beta = gamma, beta
        confidence = torch.ones(batch, device=posterior.device, dtype=posterior.dtype)
        if self.confidence_gating:
            # A normalized posterior entropy is 0 for a point mass and 1 for
            # uniform uncertainty. Detach the gate: the separation objective
            # can still improve the posterior through the adapter, but cannot
            # lower entropy merely to turn the adapter on.
            entropy = -(posterior * posterior.clamp_min(1e-8).log()).sum(dim=-1)
            confidence = (1.0 - entropy / float(torch.log(torch.tensor(self.num_bins, device=posterior.device, dtype=posterior.dtype)))).clamp(0.0, 1.0).detach()
            residual = residual * confidence[:, None, None, None]
            gamma = gamma * confidence[:, None]
            beta = beta * confidence[:, None]
        reliability_gate = torch.ones(batch, device=posterior.device, dtype=posterior.dtype)
        if reliability is not None:
            # The verifier is trained against DoA correctness labels and is
            # detached here: it is a calibrated safety signal, not a shortcut
            # for the separation loss to turn every gate on.
            reliability_gate = reliability.detach().clamp(0.0, 1.0)
            residual = residual * reliability_gate[:, None, None, None]
            gamma = gamma * reliability_gate[:, None]
            beta = beta * reliability_gate[:, None]
        # Per-sample diagnostics quantify whether the adapter is actually
        # active. RMS ratios are relative to the unmodulated decoder features.
        # They are intentionally measured before applying the in-place-style
        # output expressions below.
        def _rms(value: torch.Tensor) -> torch.Tensor:
            return value.float().square().flatten(1).mean(dim=1).sqrt()

        frequency_delta = self.residual_scale * residual
        temporal_delta = t_sequence * gamma.unsqueeze(1) + beta.unsqueeze(1)
        posterior_entropy = -(posterior * posterior.clamp_min(1e-8).log()).sum(dim=-1)
        self.last_diagnostics = {
            "adapter_confidence_gate": confidence.detach(),
            "adapter_reliability_gate": reliability_gate.detach(),
            "adapter_combined_gate": (confidence * reliability_gate).detach(),
            "adapter_posterior_entropy": posterior_entropy.detach(),
            "adapter_raw_residual_rms": _rms(raw_residual).detach(),
            "adapter_applied_residual_rms": _rms(frequency_delta).detach(),
            "adapter_frequency_delta_ratio": (
                _rms(frequency_delta) / _rms(f_map).clamp_min(1e-8)
            ).detach(),
            "adapter_raw_temporal_delta_rms": _rms(
                t_sequence * raw_gamma.unsqueeze(1) + raw_beta.unsqueeze(1)
            ).detach(),
            "adapter_temporal_delta_ratio": (
                _rms(temporal_delta) / _rms(t_sequence).clamp_min(1e-8)
            ).detach(),
        }
        f_map = f_map + frequency_delta
        t_sequence = t_sequence * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        f_sequence = rearrange(f_map, "b c f t -> b (t f) c")
        if target is None:
            template_loss = f_sequence.new_zeros(())
        else:
            template_loss = F.smooth_l1_loss(template_for_loss, self._target_template(target))
        return f_sequence, t_sequence, template_loss
