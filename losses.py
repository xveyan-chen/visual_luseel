import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def si_snr(
    estimate: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
    clamp_db: float = 60.0,
) -> torch.Tensor:
    """Mean SI-SNR in dB, with silent targets excluded."""
    """Scale-Invariant SNR loss (negative SI-SNR).

    Args:
        estimate: [B, T] predicted signal
        target: [B, T] ground-truth signal
    Returns:
        scalar loss (higher is worse, so we return negative SI-SNR)
    """
    # Zero-mean
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)

    # Project estimate onto target direction
    dot = (estimate * target).sum(dim=-1, keepdim=True)
    target_energy = (target ** 2).sum(dim=-1, keepdim=True) + eps
    proj = dot / target_energy * target

    noise = estimate - proj
    snr = (proj ** 2).sum(dim=-1) / ((noise ** 2).sum(dim=-1) + eps)
    values = 10 * torch.log10(snr + eps)
    values = values.clamp(min=-clamp_db, max=clamp_db)
    valid = target.pow(2).mean(dim=-1) > eps
    if valid.any():
        return values[valid].mean()
    return estimate.sum() * 0.0


def si_snr_loss(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative SI-SNR; lower is better."""
    return -si_snr(estimate, target, eps=eps)


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution spectral delta loss with cached Hann windows."""

    def __init__(
        self,
        n_ffts: list = [512, 1024, 2048],
        hop_lengths: list = [128, 256, 512],
        win_lengths: list = [512, 1024, 2048],
    ):
        super().__init__()
        self.n_ffts = n_ffts
        self.hop_lengths = hop_lengths
        self.win_lengths = win_lengths
        for win in win_lengths:
            self.register_buffer(f"window_{win}", torch.hann_window(win))

    def forward(self, estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total_loss = 0.0
        for n_fft, hop, win in zip(self.n_ffts, self.hop_lengths, self.win_lengths):
            window = getattr(self, f"window_{win}")
            est_spec = torch.stft(
                estimate, n_fft=n_fft, hop_length=hop, win_length=win,
                window=window, return_complex=True,
            )
            tgt_spec = torch.stft(
                target, n_fft=n_fft, hop_length=hop, win_length=win,
                window=window, return_complex=True,
            )

            # Log-magnitude (numerically stable)
            est_mag = torch.log1p(torch.abs(est_spec))
            tgt_mag = torch.log1p(torch.abs(tgt_spec))

            # Magnitude loss
            mag_loss = F.l1_loss(est_mag, tgt_mag)

            # Delta loss (temporal first-order difference)
            est_delta = est_mag[..., 1:] - est_mag[..., :-1]
            tgt_delta = tgt_mag[..., 1:] - tgt_mag[..., :-1]
            delta_loss = F.l1_loss(est_delta, tgt_delta)

            total_loss = total_loss + mag_loss + delta_loss

        return total_loss / len(self.n_ffts)


class LUSeeLLoss(nn.Module):
    """Combined loss for LUSEEL visual-only binaural model.

    L_total = L_SI-SNR + lambda_freq * L_STFT + lambda_doa * L_KL(DoA)
              + lambda_spatial_template * L_template
              + lambda_doa_reliability * L_verify
    """

    def __init__(
        self,
        lambda_si_snr: float = 1.0,
        lambda_freq: float = 1.0,
        lambda_doa: float = 0.1,
        lambda_spatial_template: float = 0.0,
        lambda_doa_reliability: float = 0.0,
        doa_num_bins: int = 360,
        doa_sigma: float = 5.0,
    ):
        super().__init__()
        self.lambda_si_snr = lambda_si_snr
        self.lambda_freq = lambda_freq
        self.lambda_doa = lambda_doa
        self.lambda_spatial_template = lambda_spatial_template
        self.lambda_doa_reliability = lambda_doa_reliability
        self.doa_num_bins = doa_num_bins
        self.doa_sigma = doa_sigma
        self.freq_loss = MultiResolutionSTFTLoss()

    def forward(
        self,
        estimate: torch.Tensor,
        target: torch.Tensor,
        doa_pred: Optional[torch.Tensor],
        doa_gt_deg: torch.Tensor,
        spatial_template_loss: Optional[torch.Tensor] = None,
        doa_reliability_logits: Optional[torch.Tensor] = None,
        doa_reliability_target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute total loss.

        Args:
            estimate: [B, 2, T] extracted binaural signal
            target: [B, 2, T] ground-truth binaural signal
            doa_pred: [B, 360] unnormalized DoA logits
            doa_gt_deg: [B] ground-truth azimuth in degrees (0-360)
        Returns:
            scalar total loss suitable for backward()
        """
        # ── Audio losses (per-channel) ──
        if self.lambda_si_snr != 0.0:
            si_snr_L = si_snr_loss(estimate[:, 0], target[:, 0])
            si_snr_R = si_snr_loss(estimate[:, 1], target[:, 1])
            si_snr = (si_snr_L + si_snr_R) / 2
        else:
            # Keep SI-SNR visible in logs/validation, but do not backpropagate it.
            with torch.no_grad():
                si_snr_L = si_snr_loss(estimate[:, 0], target[:, 0])
                si_snr_R = si_snr_loss(estimate[:, 1], target[:, 1])
                si_snr_metric = (si_snr_L + si_snr_R) / 2
            si_snr = estimate.sum() * 0.0 + si_snr_metric.detach()

        if self.lambda_freq != 0.0:
            freq_L = self.freq_loss(estimate[:, 0], target[:, 0])
            freq_R = self.freq_loss(estimate[:, 1], target[:, 1])
            freq_loss = (freq_L + freq_R) / 2
        else:
            freq_loss = estimate.new_zeros(())

        # ── DoA loss: normalized circular soft target + KL divergence ──
        if doa_pred is None:
            if self.lambda_doa != 0.0:
                raise ValueError("DoA prediction is disabled but lambda_doa is non-zero")
            doa_loss = estimate.new_zeros(())
        else:
            bins = torch.arange(
                self.doa_num_bins, device=doa_pred.device, dtype=torch.float32
            )
            doa_gt_expanded = doa_gt_deg.unsqueeze(1)
            diff = bins.unsqueeze(0) - doa_gt_expanded
            diff = torch.remainder(diff + 180.0, 360.0) - 180.0
            target_dist = torch.exp(-0.5 * (diff / self.doa_sigma) ** 2)
            target_dist = target_dist / target_dist.sum(dim=-1, keepdim=True)
            doa_loss = F.kl_div(
                F.log_softmax(doa_pred, dim=-1),
                target_dist.to(dtype=doa_pred.dtype),
                reduction="batchmean",
            )

        if spatial_template_loss is None:
            spatial_template_loss = estimate.new_zeros(())
        if doa_reliability_logits is None or doa_reliability_target is None:
            reliability_loss = estimate.new_zeros(())
        else:
            reliability_loss = F.binary_cross_entropy_with_logits(
                doa_reliability_logits, doa_reliability_target.to(doa_reliability_logits.dtype)
            )

        total = (
            self.lambda_si_snr * si_snr
            + self.lambda_freq * freq_loss
            + self.lambda_doa * doa_loss
            + self.lambda_spatial_template * spatial_template_loss
            + self.lambda_doa_reliability * reliability_loss
        )

        self.last_si_snr_loss = si_snr.detach()
        self.last_si_snr = (-si_snr).detach()
        self.last_freq = freq_loss.detach()
        self.last_doa = doa_loss.detach()
        self.last_spatial_template = spatial_template_loss.detach()
        self.last_reliability = reliability_loss.detach()

        return total
