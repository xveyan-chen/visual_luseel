from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from configs.config import DoAConfig


class GCCPHATEncoder(nn.Module):
    """Compute GCC-PHAT features from binaural mixture.

    GCC-PHAT(x_L, x_R)[tau, f] = IFFT{ STFT(x_L) * conj(STFT(x_R)) / |STFT(x_L) * conj(STFT(x_R))| }

    We compute it per frequency bin and keep the cross-correlation lags
    centered around tau=0, giving a feature of shape [B, 2*max_tau+1, F, T].
    For simplicity and matching the paper's [B, 257, T'] format, we use the
    cross-spectrum phase as the GCC-PHAT representation (equivalent for DoA).

    Args:
        n_fft: FFT size
        hop_length: STFT hop
        max_tau: max lag in samples for cross-correlation
    """

    def __init__(self, n_fft: int = 512, hop_length: int = 160, max_tau: int = 64):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.max_tau = max_tau  # in samples
        self.freq_bins = n_fft // 2 + 1  # 257

    def forward(self, binaural: torch.Tensor) -> torch.Tensor:
        """Compute GCC-PHAT features.

        Args:
            binaural: [B, 2, T] L/R binaural mixture
        Returns:
            gcc_feat: [B, n_fft] generalized cross-correlation lags
        """
        x_L = binaural[:, 0]  # [B, T]
        x_R = binaural[:, 1]  # [B, T]

        # STFT
        stft_L = torch.stft(
            x_L, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=torch.hann_window(self.n_fft, device=x_L.device),
            return_complex=True
        )  # [B, F, T']
        stft_R = torch.stft(
            x_R, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=torch.hann_window(self.n_fft, device=x_R.device),
            return_complex=True
        )  # [B, F, T']

        # Cross-spectrum
        cross = stft_L * torch.conj(stft_R)  # [B, F, T']

        # GCC-PHAT: normalize by magnitude
        cross_phat = cross / (torch.abs(cross) + 1e-8)  # [B, F, T']

        # Average the normalized cross spectrum over time, then transform to
        # lag space. This is GCC-PHAT; returning cross-spectrum real/imaginary
        # values directly (the old behavior) was not GCC.
        cross_phat = cross_phat.mean(dim=-1)
        gcc = torch.fft.irfft(cross_phat, n=self.n_fft, dim=1)
        return torch.roll(gcc, shifts=self.n_fft // 2, dims=1)


class FDoAEncoder(nn.Module):
    """F-DoA encoder: processes projected block outputs + GCC-PHAT.

    Paper config (corrected for 3 blocks, NOT per-block 1DConv):
        - Input: 814 (300 from projected 3-block outputs + 514 from GCC-PHAT)
        - Layer 1: 814 → 512, kernel=1
        - Layer 2: 512 → 256, kernel=1
        - Layer 3: 256 → 1, kernel=1
        - ReLU + Dropout(0.1) between layers
    """

    def __init__(
        self,
        id_conv_total: int = 500,  # 5 * 100
        hidden1: int = 512,
        hidden2: int = 256,
        output: int = 1,
    ):
        super().__init__()
        # Input = concatenated ID conv features + GCC-PHAT along channel dim
        input_dim = id_conv_total

        self.conv1 = nn.Conv1d(input_dim, hidden1, kernel_size=1)
        self.conv2 = nn.Conv1d(hidden1, hidden2, kernel_size=1)
        self.conv3 = nn.Conv1d(hidden2, output, kernel_size=1)
        self.act = nn.LeakyReLU(0.2, True)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: [B, input_dim, L] concatenated features
        Returns:
            [B, output, L_compressed]
        """
        x = self.dropout(self.act(self.conv1(x)))
        x = self.dropout(self.act(self.conv2(x)))
        x = self.conv3(x)
        return x


class DoADecoder(nn.Module):
    """DoA decoder: MLP from compressed features to 360-bin logits.

    Paper config:
        - Input: 888
        - 6 linear layers: 888→1024→1024→1024→1024→1024→360
        - BN + ReLU + Dropout(0.1) between layers
        - Raw logits at output; normalization belongs to loss/inference
    """

    def __init__(self, input_dim: int = 888, hidden_dim: int = 1024, num_layers: int = 6, num_bins: int = 360):
        super().__init__()
        self.num_bins = num_bins
        layers = []
        for i in range(num_layers - 1):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
        # Output layer
        layers.append(nn.Linear(hidden_dim, num_bins))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: [B, input_dim] flattened features
        Returns:
            [B, num_bins] unnormalized DoA logits
        """
        return self.mlp(x)


class DoAModule(nn.Module):
    """Complete DoA estimation module.

    Data flow (per paper, NO per-block 1DConv):
        1. Collect 3 raw F-stream SA outputs from 3 blocks: [f1, f2, f3]
           each [B, 512, T']
        2. Concatenate → [B, 1536, T']
        3. Single projection (1D Conv) → [B, 300, T']
           (This is the "1D Conv" in the paper, NOT per-block)
        4. GCC-PHAT from binaural → [B, 514, T'] → interpolate to T'
        5. Concat → [B, 814, T']
        6. F-DoA encoder → [B, 1, T_c] (compressed)
        7. Flatten + concat with GCC-PHAT (averaged) → [B, T_c + 514]
        8. DoA decoder MLP → [B, 360]
    """

    def __init__(self, config: DoAConfig, feature_dim: int = 512):
        super().__init__()
        self.config = config
        self.feature_mode = getattr(config, "feature_mode", "f_gcc")
        self.stopgrad_f = getattr(config, "stopgrad_f", False)
        if self.feature_mode not in {"f_gcc", "f_only", "gcc_only"}:
            raise ValueError(f"Unknown DoA feature mode: {self.feature_mode}")

        self.feature_dim = feature_dim
        self.f_doa_projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(config.spectral_positions, 100, kernel_size=1),
                nn.LeakyReLU(0.2, True),
            )
            for _ in range(5)
        ])

        # GCC-PHAT encoder (outputs 2*257=514 channels)
        self.gcc_phat_encoder = GCCPHATEncoder(
            n_fft=(config.gcc_phat_freq_bins - 1) * 2,  # 512
            hop_length=160,
        )
        # F-DoA encoder: 500 → 512 → 256 → 1
        self.f_doa_encoder = FDoAEncoder(
            id_conv_total=config.f_doa_input,
            hidden1=config.f_doa_hidden1,
            hidden2=config.f_doa_hidden2,
            output=config.f_doa_output,
        )

        # Build before the optimizer is created so these parameters are
        # trainable and checkpoint loading is deterministic.
        self.doa_decoder = DoADecoder(
            input_dim=feature_dim + config.gcc_lags,
            hidden_dim=self.config.doa_mlp_hidden,
            num_layers=self.config.doa_mlp_layers,
            num_bins=self.config.num_bins,
        )

    def forward(
        self,
        block_outputs: list,
        binaural_mixture: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute DoA likelihood.

        Args:
            block_outputs: list of 3 tensors, each [B, 512, T']
                Order: [f1, f2, f3] from 3 SignalExtractor blocks
                (raw SA outputs, NOT per-block 1DConv)
            binaural_mixture: [B, 2, T] raw binaural waveform
        Returns:
            doa_pred: [B, 360] unnormalized DoA logits
        """
        assert len(block_outputs) == 5, f"Expected 5 block outputs, got {len(block_outputs)}"

        # stopgrad is applied at the interface between the extraction backbone
        # and DoA branch. The F projection/encoder and decoder still train.
        if self.stopgrad_f:
            block_outputs = [feature.detach() for feature in block_outputs]

        # ── Step 1-3: Concatenate 3 block outputs + single projection ──
        projected = []
        for projection, feature in zip(self.f_doa_projections, block_outputs):
            if feature.shape[-1] != self.config.spectral_positions:
                feature = F.adaptive_avg_pool1d(
                    feature, self.config.spectral_positions
                )
            # HTDemucs: [B, feature_dim, spectral_positions]. LuSeeL's
            # reported 1256->100 Conv projects spectral positions, leaving
            # the 384-dimensional Transformer representation as sequence.
            feature = feature.transpose(1, 2)
            projected.append(projection(feature))
        f_doa_input = torch.cat(projected, dim=1)  # [B, 500, feature_dim]

        # ── Step 4: GCC-PHAT ──
        gcc_feat = self.gcc_phat_encoder(binaural_mixture)  # [B, 512]
        if gcc_feat.shape[-1] != self.config.gcc_lags:
            start = (gcc_feat.shape[-1] - self.config.gcc_lags) // 2
            gcc_feat = gcc_feat[:, start : start + self.config.gcc_lags]

        # ── Step 6: F-DoA encoder ──
        f_doa_compressed = self.f_doa_encoder(f_doa_input)  # [B, 1, T_c]

        # ── Step 7: Flatten and concatenate with GCC-PHAT (averaged over time) ──
        f_doa_flat = f_doa_compressed.flatten(1)
        # Zero ablations preserve the full 888-dimensional decoder input and
        # every module/parameter, making model capacity identical across runs.
        if self.feature_mode == "f_only":
            gcc_feat = torch.zeros_like(gcc_feat)
        elif self.feature_mode == "gcc_only":
            f_doa_flat = torch.zeros_like(f_doa_flat)
        doa_feat = torch.cat([f_doa_flat, gcc_feat], dim=1)  # [B, 888]

        # ── Step 8: DoA decoder ──
        doa_pred = self.doa_decoder(doa_feat)  # [B, 360]

        if return_features:
            return doa_pred, doa_feat
        return doa_pred
