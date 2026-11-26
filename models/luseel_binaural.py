"""
LUSEEL Visual-Only Binaural Model (PyTorch implementation).

Paper: "Listen with Your Eyes: Visual-Only Binaural Audio Generation"
(ICCV 2025)

Architecture overview:
  1. VisualEncoder: mouth_roi + id_frame → [B, 640, T']
  2. Hybrid Audio Encoder: binaural STFT F-stream + waveform T-stream
  3. Signal Extractor:
       - FiLM layers condition F-stream and T-stream on visual features
       - 5 blocks: SA → Cross → SA → Cross → SA
       - F-stream has 1DConv after each block (for DoA)
       - T-stream feeds back into F-stream via Cross-Attn
  4. Decoders: complex F masks + time-domain residual, summed as waveform
  5. DoA Module: intermediate features + binaural → [B, 360] azimuth

Outputs:
  est_spec: [B, 2, 257, T'] (L, R estimated spectrograms)
  doa_pred: [B, 360]
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import Config
from .visual_encoder import VisualEncoder
from .doa_module import DoAModule
from .spatial_refiner import PosteriorGuidedSpatialRefiner
from .decoder_spatial_adapter import DecoderSpatialAdapter
from .doa_reliability import DoAReliabilityHead
from .visual_htdemucs import VisualHTDemucs


class DoAFeedbackAdapter(nn.Module):
    """FiLM-modulate decoder inputs with a full circular DoA posterior.

    The final projection is initialized to zero, so adding this adapter starts
    exactly from the no-feedback network instead of perturbing a pretrained
    extractor before the adapter has learned how to use spatial information.
    """

    def __init__(self, num_bins: int, feature_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.feature_dim = feature_dim
        self.net = nn.Sequential(
            nn.Linear(num_bins, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim * 4),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        frequency_sequence: torch.Tensor,
        time_sequence: torch.Tensor,
        posterior: torch.Tensor,
    ) -> tuple:
        gamma_f, beta_f, gamma_t, beta_t = self.net(posterior).chunk(4, dim=-1)
        frequency_sequence = (
            frequency_sequence * (1.0 + gamma_f.unsqueeze(1))
            + beta_f.unsqueeze(1)
        )
        time_sequence = (
            time_sequence * (1.0 + gamma_t.unsqueeze(1))
            + beta_t.unsqueeze(1)
        )
        return frequency_sequence, time_sequence


# ---------------------------------------------------------------------------
# Self-Attention block (operates on [B, C, L] treated as sequence of length L)
# ---------------------------------------------------------------------------
class SelfAttention(nn.Module):
    """Multi-head self-attention over the temporal dimension.

    Input:  [B, C, L]  (L = time frames)
    Output: [B, C, L]
    """

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: [B, C, L]
        Returns:
            [B, C, L]
        """
        B, C, L = x.shape
        # [B, L, C] for linear projection
        x_t = x.transpose(1, 2)  # [B, L, C]
        qkv = self.qkv(x_t).reshape(B, L, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, L, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, heads, L, L]
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().reshape(B, L, C)  # [B, L, C]
        out = self.proj(out).transpose(1, 2)  # [B, C, L]
        return out


# ---------------------------------------------------------------------------
# Cross-Attention block: T-stream queries F-stream
# ---------------------------------------------------------------------------
class CrossAttention(nn.Module):
    """Cross-attention: T-stream queries, F-stream keys/values.

    This implements the paper's "cross-attention" where the temporal stream
    attends to the frequency stream to recover spatial cues.

    Input:
        t_feat: [B, C, L_t]  T-stream (query)
        f_feat: [B, C, L_f]  F-stream (key/value)
    Output:
        [B, C, L_t]
    """

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, t_feat: torch.Tensor, f_feat: torch.Tensor) -> torch.Tensor:
        """Args:
            t_feat: [B, C, L_t]
            f_feat: [B, C, L_f]
        Returns:
            [B, C, L_t]
        """
        B, C, L_t = t_feat.shape
        L_f = f_feat.shape[-1]

        q = self.q_proj(t_feat.transpose(1, 2)).reshape(B, L_t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(f_feat.transpose(1, 2)).reshape(B, L_f, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(f_feat.transpose(1, 2)).reshape(B, L_f, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().reshape(B, L_t, C)
        out = self.proj(out).transpose(1, 2)  # [B, C, L_t]
        return out


# ---------------------------------------------------------------------------
# Audio Encoder: binaural waveform → per-channel STFT features
# ---------------------------------------------------------------------------
class AudioEncoder(nn.Module):
    """Hybrid binaural encoder with frequency- and time-domain paths."""

    def __init__(self, n_fft: int = 512, hop_length: int = 160, out_dim: int = 512):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.freq_bins = n_fft // 2 + 1  # 257

        # F path: L/R real and imaginary STFT components are encoded jointly.
        self.freq_encoder = nn.Sequential(
            nn.Conv1d(self.freq_bins * 4, out_dim, kernel_size=1),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
        )

        # T path: four convolutional stages with an overall stride of 160,
        # matching the STFT hop size used by the frequency path.
        channels = [2, 64, 128, 256, out_dim]
        strides = [4, 4, 5, 2]
        time_layers = []
        for in_ch, out_ch, stride in zip(channels[:-1], channels[1:], strides):
            time_layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=stride, stride=stride),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
            ])
        self.time_encoder = nn.Sequential(*time_layers)

    def forward(self, binaural: torch.Tensor) -> tuple:
        """Args:
            binaural: [B, 2, T] L/R waveform
        Returns:
            freq_feat, time_feat: dual-domain features [B, 512, L]
        """
        x_L = binaural[:, 0]  # [B, T]
        x_R = binaural[:, 1]  # [B, T]

        def channel_stft(x):
            stft = torch.stft(
                x, n_fft=self.n_fft, hop_length=self.hop_length,
                win_length=self.n_fft, return_complex=True,
                window=torch.hann_window(self.n_fft, device=x.device),
            )  # [B, F, T']
            return stft

        stft_L = channel_stft(x_L)
        stft_R = channel_stft(x_R)
        freq_input = torch.cat(
            [stft_L.real, stft_L.imag, stft_R.real, stft_R.imag], dim=1
        )
        freq_feat = self.freq_encoder(freq_input)
        time_feat = self.time_encoder(binaural)
        return freq_feat, time_feat


class TimeAudioDecoder(nn.Module):
    """Four-stage time-domain decoder paired with ``AudioEncoder``."""

    def __init__(self, dim: int = 512):
        super().__init__()
        channels = [dim, 256, 128, 64, 2]
        strides = [2, 5, 4, 4]
        layers = []
        for i, (in_ch, out_ch, stride) in enumerate(
            zip(channels[:-1], channels[1:], strides)
        ):
            conv = nn.ConvTranspose1d(
                in_ch, out_ch, kernel_size=stride, stride=stride
            )
            layers.append(conv)
            if i < len(strides) - 1:
                layers.extend([nn.BatchNorm1d(out_ch), nn.GELU()])
        self.net = nn.Sequential(*layers)
        # Frequency path begins as identity; the T path begins as zero residual.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, output_length: int) -> torch.Tensor:
        x = self.net(x)
        if x.shape[-1] != output_length:
            x = F.interpolate(x, size=output_length, mode="linear", align_corners=False)
        return x


# ---------------------------------------------------------------------------
# Signal Extractor: the core FiLM-conditioned transformer blocks
# Following paper figure exactly: F-stream has SA→Cross→SA→Cross→SA
# (5 attention outputs), each followed by 1DConv. T-stream matches F-stream.
# ---------------------------------------------------------------------------
class SignalExtractor(nn.Module):
    """Signal Extractor with FiLM-conditioned SA + symmetric Cross-Attn blocks.

    Paper structure (3 blocks, NOT 5):
      Each block: FiLM(v_i) → SA(T) → SA(F) → Cross(T↔F)

      visual: [B, 640, T_v] → pooled → [B, 640] → per-block projection → v_i

      Block i (i=1,2,3):
        T: T_i = FiLM(v_i)(T_{i-1}) → SA(T) → T_i'
        F: F_i = FiLM(v_i)(F_{i-1}) → SA(F) → F_i'
        Cross: F_i'' = F_i' + CrossAttn(Q=F_i', K=T_i', V=T_i')
               T_i'' = T_i' + CrossAttn(Q=T_i', K=F_i', V=F_i')

    Final outputs:
      f_stream: [B, 512, T']  (after block 3 SA, used for mask estimation + DoA)
      t_stream: [B, 512, T']  (after block 3 SA, used for mask estimation)
      intermediates: list of 3 F-stream features after each block
                     (raw SA outputs, for DoA module: [f1, f2, f3])
    """

    def __init__(self, dim: int = 512, num_heads: int = 8, num_blocks: int = 3, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_blocks = num_blocks

        # Multi-layer conditioning: each block has its own visual projection
        self.visual_proj_f = nn.ModuleList([
            nn.Conv1d(640, 640, kernel_size=1) for _ in range(num_blocks)
        ])
        self.visual_proj_t = nn.ModuleList([
            nn.Conv1d(640, 640, kernel_size=1) for _ in range(num_blocks)
        ])

        # FiLM: per-block gamma/beta generation from projected visual
        self.film_f = nn.ModuleList([
            nn.Conv1d(640, dim * 2, kernel_size=1)
            for _ in range(num_blocks)
        ])
        self.film_t = nn.ModuleList([
            nn.Conv1d(640, dim * 2, kernel_size=1)
            for _ in range(num_blocks)
        ])
        for layer in list(self.film_f) + list(self.film_t):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        # Self-Attention for each stream (3 per stream)
        self.sa_f = nn.ModuleList([SelfAttention(dim, num_heads, dropout) for _ in range(num_blocks)])
        self.sa_t = nn.ModuleList([SelfAttention(dim, num_heads, dropout) for _ in range(num_blocks)])

        # Symmetric Cross-Attention: both F→T and T→F (all 3 blocks)
        self.cross_f_to_t = nn.ModuleList([CrossAttention(dim, num_heads, dropout) for _ in range(num_blocks)])
        self.cross_t_to_f = nn.ModuleList([CrossAttention(dim, num_heads, dropout) for _ in range(num_blocks)])

        # LayerNorm + Dropout for each stream after SA
        self.ln_f = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_blocks)])
        self.ln_t = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_blocks)])
        self.drop = nn.Dropout(dropout)

    def forward(self, f_init: torch.Tensor, t_init: torch.Tensor, visual: torch.Tensor):
        """Args:
            f_init: [B, 512, T']  F-stream initial features
            t_init: [B, 512, T']  T-stream initial features
            visual: [B, 640, T_v] visual features
        Returns:
            f_stream: [B, 512, T']  final F-stream (after block 3 SA)
            t_stream: [B, 512, T']  final T-stream (after block 3 SA)
      intermediates: list of 5 × [B, 512, T'] (3 SA + 2 cross outputs)
        """
        f = f_init
        t = t_init
        intermediates = []

        for i in range(self.num_blocks):
            # ── Multi-layer visual conditioning ──
            visual_f = F.interpolate(
                visual, size=f.shape[-1], mode="linear", align_corners=False
            )
            visual_t = F.interpolate(
                visual, size=t.shape[-1], mode="linear", align_corners=False
            )
            v_f = self.visual_proj_f[i](visual_f)
            v_t = self.visual_proj_t[i](visual_t)

            # ── T-stream: FiLM → SA ──
            gamma_t, beta_t = self.film_t[i](v_t).chunk(2, dim=1)
            t = (1.0 + gamma_t) * t + beta_t
            t = self.ln_t[i](t.transpose(1, 2)).transpose(1, 2)
            t_sa = self.sa_t[i](t)
            t = self.drop(t_sa) + t

            # ── F-stream: FiLM → SA ──
            gamma_f, beta_f = self.film_f[i](v_f).chunk(2, dim=1)
            f = (1.0 + gamma_f) * f + beta_f
            f = self.ln_f[i](f.transpose(1, 2)).transpose(1, 2)
            f_sa = self.sa_f[i](f)
            f = self.drop(f_sa) + f

            # The paper uses all three spectral self-attention outputs and
            # both cross-attention outputs for localization (5 total).
            intermediates.append(f)

            # ── Symmetric Cross-Attn ──
            if i < self.num_blocks - 1:
                f_before_cross = f
                t_before_cross = t
                f = f_before_cross + self.cross_f_to_t[i](f_before_cross, t_before_cross)
                t = t_before_cross + self.cross_t_to_f[i](t_before_cross, f_before_cross)
                intermediates.append(f)

        return f, t, intermediates


# ---------------------------------------------------------------------------
# Mask Estimator: from F/T streams to complex spectrogram mask
# ---------------------------------------------------------------------------
class MaskEstimator(nn.Module):
    """Estimate complex spectrogram mask from F and T streams.

    Paper approach (simplified for visual-only):
        Concat F-stream + T-stream → project → sigmoid → mask magnitude
        Phase is taken from mixture (classical ISTFT reconstruction).

    Output mask: [B, 2, 2, F, T'] where dim=1 is ear (0=L, 1=R),
                 dim=2 is complex (0=real, 1=imag).
                 Each ear gets its OWN mask, enabling spatial cues.
    """

    def __init__(self, dim: int = 512, freq_bins: int = 257):
        super().__init__()
        self.freq_bins = freq_bins

        # Shared feature extraction: F + T streams → shared representation
        self.shared = nn.Sequential(
            nn.Conv1d(dim * 2, dim, kernel_size=1),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
        )

        # Separate mask heads for Left and Right ear
        # Each outputs [B, 2, F, T'] (real + imag mask)
        self.mask_head_L = nn.Conv1d(dim, freq_bins * 2, kernel_size=1)
        self.mask_head_R = nn.Conv1d(dim, freq_bins * 2, kernel_size=1)

        # A complex ratio mask must represent negative real/imaginary values.
        # Initialize both ears as the identity mask (1 + 0j), which is a much
        # safer starting point than the previous sigmoid mask (0.5 + 0.5j).
        identity_logit = math.atanh(0.5)  # 2*tanh(x) == 1
        for head in (self.mask_head_L, self.mask_head_R):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            with torch.no_grad():
                head.bias[:freq_bins].fill_(identity_logit)

    def forward(self, f_stream: torch.Tensor, t_stream: torch.Tensor) -> torch.Tensor:
        """Args:
            f_stream: [B, 512, T']
            t_stream: [B, 512, T']
        Returns:
            mask: [B, 2, 2, F, T']  (ear=0:L, ear=1:R; complex=0:real, 1:imag)
        """
        if t_stream.shape[-1] != f_stream.shape[-1]:
            t_stream = F.interpolate(
                t_stream, size=f_stream.shape[-1], mode="linear", align_corners=False
            )
        x = torch.cat([f_stream, t_stream], dim=1)  # [B, 1024, T']
        shared_feat = self.shared(x)  # [B, 512, T']

        # Independent masks for each ear
        mask_L = 2.0 * torch.tanh(self.mask_head_L(shared_feat))
        mask_R = 2.0 * torch.tanh(self.mask_head_R(shared_feat))

        B = shared_feat.shape[0]
        # Each head outputs [B, 2*F, T'] → reshape to [B, 2, F, T'] (dim=1 = complex: 0=real, 1=imag)
        mask_L = mask_L.view(B, 2, self.freq_bins, -1)   # [B, 2, F, T']
        mask_R = mask_R.view(B, 2, self.freq_bins, -1)    # [B, 2, F, T']

        # Stack: [B, 2, 2, F, T'] — dim=1: ear (0=L, 1=R)
        mask = torch.stack([mask_L, mask_R], dim=1)       # [B, 2, 2, F, T']
        return mask


# ---------------------------------------------------------------------------
# Main Model
# ---------------------------------------------------------------------------
class LUSEELBinaural(nn.Module):
    """LUSEEL Visual-Only Binaural Audio Generation Model.

    Forward pass data flow:
        1. VisualEncoder: mouth_roi + id_frame → visual [B, 640, T_v]
        2. AudioEncoder: binaural [B, 2, T] → feat_L, feat_R [B, 512, T']
        3. SignalExtractor:
            f_init = feat_L (use left channel as F-stream init)
            t_init = feat_R (use right channel as T-stream init)
            → f_stream, t_stream, intermediates
        4. MaskEstimator: f_stream + t_stream → mask [B, 2, 257, T']
        5. Apply mask to mixture STFT → est_spec [B, 2, 257, T']
        6. DoAModule: intermediates + binaural → doa_pred [B, 360]

    Args:
        config: Config object with all hyperparameters
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.backend = config.encoder.backend
        self.doa_enabled = getattr(config.doa, "enabled", True)
        self.doa_feedback_mode = getattr(config.doa, "feedback_mode", "none")
        self.spatial_refiner_mode = getattr(config.doa, "spatial_refiner_mode", "none")
        self.decoder_spatial_mode = getattr(config.doa, "decoder_spatial_mode", "none")
        self.decoder_spatial_reliability_gating = getattr(
            config.doa, "decoder_spatial_reliability_gating", False
        )
        if self.doa_feedback_mode not in {"none", "gt", "wrong", "predicted"}:
            raise ValueError(f"Unknown DoA feedback mode: {self.doa_feedback_mode}")
        if self.spatial_refiner_mode not in {"none", "gt", "wrong", "predicted"}:
            raise ValueError(f"Unknown spatial refiner mode: {self.spatial_refiner_mode}")
        if self.decoder_spatial_mode not in {"none", "uniform", "gt", "wrong", "predicted"}:
            raise ValueError(f"Unknown decoder spatial mode: {self.decoder_spatial_mode}")
        if self.doa_feedback_mode != "none" and not self.doa_enabled:
            raise ValueError("DoA feedback requires the DoA branch to be enabled")
        if self.spatial_refiner_mode != "none" and not self.doa_enabled:
            raise ValueError("Spatial refinement requires the DoA branch to be enabled")
        if self.decoder_spatial_mode != "none" and not self.doa_enabled:
            raise ValueError("Decoder spatial adaptation requires the DoA branch to be enabled")
        if self.decoder_spatial_reliability_gating and self.decoder_spatial_mode != "predicted":
            raise ValueError("DoA self-verification requires predicted decoder spatial adaptation")
        active_feedback = sum(mode != "none" for mode in (
            self.doa_feedback_mode, self.spatial_refiner_mode, self.decoder_spatial_mode
        ))
        if active_feedback > 1:
            raise ValueError("Use only one DoA feedback mechanism per run")

        # ── Sub-modules ──
        self.visual_encoder = VisualEncoder(
            mouth_crop_size=config.visual.mouth_crop_size,
            id_embed_dim=config.visual.identity_embed_dim,
            output_dim=config.visual.visual_embed_dim,
            mouth_tcn_hidden=config.visual.mouth_tcn_hidden,
            mouth_tcn_layers=config.visual.mouth_tcn_layers,
            mouth_tcn_kernel=config.visual.mouth_tcn_kernel,
            mouth_tcn_dropout=config.visual.mouth_tcn_dropout,
            use_identity=getattr(config.visual, "use_identity", True),
            use_lip=getattr(config.visual, "use_lip", True),
        )

        if self.backend == "htdemucs":
            ht = config.htdemucs
            self.htdemucs = VisualHTDemucs(
                visual_dim=config.visual.visual_embed_dim,
                sample_rate=config.audio.sample_rate,
                segment_seconds=config.train.clip_length,
                channels=ht.channels,
                growth=ht.growth,
                depth=ht.depth,
                nfft=ht.nfft,
                transformer_layers=ht.transformer_layers,
                transformer_heads=ht.transformer_heads,
                transformer_dropout=ht.transformer_dropout,
            )
            if self.doa_enabled:
                self.doa_module = DoAModule(
                    config.doa, feature_dim=ht.transformer_dim
                )
            if self.doa_feedback_mode != "none":
                self.doa_feedback_adapter = DoAFeedbackAdapter(
                    num_bins=config.doa.num_bins,
                    feature_dim=ht.transformer_dim,
                    hidden_dim=config.doa.feedback_hidden,
                )
            if self.spatial_refiner_mode != "none":
                self.spatial_refiner = PosteriorGuidedSpatialRefiner(
                    num_bins=config.doa.num_bins,
                    channels=config.doa.spatial_refiner_channels,
                    n_fft=config.doa.spatial_refiner_nfft,
                    hop_length=config.doa.spatial_refiner_hop,
                    residual_scale=config.doa.spatial_refiner_residual_scale,
                )
            if self.decoder_spatial_mode != "none":
                self.decoder_spatial_adapter = DecoderSpatialAdapter(
                    num_bins=config.doa.num_bins,
                    feature_dim=ht.transformer_dim,
                    hidden_channels=config.doa.decoder_spatial_channels,
                    n_fft=config.doa.decoder_spatial_nfft,
                    hop_length=config.doa.decoder_spatial_hop,
                    residual_scale=config.doa.decoder_spatial_residual_scale,
                    confidence_gating=config.doa.decoder_spatial_confidence_gating,
                )
                if self.decoder_spatial_reliability_gating:
                    self.doa_reliability_head = DoAReliabilityHead(
                        num_bins=config.doa.num_bins,
                        doa_feature_dim=config.doa.doa_mlp_input,
                        hidden_dim=config.doa.reliability_hidden,
                    )
            self.n_fft = ht.nfft
            self.hop_length = ht.nfft // 4
            self.win_length = ht.nfft
            return
        if self.backend != "legacy":
            raise ValueError(f"Unknown encoder backend: {self.backend}")

        self.audio_encoder = AudioEncoder(
            n_fft=config.audio.n_fft,
            hop_length=config.audio.hop_length,
            out_dim=config.encoder.audio_dim,
        )
        self.time_audio_decoder = TimeAudioDecoder(dim=config.encoder.audio_dim)

        self.signal_extractor = SignalExtractor(
            dim=config.encoder.audio_dim,
            num_heads=config.encoder.num_heads,
            num_blocks=config.encoder.num_extractor_blocks,  # 5 blocks = 5 SA + 4 Cross (no Cross after last)
            dropout=config.encoder.dropout,
        )

        self.mask_estimator = MaskEstimator(
            dim=config.encoder.audio_dim,
            freq_bins=config.audio.n_fft // 2 + 1,
        )

        if self.doa_enabled:
            self.doa_module = DoAModule(
                config.doa, feature_dim=config.encoder.audio_dim
            )

        # Store STFT parameters for reconstruction
        self.n_fft = config.audio.n_fft
        self.hop_length = config.audio.hop_length
        self.win_length = config.audio.win_length

    def forward(self, batch: dict) -> dict:
        """Forward pass.

        Args:
            batch: dict containing:
                'mouth_roi': [B, T_v, H, W]  grayscale mouth crops
                'id_frame':  [B, 3, H, W]    identity face frames
                'binaural':  [B, 2, T_audio] target clean binaural waveform
                'mixture':   [B, 2, T_audio] input binaural mixture (optional;
                             if not provided, binaural is used as both input and target)
                'doa_gt':    [B]             ground-truth azimuth (optional, for DoA loss)

        Returns:
            dict with keys:
                'est_spec': [B, 2, F, T']  (L, R)
                'est_wav':  [B, 2, T_audio] (L, R, same length as input via ISTFT)
                'visual':   [B, 640, T_v]
                'doa_pred': [B, 360]
                'f_intermediates': list of 5 × [B, 512, T'] for DoA
        """
        mouth_roi = batch['mouth_roi']
        id_frame = batch['id_frame']
        binaural = batch['binaural']

        # In spatial mixtures mode, 'mixture' is the input and 'binaural' is the target.
        # In legacy mode, 'binaural' serves as both.
        mixture = batch['mixture']

        # ── Step 1: Visual encoding ──
        visual = self.visual_encoder(mouth_roi, id_frame)  # [B, 640, T_v]

        if self.backend == "htdemucs":
            doa_holder = {}
            feedback_callback = None
            decoder_spatial_template_loss = mixture.new_zeros(())
            if self.doa_feedback_mode != "none":
                if "doa_gt" not in batch and self.doa_feedback_mode in {"gt", "wrong"}:
                    raise KeyError(
                        f"DoA feedback mode '{self.doa_feedback_mode}' requires batch['doa_gt']"
                    )

                def feedback_callback(intermediate_features, f_sequence, t_sequence, _freqs, _frames):
                    doa_logits = self.doa_module(intermediate_features, mixture)
                    doa_holder["logits"] = doa_logits
                    posterior = self._feedback_posterior(doa_logits, batch.get("doa_gt"))
                    doa_holder["posterior"] = posterior
                    return self.doa_feedback_adapter(
                        f_sequence, t_sequence, posterior
                    )

            if self.decoder_spatial_mode != "none":
                if "doa_gt" not in batch and self.decoder_spatial_mode in {"gt", "wrong"}:
                    raise KeyError(
                        f"Decoder spatial mode '{self.decoder_spatial_mode}' requires batch['doa_gt']"
                    )

                def decoder_callback(intermediate_features, f_sequence, t_sequence, freqs, frames):
                    if self.decoder_spatial_reliability_gating:
                        doa_logits, doa_features = self.doa_module(
                            intermediate_features, mixture, return_features=True
                        )
                    else:
                        doa_logits = self.doa_module(intermediate_features, mixture)
                    doa_holder["logits"] = doa_logits
                    posterior = self._posterior_for_mode(
                        self.decoder_spatial_mode, doa_logits, batch.get("doa_gt")
                    )
                    reliability = None
                    if self.decoder_spatial_reliability_gating:
                        verifier_posterior = posterior
                        predicted_bin = posterior.argmax(dim=-1).float()
                        angular_error = torch.remainder(
                            predicted_bin - batch["doa_gt"] + 180.0, 360.0
                        ) - 180.0
                        reliability_target = (angular_error.abs() <= 5.0).float()
                        if self.training:
                            mismatch = torch.rand_like(reliability_target) < self.config.doa.reliability_corrupt_probability
                            shifts = torch.randint(
                                30, self.config.doa.num_bins - 30,
                                (posterior.shape[0],), device=posterior.device,
                            )
                            indices = (
                                torch.arange(self.config.doa.num_bins, device=posterior.device)[None]
                                - shifts[:, None]
                            ).remainder(self.config.doa.num_bins)
                            corrupted = posterior.gather(1, indices)
                            verifier_posterior = torch.where(mismatch[:, None], corrupted, posterior)
                            reliability_target = torch.where(
                                mismatch, torch.zeros_like(reliability_target), reliability_target
                            )
                        doa_holder["reliability_logits"] = self.doa_reliability_head(
                            verifier_posterior.detach(), doa_features.detach()
                        )
                        doa_holder["reliability_target"] = reliability_target
                        reliability = torch.sigmoid(doa_holder["reliability_logits"])
                        posterior = verifier_posterior
                    doa_holder["posterior"] = posterior
                    modulated_f, modulated_t, template_loss = self.decoder_spatial_adapter(
                        f_sequence, t_sequence, posterior, mixture, freqs, frames, target=binaural,
                        reliability=reliability,
                    )
                    doa_holder["template_loss"] = template_loss
                    doa_holder["decoder_spatial_diagnostics"] = (
                        self.decoder_spatial_adapter.last_diagnostics
                    )
                    return modulated_f, modulated_t

                feedback_callback = decoder_callback

            est_wav, intermediates = self.htdemucs(
                mixture, visual, feedback_callback=feedback_callback
            )
            if self.doa_feedback_mode != "none" or self.decoder_spatial_mode != "none":
                doa_pred = doa_holder["logits"]
                doa_feedback = doa_holder["posterior"]
            else:
                doa_pred = (
                    self.doa_module(intermediates, mixture)
                    if self.doa_enabled else None
                )
                doa_feedback = None
            spatial_posterior = None
            spatial_template_loss = est_wav.new_zeros(())
            if self.decoder_spatial_mode != "none":
                spatial_posterior = doa_holder["posterior"]
                spatial_template_loss = doa_holder["template_loss"]
            if self.spatial_refiner_mode != "none":
                if doa_pred is None:
                    raise RuntimeError("Spatial refinement requires DoA logits")
                if "doa_gt" not in batch and self.spatial_refiner_mode in {"gt", "wrong"}:
                    raise KeyError(
                        f"Spatial refiner mode '{self.spatial_refiner_mode}' requires batch['doa_gt']"
                    )
                spatial_posterior = self._posterior_for_mode(
                    self.spatial_refiner_mode, doa_pred, batch.get("doa_gt")
                )
                est_wav, _, spatial_template_loss = self.spatial_refiner(
                    est_wav, mixture, spatial_posterior, target=binaural
                )
            specs = []
            window = torch.hann_window(
                self.win_length, device=est_wav.device, dtype=est_wav.dtype
            )
            for channel in range(2):
                specs.append(torch.stft(
                    est_wav[:, channel],
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    win_length=self.win_length,
                    window=window,
                    return_complex=True,
                ))
            return {
                "est_wav": est_wav,
                "est_spec": torch.stack(specs, dim=1),
                "visual": visual,
                "doa_pred": doa_pred,
                "doa_feedback": doa_feedback,
                "doa_feedback_mode": self.doa_feedback_mode,
                "spatial_refiner_posterior": spatial_posterior,
                "spatial_refiner_mode": self.spatial_refiner_mode,
                "decoder_spatial_mode": self.decoder_spatial_mode,
                "spatial_template_loss": spatial_template_loss,
                "doa_reliability_logits": doa_holder.get("reliability_logits"),
                "doa_reliability_target": doa_holder.get("reliability_target"),
                "decoder_spatial_diagnostics": doa_holder.get(
                    "decoder_spatial_diagnostics"
                ),
                "f_intermediates": intermediates,
            }

        # ── Step 2: Audio encoding (STFT on mixture) ──
        freq_feat, time_feat = self.audio_encoder(mixture)

        # ── Step 3: Signal extraction ──
        f_stream, t_stream, intermediates = self.signal_extractor(
            freq_feat, time_feat, visual
        )
        # f_stream: [B, 512, T']  (frequency-enhanced)
        # t_stream: [B, 512, T']  (temporal-enhanced, attends to F)
        # intermediates: list of 3 × [B, 512, T'] (F-stream SA outputs)

        # ── Step 4: Mask estimation ──
        mask = self.mask_estimator(f_stream, t_stream)  # [B, 2, F, T']

        # ── Step 5: Apply mask to mixture STFT ──
        # Compute mixture STFT (needed for mask application)
        x_L = mixture[:, 0]
        x_R = mixture[:, 1]
        mix_stft_L = torch.stft(
            x_L, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length, return_complex=True,
            window=torch.hann_window(self.win_length, device=x_L.device),
        )  # [B, F, T']
        mix_stft_R = torch.stft(
            x_R, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length, return_complex=True,
            window=torch.hann_window(self.win_length, device=x_R.device),
        )  # [B, F, T']

        # Apply mask (real and imag parts) — each ear gets its OWN mask
        # mask: [B, 2, 2, F, T'] → ear(0=L,1=R), complex(0=real,1=imag)
        mask_real_L = mask[:, 0, 0]   # [B, F, T']
        mask_imag_L = mask[:, 0, 1]   # [B, F, T']
        est_spec_L_real = mix_stft_L.real * mask_real_L - mix_stft_L.imag * mask_imag_L
        est_spec_L_imag = mix_stft_L.real * mask_imag_L + mix_stft_L.imag * mask_real_L
        est_spec_L = torch.complex(est_spec_L_real, est_spec_L_imag)

        mask_real_R = mask[:, 1, 0]   # [B, F, T']  ← NOW INDEPENDENT from L
        mask_imag_R = mask[:, 1, 1]   # [B, F, T']  ← L and R have different masks
        est_spec_R_real = mix_stft_R.real * mask_real_R - mix_stft_R.imag * mask_imag_R
        est_spec_R_imag = mix_stft_R.real * mask_imag_R + mix_stft_R.imag * mask_real_R
        est_spec_R = torch.complex(est_spec_R_real, est_spec_R_imag)

        est_spec = torch.stack([est_spec_L, est_spec_R], dim=1)  # [B, 2, F, T']

        # ── Step 6: ISTFT to waveform ──
        est_wav_L = torch.istft(
            est_spec_L, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.win_length, device=est_spec_L.device),
            length=binaural.shape[-1],
        )
        est_wav_R = torch.istft(
            est_spec_R, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.win_length, device=est_spec_R.device),
            length=binaural.shape[-1],
        )
        freq_wav = torch.stack([est_wav_L, est_wav_R], dim=1)
        time_wav = self.time_audio_decoder(t_stream, binaural.shape[-1])
        est_wav = freq_wav + time_wav

        # ── Step 7: DoA estimation ──
        # Pass raw block outputs (f1, f2, f3) to DoA module
        doa_inputs = intermediates  # list of 3 × [B, 512, T']
        doa_pred = (
            self.doa_module(doa_inputs, mixture)
            if self.doa_enabled else None
        )

        return {
            'est_spec': est_spec,
            'est_wav': est_wav,
            'visual': visual,
            'doa_pred': doa_pred,
            'f_intermediates': intermediates,
            'mask': mask,  # [B, 2, 2, F, T'] (ear, complex, freq, time)
            'freq_wav': freq_wav,
            'time_wav': time_wav,
        }

    def _circular_gaussian(self, angles: torch.Tensor) -> torch.Tensor:
        bins = torch.arange(
            self.config.doa.num_bins, device=angles.device, dtype=torch.float32
        ).unsqueeze(0)
        angles = angles.float().remainder(float(self.config.doa.num_bins)).unsqueeze(1)
        distance = torch.remainder(
            bins - angles + self.config.doa.num_bins / 2,
            self.config.doa.num_bins,
        ) - self.config.doa.num_bins / 2
        posterior = torch.exp(
            -0.5 * (distance / float(self.config.doa.feedback_sigma)) ** 2
        )
        return posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def _feedback_posterior(
        self,
        doa_logits: torch.Tensor,
        doa_gt: torch.Tensor,
    ) -> torch.Tensor:
        return self._posterior_for_mode(
            self.doa_feedback_mode, doa_logits, doa_gt,
            detach_predicted=getattr(self.config.doa, "feedback_detach_predicted", False),
        )

    def _posterior_for_mode(
        self,
        mode: str,
        doa_logits: torch.Tensor,
        doa_gt: torch.Tensor,
        detach_predicted: bool = False,
    ) -> torch.Tensor:
        if mode == "predicted":
            posterior = F.softmax(doa_logits, dim=-1)
            if detach_predicted:
                posterior = posterior.detach()
            return posterior
        if mode == "uniform":
            # Capacity/schedule control for decoder spatial adaptation. The
            # adapter remains active and sees mixture IPD/ILD, but it receives
            # no sample-specific directional information and has no gradient
            # path from separation loss into the DoA posterior.
            return torch.full_like(doa_logits, 1.0 / doa_logits.shape[-1])
        if mode == "gt":
            return self._circular_gaussian(doa_gt)
        if mode == "wrong":
            wrong = torch.roll(doa_gt, shifts=1, dims=0)
            angular_error = torch.remainder(wrong - doa_gt + 180.0, 360.0) - 180.0
            too_close = angular_error.abs() <= 5.0
            wrong = torch.where(too_close, torch.remainder(doa_gt + 180.0, 360.0), wrong)
            return self._circular_gaussian(wrong)
        raise RuntimeError(f"No posterior for mode {mode}")
