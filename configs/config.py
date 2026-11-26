from dataclasses import dataclass


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 512
    stft_channels: int = 4  # L_real, L_imag, R_real, R_imag


@dataclass
class VisualConfig:
    # VisualVoice is trained on 64 consecutive mouth frames at 25 fps.
    num_frames: int = 64
    video_fps: float = 25.0
    mouth_crop_size: tuple = (88, 88)
    mouth_tcn_input: int = 512
    mouth_tcn_hidden: int = 512
    mouth_tcn_output: int = 512
    mouth_tcn_layers: int = 4
    mouth_tcn_kernel: int = 3
    mouth_tcn_dropout: float = 0.2

    identity_frame_size: tuple = (112, 112)
    identity_backbone: str = "iresnet50"
    identity_embed_dim: int = 512

    visual_embed_dim: int = 640  # visual features → projection to 640-D conditioning
    # Face-only ablation: do not construct, load, or run the lipreading branch.
    # A fixed zero placeholder keeps the original 1024→640 fusion capacity;
    # the static target identity embedding is repeated across the visual timeline.
    use_lip: bool = True
    # Lip-only ablation: retain the same 640-D conditioning interface while
    # removing the identity-face branch from the visual encoder entirely.
    use_identity: bool = True


@dataclass
class EncoderConfig:
    backend: str = "htdemucs"
    audio_dim: int = 512
    visual_dim: int = 640
    num_extractor_blocks: int = 3  # 3 blocks: FiLM→SA(T)→SA(F)→Cross×2
    num_heads: int = 8
    ff_dim: int = 2048
    dropout: float = 0.1


@dataclass
class DecoderConfig:
    audio_dim: int = 512


@dataclass
class HTDemucsConfig:
    channels: int = 48
    growth: int = 2
    depth: int = 4
    # Official HTDemucs v4 setting used by paper [19]. At 16 kHz and a
    # 10-second clip this yields 8*157 ~= 1256 spectral positions, matching
    # the LuSeeL localization projection dimension reported in the paper.
    nfft: int = 4096
    transformer_layers: int = 5
    transformer_heads: int = 8
    transformer_dropout: float = 0.0

    @property
    def transformer_dim(self) -> int:
        return int(self.channels * self.growth ** (self.depth - 1))


@dataclass
class DoAConfig:
    enabled: bool = True
    # Keep the complete DoA architecture for every ablation. Disabled feature
    # groups are replaced by zeros immediately before the shared decoder so
    # parameter count and decoder capacity remain identical.
    feature_mode: str = "f_gcc"  # one of: f_gcc, f_only, gcc_only
    stopgrad_f: bool = False
    num_bins: int = 360
    # Optional forward spatial feedback into the HTDemucs decoder input.
    # ``gt`` and ``wrong`` are controlled oracle experiments; ``predicted``
    # keeps the whole path differentiable for end-to-end training.
    feedback_mode: str = "none"  # one of: none, gt, wrong, predicted
    feedback_hidden: int = 256
    feedback_sigma: float = 5.0
    feedback_detach_predicted: bool = False
    # A physically grounded refinement path. Unlike decoder FiLM feedback,
    # this compares mixture IPD/ILD against a posterior-selected direction
    # template and predicts a complex time-frequency residual.
    spatial_refiner_mode: str = "none"  # none, gt, wrong, predicted
    spatial_refiner_channels: int = 48
    spatial_refiner_nfft: int = 512
    spatial_refiner_hop: int = 160
    spatial_refiner_residual_scale: float = 0.25
    # Decoder-input spatial modulation: operates on the 2-D frequency feature
    # map before HTDemucs reconstruction, rather than on the final waveform.
    decoder_spatial_mode: str = "none"  # none, uniform, gt, wrong, predicted
    decoder_spatial_channels: int = 64
    decoder_spatial_nfft: int = 512
    decoder_spatial_hop: int = 160
    decoder_spatial_residual_scale: float = 0.25
    # Confidence-aware predicted posterior: when the DoA posterior is diffuse,
    # keep the spatial adapter close to the identity instead of trusting a
    # potentially wrong direction. The entropy-derived gate is detached so
    # separation loss cannot exploit it by becoming spuriously overconfident.
    decoder_spatial_confidence_gating: bool = False
    # Self-verification uses target-aware F features, GCC-PHAT features and a
    # proposed posterior to predict whether that posterior is directionally
    # reliable. Training adds controlled posterior mismatches as negatives.
    decoder_spatial_reliability_gating: bool = False
    reliability_hidden: int = 256
    reliability_corrupt_probability: float = 0.25
    gcc_phat_freq_bins: int = 257  # n_fft//2 + 1

    # Single projection layer (NOT per-block 1DConv)
    # Paper's 1D Conv: 1536 (3*512) → 300, then concat with GCC-PHAT 514
    f_doa_input: int = 500   # five 512→100 projected spectral features
    f_doa_hidden1: int = 512
    f_doa_hidden2: int = 256
    f_doa_output: int = 1    # compressed time dim

    # DoA decoder (MLP)
    spectral_positions: int = 320  # 8 freq positions * 40 time steps (2.56 s)
    gcc_lags: int = 504
    doa_mlp_input: int = 888  # 384 F-DoA features + 504 GCC-PHAT lags
    doa_mlp_hidden: int = 1024
    doa_mlp_layers: int = 6


@dataclass
class TrainConfig:
    batch_size: int = 8
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    lr_warmup_steps: int = 5000
    lr_patience: int = 6
    lr_factor: float = 0.5
    early_stop_patience: int = 10

    # Loss weights
    lambda_si_snr: float = 1.0
    lambda_freq: float = 1.0
    # Circular soft-label KL is O(1), unlike the previous small MSE. A weight
    # of 0.1 keeps its contribution comparable to the separation objectives.
    lambda_doa: float = 0.1
    # Binary self-verification loss for whether the supplied DoA posterior is
    # consistent with the target-conditioned localization evidence.
    lambda_doa_reliability: float = 0.2
    # Supervises the posterior-selected IPD/ILD template with the clean
    # target binaural signal, forcing spatial feedback to remain meaningful.
    lambda_spatial_template: float = 0.05

    # Data
    num_workers: int = 4
    # 64 video frames / 25 fps. Keeping this relation exact is essential for
    # lip/audio synchronization.
    clip_length: float = 2.56  # seconds
    min_target_rms: float = 1e-3
    activity_search_attempts: int = 12
    max_sources: int = 3


@dataclass
class Config:
    audio: AudioConfig = None
    visual: VisualConfig = None
    encoder: EncoderConfig = None
    decoder: DecoderConfig = None
    htdemucs: HTDemucsConfig = None
    doa: DoAConfig = None
    train: TrainConfig = None

    def __post_init__(self):
        if self.audio is None:
            self.audio = AudioConfig()
        if self.visual is None:
            self.visual = VisualConfig()
        if self.encoder is None:
            self.encoder = EncoderConfig()
        if self.decoder is None:
            self.decoder = DecoderConfig()
        if self.htdemucs is None:
            self.htdemucs = HTDemucsConfig()
        if self.doa is None:
            self.doa = DoAConfig()
        if self.train is None:
            self.train = TrainConfig()
