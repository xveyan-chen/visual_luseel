"""Visual-conditioned adapter for the read-only Demucs v4 HTDemucs backend.

The upstream project remains untouched. This module wraps its cross-domain
Transformer and injects VisualVoice features with temporal FiLM before each
self-attention layer, matching the LuSeeL conditioning pattern.
"""

import os
import sys
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def _resolve_demucs_source() -> Path:
    configured = os.environ.get("DEMUCS_ROOT")
    candidates = []
    if configured:
        candidates.append(Path(configured).expanduser())
    # luseel_visual/models -> work1 -> demucs/demucs (Python project root)
    candidates.append(Path(__file__).resolve().parents[2] / "demucs" / "demucs")
    # Self-contained release layout: dependencies/demucs/demucs.
    candidates.append(Path(__file__).resolve().parents[1] / "dependencies" / "demucs" / "demucs")
    for candidate in candidates:
        if (candidate / "demucs" / "htdemucs.py").is_file():
            return candidate
    raise ImportError(
        "Cannot find Demucs v4. Set DEMUCS_ROOT to the directory containing "
        "the demucs Python package."
    )


DEMUCS_SOURCE = _resolve_demucs_source()
if str(DEMUCS_SOURCE) not in sys.path:
    sys.path.insert(0, str(DEMUCS_SOURCE))

from demucs.htdemucs import HTDemucs  # noqa: E402
from demucs.transformer import create_2d_sin_embedding  # noqa: E402


class VisualConditionedCrossTransformer(nn.Module):
    """Wrap an upstream CrossTransformerEncoder with visual FiLM."""

    def __init__(self, transformer: nn.Module, visual_dim: int):
        super().__init__()
        self.transformer = transformer
        self.visual_dim = visual_dim
        self.self_indices = [
            i
            for i in range(transformer.num_layers)
            if i % 2 == transformer.classic_parity
        ]
        self.film_f = nn.ModuleDict()
        self.film_t = nn.ModuleDict()
        for index in self.self_indices:
            dim = transformer.layers[index].linear2.out_features
            self.film_f[str(index)] = nn.Linear(visual_dim, dim * 2)
            self.film_t[str(index)] = nn.Linear(visual_dim, dim * 2)
        for layer in list(self.film_f.values()) + list(self.film_t.values()):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        self._visual: Optional[torch.Tensor] = None
        self._feedback_callback: Optional[
            Callable[[List[torch.Tensor], torch.Tensor, torch.Tensor, int, int], Tuple[torch.Tensor, torch.Tensor]]
        ] = None
        self.latest_f_outputs: List[torch.Tensor] = []

    def set_visual(self, visual: torch.Tensor) -> None:
        self._visual = visual

    def set_feedback(
        self,
        callback: Optional[
            Callable[[List[torch.Tensor], torch.Tensor, torch.Tensor, int, int], Tuple[torch.Tensor, torch.Tensor]]
        ],
    ) -> None:
        self._feedback_callback = callback

    @staticmethod
    def _film(sequence: torch.Tensor, visual: torch.Tensor, layer: nn.Linear):
        gamma, beta = layer(visual).chunk(2, dim=-1)
        return (1.0 + gamma) * sequence + beta

    def forward(self, x: torch.Tensor, xt: torch.Tensor):
        if self._visual is None:
            raise RuntimeError("Visual features must be set before HTDemucs forward")

        tr = self.transformer
        batch, channels, freqs, time_f = x.shape
        pos_f = create_2d_sin_embedding(
            channels, freqs, time_f, x.device, tr.max_period
        )
        pos_f = rearrange(pos_f, "b c f t -> b (t f) c")
        x = rearrange(x, "b c f t -> b (t f) c")
        x = tr.norm_in(x) + tr.weight_pos_embed * pos_f

        _, _, time_t = xt.shape
        xt = rearrange(xt, "b c t -> b t c")
        pos_t = tr._get_pos_embedding(time_t, batch, channels, x.device)
        pos_t = rearrange(pos_t, "t b c -> b t c")
        xt = tr.norm_in_t(xt) + tr.weight_pos_embed * pos_t

        visual_f_time = F.interpolate(
            self._visual, size=time_f, mode="linear", align_corners=False
        ).transpose(1, 2)
        visual_f = (
            visual_f_time.unsqueeze(2)
            .expand(-1, -1, freqs, -1)
            .reshape(batch, time_f * freqs, self.visual_dim)
        )
        visual_t = F.interpolate(
            self._visual, size=time_t, mode="linear", align_corners=False
        ).transpose(1, 2)

        outputs: List[torch.Tensor] = []
        for index in range(tr.num_layers):
            if index % 2 == tr.classic_parity:
                x = self._film(x, visual_f, self.film_f[str(index)])
                xt = self._film(xt, visual_t, self.film_t[str(index)])
                x = tr.layers[index](x)
                xt = tr.layers_t[index](xt)
            else:
                old_x = x
                x = tr.layers[index](x, xt)
                xt = tr.layers_t[index](xt, old_x)
            # LuSeeL localization consumes all 3 self + 2 cross F outputs.
            outputs.append(x.transpose(1, 2).contiguous())

        self.latest_f_outputs = outputs
        if self._feedback_callback is not None:
            x, xt = self._feedback_callback(outputs, x, xt, freqs, time_f)
        self._visual = None
        self._feedback_callback = None
        x = rearrange(x, "b (t f) c -> b c f t", t=time_f)
        xt = rearrange(xt, "b t c -> b c t")
        return x, xt


class VisualHTDemucs(nn.Module):
    """Single-target HTDemucs with VisualVoice-conditioned Transformer."""

    def __init__(
        self,
        visual_dim: int = 640,
        sample_rate: int = 16000,
        segment_seconds: float = 2.56,
        channels: int = 48,
        growth: int = 2,
        depth: int = 4,
        nfft: int = 2048,
        transformer_layers: int = 5,
        transformer_heads: int = 8,
        transformer_dropout: float = 0.0,
    ):
        super().__init__()
        self.transformer_channels = int(channels * growth ** (depth - 1))
        self.model = HTDemucs(
            sources=["target"],
            audio_channels=2,
            channels=channels,
            growth=growth,
            nfft=nfft,
            cac=True,
            depth=depth,
            dconv_mode=1,
            dconv_depth=2,
            dconv_comp=8,
            dconv_init=1e-3,
            t_layers=transformer_layers,
            t_heads=transformer_heads,
            t_dropout=transformer_dropout,
            t_cross_first=False,
            samplerate=sample_rate,
            segment=segment_seconds,
            use_train_segment=False,
        )
        if self.model.crosstransformer is None:
            raise RuntimeError("HTDemucs must be created with Transformer layers")
        conditioned = VisualConditionedCrossTransformer(
            self.model.crosstransformer, visual_dim=visual_dim
        )
        self.model.crosstransformer = conditioned

    def forward(
        self,
        mixture: torch.Tensor,
        visual: torch.Tensor,
        feedback_callback: Optional[
            Callable[[List[torch.Tensor], torch.Tensor, torch.Tensor, int, int], Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        conditioned = self.model.crosstransformer
        conditioned.set_visual(visual)
        conditioned.set_feedback(feedback_callback)
        estimate = self.model(mixture)[:, 0]
        features = conditioned.latest_f_outputs
        if len(features) != 5:
            raise RuntimeError(f"Expected 5 HTDemucs F outputs, got {len(features)}")
        return estimate, features
