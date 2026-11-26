"""Self-verification head for target-conditioned DoA posteriors."""

import torch
import torch.nn as nn


class DoAReliabilityHead(nn.Module):
    """Estimate whether a supplied DoA posterior is spatially consistent.

    It sees both the complete posterior and the target-aware F+GCC feature
    vector that produced the localization prediction. Inputs are detached by
    the caller: this head calibrates a prediction instead of changing the DoA
    head to make calibration easier.
    """

    def __init__(self, num_bins: int, doa_feature_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.posterior = nn.Sequential(nn.Linear(num_bins, hidden_dim), nn.GELU())
        self.features = nn.Sequential(
            nn.LayerNorm(doa_feature_dim), nn.Linear(doa_feature_dim, hidden_dim), nn.GELU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim, 1)
        )

    def forward(self, posterior: torch.Tensor, doa_features: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.cat([self.posterior(posterior), self.features(doa_features)], dim=-1)).squeeze(-1)
