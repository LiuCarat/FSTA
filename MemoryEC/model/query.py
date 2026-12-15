"""Pair-query construction and learnable temporal interaction features."""

from __future__ import annotations

import torch
from torch import nn


class LearnableTemporalInteraction(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        interaction_dim: int,
        lags: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.interaction_dim = interaction_dim
        self.lags = tuple(lags)
        self.source_projection = nn.Linear(hidden_dim, interaction_dim)
        self.target_projection = nn.Linear(hidden_dim, interaction_dim)
        self.fusion = nn.Sequential(
            nn.Linear(interaction_dim * len(self.lags), interaction_dim),
            nn.GELU(),
            nn.LayerNorm(interaction_dim),
        )

    def forward(self, temporal: torch.Tensor) -> torch.Tensor:
        source = self.source_projection(temporal)
        target = self.target_projection(temporal)
        interactions = []
        for lag in self.lags:
            forward = source[:, :-lag, :, None, :] * target[:, lag:, None, :, :]
            interactions.append(forward.mean(dim=1))
        return self.fusion(torch.cat(interactions, dim=-1))


class DirectedPairQuery(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 32,
        max_lag: int = 3,
        interaction_dim: int = 16,
        query_mode: str = "hybrid",
    ) -> None:
        super().__init__()
        self.max_lag = max_lag
        self.use_raw_lag = query_mode in ("hybrid", "lag")
        self.use_interaction = query_mode in ("hybrid", "interaction")
        input_dim = 3 * hidden_dim
        input_dim += 2 * max_lag if self.use_raw_lag else 0
        input_dim += 2 * interaction_dim if self.use_interaction else 0
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def lag_features(self, x: torch.Tensor) -> torch.Tensor:
        features = []
        for lag in range(1, self.max_lag + 1):
            earlier = x[:, :-lag]
            later = x[:, lag:]
            source_to_target = torch.einsum("bti,btj->bij", earlier, later)
            features.append(source_to_target / earlier.shape[1])
        return torch.stack(features, dim=-1)

    def forward(
        self,
        node_features: torch.Tensor,
        x: torch.Tensor,
        interaction: torch.Tensor | None,
    ) -> torch.Tensor:
        nodes = node_features.shape[1]
        source = node_features[:, :, None, :].expand(-1, -1, nodes, -1)
        target = node_features[:, None, :, :].expand(-1, nodes, -1, -1)
        global_context = node_features.mean(dim=1)[:, None, None, :].expand_as(source)
        features = [source, target]
        if self.use_raw_lag:
            forward_lag = self.lag_features(x)
            features.extend((forward_lag, forward_lag.transpose(1, 2)))
        if self.use_interaction:
            features.extend((interaction, interaction.transpose(1, 2)))
        features.append(global_context)
        return self.projection(torch.cat(features, dim=-1))
