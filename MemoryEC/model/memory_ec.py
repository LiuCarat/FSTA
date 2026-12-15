"""Lightweight spatiotemporal MemoryEC model."""

from __future__ import annotations

import torch
from torch import nn

from MemoryEC.model.decoder import initialize_decoder, pair_memory_forward
from MemoryEC.model.memory import KeyValueMemory
from MemoryEC.model.query import DirectedPairQuery, LearnableTemporalInteraction
from MemoryEC.model.spatial import SpatialAttention
from MemoryEC.model.tcn import SharedTCN
from MemoryEC.utils import normalize_per_roi


MEMORY_MODES = {
    "MemoryEC": "pair",
    "st_no_memory": "none",
    "st_global_memory": "global",
    "st_pair_memory": "pair",
}


class MemoryEC(nn.Module):
    def __init__(
        self,
        model_type: str = "MemoryEC",
        hidden_dim: int = 32,
        memory_slots: int = 8,
        memory_temperature: float = 1.0,
        attention_heads: int = 2,
        dropout: float = 0.2,
        max_lag: int = 3,
        interaction_dim: int = 16,
        interaction_lags: tuple[int, ...] | list[int] = (1, 2, 3),
        query_mode: str = "hybrid",
        memory_variant: str = "adaptive",
        decoder_mode: str = "relation_heads",
    ) -> None:
        super().__init__()
        self.model_type = "MemoryEC" if model_type == "st_pair_memory" else model_type
        self.memory_mode = MEMORY_MODES[model_type]
        self.hidden_dim = hidden_dim
        self.memory_slots = memory_slots
        self.memory_temperature = memory_temperature
        self.attention_heads = attention_heads
        self.dropout_rate = dropout
        self.max_lag = max_lag
        self.interaction_dim = interaction_dim
        self.interaction_lags = tuple(interaction_lags)
        self.query_mode = query_mode
        self.memory_variant = memory_variant
        self.decoder_mode = decoder_mode

        self.tcn = SharedTCN(hidden_dim, dropout)
        self.spatial = SpatialAttention(hidden_dim, attention_heads, dropout)
        self.temporal_interaction = LearnableTemporalInteraction(
            hidden_dim, interaction_dim, self.interaction_lags,
        ) if query_mode != "lag" else None
        self.pair_query = DirectedPairQuery(
            hidden_dim,
            max_lag=max_lag,
            interaction_dim=interaction_dim,
            query_mode=query_mode,
        )
        if self.memory_mode != "none" and memory_variant != "none":
            self.memory = KeyValueMemory(
                hidden_dim,
                memory_slots,
                memory_temperature,
                adaptive_relations=self.memory_mode == "pair",
                relation_mode=memory_variant,
            )
            self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        else:
            self.memory = None
            self.gate = None

        initialize_decoder(self, hidden_dim, dropout, decoder_mode)

    @classmethod
    def from_config(cls, config: dict) -> MemoryEC:
        options = config.copy()
        return cls(**options)

    def pair_memory_forward(
        self,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        return pair_memory_forward(self, query)

    def config(self) -> dict:
        return {
            "model_type": self.model_type,
            "hidden_dim": self.hidden_dim,
            "memory_slots": self.memory_slots,
            "memory_temperature": self.memory_temperature,
            "attention_heads": self.attention_heads,
            "dropout": self.dropout_rate,
            "query_mode": self.query_mode,
            "memory_variant": self.memory_variant,
            "max_lag": self.max_lag,
            "interaction_dim": self.interaction_dim,
            "interaction_lags": list(self.interaction_lags),
            "decoder_mode": self.decoder_mode,
        }

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        normalized = normalize_per_roi(x)
        temporal, high_resolution_temporal = self.tcn(
            normalized,
            return_high_resolution=True,
        )
        spatial = self.spatial(temporal)
        pooled = spatial.mean(dim=1)
        interaction = (
            self.temporal_interaction(high_resolution_temporal)
            if self.temporal_interaction is not None else None
        )
        query = self.pair_query(pooled, normalized, interaction)

        if self.memory_mode == "pair":
            logits, pair_aux = self.pair_memory_forward(query)
            if not return_aux:
                return logits
            return logits, {
                "normalized": normalized,
                "temporal": temporal,
                "high_resolution_temporal": high_resolution_temporal,
                "spatial": spatial,
                "pooled": pooled,
                "temporal_interaction": interaction,
                "pair_query": query,
                **pair_aux,
            }

        memory_weights = None
        gate = None
        features = query
        if self.memory is not None and self.gate is not None:
            retrieved, memory_weights = self.memory(query, self.memory_mode)
            gate = torch.sigmoid(self.gate(torch.cat((query, retrieved), dim=-1)))
            features = query + gate * retrieved

        logits = self.decoder(features).squeeze(-1)
        if not return_aux:
            return logits
        return logits, {
            "normalized": normalized,
            "temporal": temporal,
            "high_resolution_temporal": high_resolution_temporal,
            "spatial": spatial,
            "pooled": pooled,
            "temporal_interaction": interaction,
            "pair_query": query,
            "memory_weights": memory_weights,
            "gate": gate,
        }
