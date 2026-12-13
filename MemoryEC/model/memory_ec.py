"""Lightweight spatiotemporal MemoryEC model."""

from __future__ import annotations

import torch
from torch import nn

from MemoryEC.model.memory import KeyValueMemory
from MemoryEC.model.spatial import SpatialAttention
from MemoryEC.model.tcn import SharedTCN
from MemoryEC.utils import normalize_per_roi


MEMORY_MODES = {
    "MemoryEC": "pair",
    "st_no_memory": "none",
    "st_global_memory": "global",
    "st_pair_memory": "pair",
}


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

        if self.memory_mode == "pair":
            self.decoder_backbone = nn.Sequential(
                nn.Linear(hidden_dim + 1, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if decoder_mode == "relation_heads":
                self.null_head = nn.Linear(hidden_dim, 1)
                self.directed_head = nn.Linear(hidden_dim, 1)
                self.reciprocal_head = nn.Linear(hidden_dim, 1)
                self.shared_head = None
            elif decoder_mode == "shared":
                self.null_head = None
                self.directed_head = None
                self.reciprocal_head = None
                self.shared_head = nn.Linear(hidden_dim, 1)
            else:
                raise ValueError(f"Unsupported decoder mode: {decoder_mode}")
            self.decoder = None
        else:
            self.decoder_backbone = None
            self.null_head = None
            self.directed_head = None
            self.reciprocal_head = None
            self.shared_head = None
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

    @classmethod
    def from_config(cls, config: dict) -> MemoryEC:
        options = config.copy()
        return cls(**options)

    def pair_memory_forward(
        self,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        reverse_query = query.transpose(1, 2)
        symmetric_query = (query + reverse_query) / 2
        candidates = torch.stack(
            (symmetric_query, query, reverse_query, symmetric_query),
            dim=-2,
        )
        memory_weights = None
        gate = None
        memory_evidence = candidates.new_zeros(candidates.shape[:-1])
        fused = candidates
        if self.memory is not None:
            relation_types = torch.tensor((0, 1, 1, 2), device=query.device)
            retrieved, memory_weights, memory_evidence = self.memory.retrieve_relations(
                candidates,
                relation_types,
            )
            gate = torch.sigmoid(self.gate(torch.cat((candidates, retrieved), dim=-1)))
            fused = candidates + gate * retrieved
        decoder_input = torch.cat((fused, memory_evidence.unsqueeze(-1)), dim=-1)
        decoded = self.decoder_backbone(decoder_input)
        if self.decoder_mode == "relation_heads":
            relation_logits = torch.cat(
                (
                    self.null_head(decoded[..., 0, :]),
                    self.directed_head(decoded[..., 1, :]),
                    self.directed_head(decoded[..., 2, :]),
                    self.reciprocal_head(decoded[..., 3, :]),
                ),
                dim=-1,
            )
        else:
            relation_logits = self.shared_head(decoded).squeeze(-1)
        edge_logits = torch.logsumexp(relation_logits[..., (1, 3)], dim=-1)
        edge_logits = edge_logits - torch.logsumexp(
            relation_logits[..., (0, 2)],
            dim=-1,
        )
        return edge_logits, {
            "relation_logits": relation_logits,
            "relation_probs": relation_logits.softmax(dim=-1),
            "memory_logits": memory_evidence if self.memory is not None else None,
            "memory_weights": memory_weights,
            "gate": gate,
        }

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
