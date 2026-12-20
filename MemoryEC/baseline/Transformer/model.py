"""Shared-encoder Transformer baseline for directed connectivity estimation."""

from __future__ import annotations

import torch
from torch import nn

from MemoryEC.model.spatial import SpatialAttention
from MemoryEC.model.tcn import SharedTCN
from MemoryEC.utils import normalize_per_roi


class PairTransformerBlock(nn.Module):
    def __init__(
        self,
        model_dim: int,
        attention_heads: int,
        feedforward_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            model_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(model_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(model_dim, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, model_dim),
        )
        self.feedforward_dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(model_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        tokens = self.attention_norm(tokens + self.attention_dropout(attended))
        return self.feedforward_norm(
            tokens + self.feedforward_dropout(self.feedforward(tokens))
        )


class TransformerRelationModel(nn.Module):
    """Encode ordered node-pair tokens and predict directed edges with a shared MLP."""

    def __init__(
        self,
        hidden_dim: int = 32,
        attention_heads: int = 2,
        dropout: float = 0.2,
        transformer_dim: int | None = None,
        feedforward_dim: int | None = None,
    ) -> None:
        super().__init__()
        if hidden_dim < 1 or attention_heads < 1:
            raise ValueError("hidden_dim and attention_heads must be positive")
        if transformer_dim is None:
            proposed_dim = max(attention_heads, hidden_dim // 2)
            transformer_dim = proposed_dim - proposed_dim % attention_heads
        if transformer_dim < 1 or transformer_dim % attention_heads:
            raise ValueError("transformer_dim must be positive and divisible by attention_heads")
        if feedforward_dim is None:
            feedforward_dim = 2 * transformer_dim
        if feedforward_dim < 1:
            raise ValueError("feedforward_dim must be positive")

        self.model_type = "Transformer"
        self.hidden_dim = hidden_dim
        self.attention_heads = attention_heads
        self.dropout_rate = dropout
        self.transformer_dim = transformer_dim
        self.feedforward_dim = feedforward_dim

        self.tcn = SharedTCN(hidden_dim, dropout)
        self.spatial = SpatialAttention(hidden_dim, attention_heads, dropout)
        self.pair_projection = nn.Linear(2 * hidden_dim, transformer_dim)
        self.transformer = PairTransformerBlock(
            transformer_dim,
            attention_heads,
            feedforward_dim,
            dropout,
        )
        self.decoder = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(transformer_dim, 1),
        )

    def config(self) -> dict:
        return {
            "model_type": self.model_type,
            "encoder": "SharedTCN + SpatialAttention",
            "pair_features": "concat(node_embedding[source], node_embedding[target]) for source != target",
            "transformer": "standard multi-head self-attention, FFN, residual connections, LayerNorm",
            "decoder": "shared two-layer MLP producing directed edge logits",
            "hidden_dim": self.hidden_dim,
            "attention_heads": self.attention_heads,
            "dropout": self.dropout_rate,
            "transformer_dim": self.transformer_dim,
            "feedforward_dim": self.feedforward_dim,
        }

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        normalized = normalize_per_roi(x)
        temporal = self.tcn(normalized)
        spatial = self.spatial(temporal)
        node_embeddings = spatial.mean(dim=1)

        batch, nodes, hidden = node_embeddings.shape
        source, target = torch.where(
            ~torch.eye(nodes, dtype=torch.bool, device=x.device)
        )
        ordered_pairs = torch.cat(
            (node_embeddings[:, source], node_embeddings[:, target]), dim=-1
        )
        tokens = self.pair_projection(ordered_pairs)
        contextual_tokens = self.transformer(tokens)
        pair_logits = self.decoder(contextual_tokens).squeeze(-1)

        logits = x.new_zeros((batch, nodes, nodes))
        logits[:, source, target] = pair_logits
        if not return_aux:
            return logits
        return logits, {
            "normalized": normalized,
            "temporal": temporal,
            "spatial": spatial,
            "node_embeddings": node_embeddings,
            "ordered_pair_features": ordered_pairs,
            "transformer_tokens": contextual_tokens,
            "source": source,
            "target": target,
        }
