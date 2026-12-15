"""Decoder construction and joint directed-relation decoding helpers."""

from __future__ import annotations

import torch
from torch import nn


def initialize_decoder(model: nn.Module, hidden_dim: int, dropout: float, mode: str) -> None:
    """Attach decoder layers under legacy attribute names for checkpoint compatibility."""
    if model.memory_mode == "pair":
        model.decoder_backbone = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if mode == "relation_heads":
            model.null_head = nn.Linear(hidden_dim, 1)
            model.directed_head = nn.Linear(hidden_dim, 1)
            model.reciprocal_head = nn.Linear(hidden_dim, 1)
            model.shared_head = None
        elif mode == "shared":
            model.null_head = None
            model.directed_head = None
            model.reciprocal_head = None
            model.shared_head = nn.Linear(hidden_dim, 1)
        else:
            raise ValueError(f"Unsupported decoder mode: {mode}")
        model.decoder = None
    else:
        model.decoder_backbone = None
        model.null_head = None
        model.directed_head = None
        model.reciprocal_head = None
        model.shared_head = None
        model.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )


def pair_memory_forward(
    model: nn.Module,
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
    if model.memory is not None:
        relation_types = torch.tensor((0, 1, 1, 2), device=query.device)
        retrieved, memory_weights, memory_evidence = model.memory.retrieve_relations(
            candidates,
            relation_types,
        )
        gate = torch.sigmoid(model.gate(torch.cat((candidates, retrieved), dim=-1)))
        fused = candidates + gate * retrieved
    decoder_input = torch.cat((fused, memory_evidence.unsqueeze(-1)), dim=-1)
    decoded = model.decoder_backbone(decoder_input)
    if model.decoder_mode == "relation_heads":
        relation_logits = torch.cat(
            (
                model.null_head(decoded[..., 0, :]),
                model.directed_head(decoded[..., 1, :]),
                model.directed_head(decoded[..., 2, :]),
                model.reciprocal_head(decoded[..., 3, :]),
            ),
            dim=-1,
        )
    else:
        relation_logits = model.shared_head(decoded).squeeze(-1)
    edge_logits = torch.logsumexp(relation_logits[..., (1, 3)], dim=-1)
    edge_logits = edge_logits - torch.logsumexp(
        relation_logits[..., (0, 2)],
        dim=-1,
    )
    return edge_logits, {
        "relation_logits": relation_logits,
        "relation_probs": relation_logits.softmax(dim=-1),
        "memory_logits": memory_evidence if model.memory is not None else None,
        "memory_weights": memory_weights,
        "gate": gate,
    }
