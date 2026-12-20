"""Prototypical Network model for directed connectivity estimation."""

from __future__ import annotations

import torch
from torch import nn

from MemoryEC.model.spatial import SpatialAttention
from MemoryEC.model.tcn import SharedTCN
from MemoryEC.utils import normalize_per_roi


class ProtoNetEdgeModel(nn.Module):
    """Classify ordered node pairs by distance to train-derived edge prototypes."""

    EDGE_CLASSES = ("no_edge", "edge")

    def __init__(
        self,
        hidden_dim: int = 32,
        attention_heads: int = 2,
        dropout: float = 0.2,
        prototype_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_dim < 1 or attention_heads < 1:
            raise ValueError("hidden_dim and attention_heads must be positive")
        if prototype_temperature <= 0:
            raise ValueError("prototype_temperature must be positive")
        self.model_type = "ProtoNet"
        self.hidden_dim = hidden_dim
        self.attention_heads = attention_heads
        self.dropout_rate = dropout
        self.prototype_temperature = prototype_temperature
        self.tcn = SharedTCN(hidden_dim, dropout)
        self.spatial = SpatialAttention(hidden_dim, attention_heads, dropout)

    def config(self) -> dict:
        return {
            "model_type": self.model_type,
            "encoder": "SharedTCN + SpatialAttention",
            "pair_features": "concat(node_embedding[source], node_embedding[target]) for every ordered pair source != target",
            "prototype_classes": list(self.EDGE_CLASSES),
            "prototype_distance": "squared_euclidean",
            "prototype_matching": "softmax(-squared_distance / temperature)",
            "prototype_temperature": self.prototype_temperature,
            "prototype_support": "training split only for validation/test; leave-one-edge-out within training batches",
            "hidden_dim": self.hidden_dim,
            "attention_heads": self.attention_heads,
            "dropout": self.dropout_rate,
        }

    def encode_nodes(self, x: torch.Tensor) -> torch.Tensor:
        normalized = normalize_per_roi(x)
        temporal = self.tcn(normalized)
        spatial = self.spatial(temporal)
        return spatial.mean(dim=1)

    @staticmethod
    def ordered_pair_features(
        node_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nodes = node_embeddings.shape[1]
        source, target = torch.where(
            ~torch.eye(nodes, dtype=torch.bool, device=node_embeddings.device)
        )
        features = torch.cat(
            (node_embeddings[:, source], node_embeddings[:, target]), dim=-1
        )
        return features, source, target

    @classmethod
    def labeled_pair_features(
        cls,
        node_embeddings: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features, source, target = cls.ordered_pair_features(node_embeddings)
        labels = adjacency[:, source, target].long()
        return features, labels, source, target

    @staticmethod
    def prototype_sums(
        pair_features: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flattened_features = pair_features.reshape(-1, pair_features.shape[-1])
        flattened_labels = labels.reshape(-1)
        counts = torch.bincount(flattened_labels, minlength=2)
        sums = flattened_features.new_zeros((2, flattened_features.shape[-1]))
        sums = sums.index_add(0, flattened_labels, flattened_features)
        return sums, counts

    @staticmethod
    def prototypes_from_sums(
        sums: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        return sums / counts.clamp_min(1).to(sums.dtype).unsqueeze(-1)

    def matching_logits(
        self,
        pair_features: torch.Tensor,
        prototypes: torch.Tensor,
        prototype_counts: torch.Tensor,
    ) -> torch.Tensor:
        distances = (
            pair_features[:, :, None, :] - prototypes[None, None, :, :]
        ).square().sum(dim=-1)
        logits = -distances / self.prototype_temperature
        return logits.masked_fill(prototype_counts[None, None, :] == 0, -torch.inf)

    @staticmethod
    def edge_logits_from_class_logits(class_logits: torch.Tensor) -> torch.Tensor:
        return class_logits[..., 1] - class_logits[..., 0]

    def forward_with_prototypes(
        self,
        x: torch.Tensor,
        prototypes: torch.Tensor,
        prototype_counts: torch.Tensor,
        return_aux: bool = False,
    ):
        node_embeddings = self.encode_nodes(x)
        pair_features, source, target = self.ordered_pair_features(node_embeddings)
        class_logits = self.matching_logits(pair_features, prototypes, prototype_counts)
        pair_logits = self.edge_logits_from_class_logits(class_logits)
        edge_matrix = x.new_zeros((x.shape[0], x.shape[-1], x.shape[-1]))
        edge_matrix[:, source, target] = pair_logits
        if not return_aux:
            return edge_matrix
        return edge_matrix, {
            "node_embeddings": node_embeddings,
            "pair_features": pair_features,
            "class_logits": class_logits,
            "source": source,
            "target": target,
        }

    def forward_episode(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        return_aux: bool = False,
    ):
        node_embeddings = self.encode_nodes(x)
        pair_features, labels, source, target = self.labeled_pair_features(
            node_embeddings, adjacency
        )
        flattened_features = pair_features.reshape(-1, pair_features.shape[-1])
        flattened_labels = labels.reshape(-1)
        sums, counts = self.prototype_sums(pair_features, labels)
        own_counts = counts[flattened_labels]
        own_sums = sums[flattened_labels] - flattened_features
        own_prototypes = own_sums / (own_counts - 1).clamp_min(1).to(
            flattened_features.dtype
        ).unsqueeze(-1)
        candidate_prototypes = self.prototypes_from_sums(sums, counts).unsqueeze(0)
        candidate_prototypes = candidate_prototypes.expand(
            flattened_features.shape[0], -1, -1
        ).clone()
        candidate_prototypes[
            torch.arange(flattened_labels.numel(), device=x.device), flattened_labels
        ] = own_prototypes

        distances = (
            flattened_features[:, None, :] - candidate_prototypes
        ).square().sum(dim=-1)
        flat_class_logits = -distances / self.prototype_temperature
        active = counts > 0
        flat_class_logits = flat_class_logits.masked_fill(~active[None, :], -torch.inf)
        valid = (own_counts > 1) & (active.sum() == 2)

        batch = x.shape[0]
        pair_count = source.numel()
        class_logits = flat_class_logits.reshape(batch, pair_count, 2)
        valid = valid.reshape(batch, pair_count)
        pair_logits = self.edge_logits_from_class_logits(class_logits)
        edge_matrix = x.new_zeros((batch, x.shape[-1], x.shape[-1]))
        edge_matrix[:, source, target] = pair_logits
        if not return_aux:
            return edge_matrix
        return edge_matrix, {
            "class_logits": class_logits,
            "labels": labels,
            "valid_proto_mask": valid,
            "source": source,
            "target": target,
            "prototype_counts": counts,
        }
