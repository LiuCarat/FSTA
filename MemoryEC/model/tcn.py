"""Shared lightweight temporal convolutional encoder."""

from __future__ import annotations

import torch
from torch import nn


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )
        self.norm = nn.GroupNorm(1, channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dropout(self.activation(self.norm(self.conv(x))))
        return self.pool(x + residual)


class SharedTCN(nn.Module):
    """Apply one temporal encoder to every ROI independently."""

    def __init__(self, hidden_dim: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(1, hidden_dim, kernel_size=5, padding=2)
        self.blocks = nn.Sequential(
            TemporalBlock(hidden_dim, dilation=1, dropout=dropout),
            TemporalBlock(hidden_dim, dilation=2, dropout=dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_high_resolution: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, _, nodes = x.shape
        x = x.permute(0, 2, 1).reshape(batch * nodes, 1, x.shape[1])
        high_resolution = self.input_projection(x)
        x = self.blocks(high_resolution)
        time = x.shape[-1]
        output = x.reshape(batch, nodes, -1, time).permute(0, 3, 1, 2)
        if not return_high_resolution:
            return output
        high_time = high_resolution.shape[-1]
        high_resolution = high_resolution.reshape(
            batch, nodes, -1, high_time
        ).permute(0, 3, 1, 2)
        return output, high_resolution
