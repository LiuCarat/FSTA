"""Online temporal smoothing for simulation training."""

from __future__ import annotations

import torch


class RandomTemporalSmoothing:
    def __init__(
        self,
        *,
        seed: int,
        device: torch.device,
        smoothing_prob: float = 0.3,
        smoothing_min: float = 0.05,
        smoothing_max: float = 0.25,
    ) -> None:
        self.smoothing_prob = smoothing_prob
        self.smoothing_min = smoothing_min
        self.smoothing_max = smoothing_max
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed)

    def _random(self, shape: tuple[int, ...], x: torch.Tensor) -> torch.Tensor:
        return torch.rand(
            shape,
            dtype=x.dtype,
            device=x.device,
            generator=self.generator,
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        apply = self._random((x.shape[0], 1, 1), x) < self.smoothing_prob
        strength = self.smoothing_min + self._random((x.shape[0], 1, 1), x) * (
            self.smoothing_max - self.smoothing_min
        )
        previous = torch.cat((x[:, :1], x[:, :-1]), dim=1)
        following = torch.cat((x[:, 1:], x[:, -1:]), dim=1)
        smoothed = strength * previous + (1 - 2 * strength) * x + strength * following
        return torch.where(apply, smoothed, x)


def build_temporal_smoothing(
    arguments,
    seed: int,
    device: torch.device,
) -> RandomTemporalSmoothing | None:
    if not getattr(arguments, "use_temporal_smoothing", False):
        return None
    return RandomTemporalSmoothing(
        seed=seed,
        device=device,
        smoothing_prob=arguments.smoothing_prob,
        smoothing_min=arguments.smoothing_min,
        smoothing_max=arguments.smoothing_max,
    )
