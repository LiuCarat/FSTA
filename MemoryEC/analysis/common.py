from __future__ import annotations

import torch


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def role_mapping(split: dict) -> dict[int, str]:
    labels = {"train": "Train", "val": "Validation", "test": "Test"}
    return {
        int(network): labels[role]
        for role in labels
        for network in split["families"][role]
    }
