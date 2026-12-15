"""Train MemoryEC on all simulations, then infer frozen EC on MTLnet."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from MemoryEC.data.real.loader import load_mtlnet
from MemoryEC.model.memory_ec import MemoryEC
from MemoryEC.pretrain import (
    TRAINING_ARGUMENT_KEYS,
    add_pretraining_arguments,
    all_simulation_scenes,
    train_or_reuse,
)
from MemoryEC.train import resolve_device
from MemoryEC.utils import adaptive_threshold, configure_determinism, save_json, zero_diagonal


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs" / "real"
MODEL_NAME = "MemoryEC"

def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiment_name(args: argparse.Namespace) -> str:
    name = f"all_simulations_to_mtlnet_{MODEL_NAME}_hybrid_r{len(args.seeds)}_relation_heads"
    name += f"_{args.checkpoint_selection}"
    name += f"_lag{args.max_lag}"
    lags = "-".join(map(str, args.interaction_lags))
    name += f"_i{args.interaction_dim}_lags{lags}"
    if args.use_temporal_smoothing:
        name += "_smooth"
    return name


def load_checkpoint(path: Path, device: str) -> MemoryEC:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = MemoryEC.from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model


def infer_mtlnet_subjects(
    model: MemoryEC,
    side: str,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = load_mtlnet(side)
    bold = data["bold"]
    subject_probabilities = np.zeros((len(bold), bold.shape[-1], bold.shape[-1]), dtype=np.float32)
    model.eval()
    model.requires_grad_(False)
    with torch.no_grad():
        for start in range(0, len(bold), args.batch_size):
            batch_indices = np.arange(start, min(start + args.batch_size, len(bold)))
            batch = torch.from_numpy(bold[batch_indices]).float().to(args.device)
            subject_probabilities[batch_indices] = model(batch).sigmoid().cpu().numpy()
    subject_probabilities = zero_diagonal(subject_probabilities)
    group_probability = zero_diagonal(subject_probabilities.mean(axis=0))
    return (
        subject_probabilities,
        group_probability,
        data["adj"],
        data["roi_names"],
        data["subject_ids"],
    )


def reference_edge_rows(
    binary: np.ndarray,
    reference: np.ndarray,
    probability: np.ndarray,
    roi_names: np.ndarray,
) -> list[dict]:
    rows = []
    for source_index, target_index in zip(*np.where((binary != 0) | (reference != 0))):
        predicted = bool(binary[source_index, target_index])
        expected = bool(reference[source_index, target_index])
        status = "matched" if predicted and expected else "extra" if predicted else "missed"
        rows.append({
            "source_roi": str(roi_names[source_index]),
            "target_roi": str(roi_names[target_index]),
            "status": status,
            "probability": float(probability[source_index, target_index]),
        })
    return rows

def infer_repeat(
    directory: Path,
    args: argparse.Namespace,
    repeat: int,
    selected_path: Path,
) -> None:
    model = load_checkpoint(selected_path, args.device)
    inference_dir = directory / f"repeat_{repeat:02d}"
    inference_dir.mkdir(parents=True, exist_ok=True)
    for side in ("left", "right"):
        subject_probability, group_probability, reference, roi_names, _ = infer_mtlnet_subjects(
            model, side, args
        )
        threshold = adaptive_threshold(group_probability, args.ratio)
        group_binary = (group_probability >= threshold).astype(np.uint8)
        np.fill_diagonal(group_binary, 0)
        edge_rows = reference_edge_rows(group_binary, reference, group_probability, roi_names)
        write_csv(edge_rows, inference_dir / f"{side}_edges.csv")
        counts = {status: sum(row["status"] == status for row in edge_rows) for status in ("matched", "extra", "missed")}
        print(
            f"{side}: subjects={subject_probability.shape[0]} threshold={threshold:.6f} "
            f"matched={counts['matched']} extra={counts['extra']} missed={counts['missed']}",
            flush=True,
        )


def config(args: argparse.Namespace) -> dict:
    return {
        "seeds": args.seeds,
        "training": {
            key: getattr(args, key) for key in TRAINING_ARGUMENT_KEYS
        },
        "ratio": args.ratio,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_pretraining_arguments(parser)
    parser.add_argument("--ratio", type=float, default=0.3)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    configure_determinism()
    args.device = str(resolve_device(args.device))
    base_directory = OUTPUTS / experiment_name(args)
    directory = base_directory
    run_index = 2
    while directory.exists():
        directory = base_directory.with_name(f"{base_directory.name}_run{run_index:02d}")
        run_index += 1
    directory.mkdir(parents=True)
    expected_config = config(args)
    save_json(expected_config, directory / "config.json")
    scenes = all_simulation_scenes()
    for repeat, seed in enumerate(args.seeds, 1):
        repeat_dir = directory / f"repeat_{repeat:02d}"
        repeat_dir.mkdir(parents=True)
        print(
            f"\nRepeat {repeat}/{len(args.seeds)}, seed={seed}: "
            f"preparing shared simulation checkpoint",
            flush=True,
        )
        selected_path = train_or_reuse(args, seed, scenes)
        save_json(
            {"seed": seed, "checkpoint": str(selected_path.resolve())},
            repeat_dir / "checkpoint.json",
        )
        infer_repeat(directory, args, repeat, selected_path)


if __name__ == "__main__":
    main()
