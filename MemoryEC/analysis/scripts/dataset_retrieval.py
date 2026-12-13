from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MemoryEC.data.simulation.loader import PROCESSED_DIR, base_network, make_dataloader
from MemoryEC.model.memory_ec import MemoryEC
from MemoryEC.analysis.scripts.common import resolve_device, role_mapping


RELATION_NAMES = ("00 Null", "10 Forward", "01 Reverse", "11 Reciprocal")
ASSIGNMENT_NAMES = ("Null", "Directed", "Reciprocal")
ASSIGNMENT_COLORS = ("#4C78A8", "#F58518", "#54A24B")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path(
            "MemoryEC/outputs/simulation/"
            "cv_train_MemoryEC_hybrid_r3_relation_heads_lag5_i16_lags1-2-3"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("repeat_03/fold_05/MemoryEC/MemoryEC_best.pt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("MemoryEC/analysis/results/seed_1234_fold_05_retrieval"),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def new_accumulator(slots: int) -> dict:
    return {
        "pair_count": 0,
        "overall_sum": np.zeros(slots, dtype=np.float64),
        "relation_probability_sum": np.zeros(4, dtype=np.float64),
        "relation_raw_sum": np.zeros((4, slots), dtype=np.float64),
        "relation_weighted_sum": np.zeros((4, slots), dtype=np.float64),
        "scenes": set(),
        "subjects": set(),
    }


def update_accumulator(
    accumulator: dict,
    scene: str,
    subject: int,
    overall: np.ndarray,
    relation_probs: np.ndarray,
    relation_weights: np.ndarray,
) -> None:
    pair_count = overall.shape[0]
    accumulator["pair_count"] += pair_count
    accumulator["overall_sum"] += overall.sum(axis=0)
    accumulator["relation_probability_sum"] += relation_probs.sum(axis=0)
    accumulator["relation_raw_sum"] += relation_weights.sum(axis=0)
    accumulator["relation_weighted_sum"] += (
        relation_probs[..., None] * relation_weights
    ).sum(axis=0)
    accumulator["scenes"].add(scene)
    accumulator["subjects"].add((scene, subject))


def write_wide_retrieval(
    path: Path,
    accumulators: dict,
    network_roles: dict[int, str],
    slots: int,
) -> None:
    fields = [
        "network",
        "split",
        "scene_count",
        "subject_count",
        "pair_count",
        *[f"slot_{slot:02d}" for slot in range(1, slots + 1)],
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for network in range(1, 10):
            accumulator = accumulators[network]
            mean = accumulator["overall_sum"] / accumulator["pair_count"]
            row = {
                "network": network,
                "split": network_roles[network],
                "scene_count": len(accumulator["scenes"]),
                "subject_count": len(accumulator["subjects"]),
                "pair_count": accumulator["pair_count"],
            }
            row.update({f"slot_{slot + 1:02d}": float(mean[slot]) for slot in range(slots)})
            writer.writerow(row)


def write_scene_retrieval(path: Path, accumulators: dict, slots: int) -> None:
    fields = [
        "scene",
        "network",
        "subject_count",
        "pair_count",
        *[f"slot_{slot:02d}" for slot in range(1, slots + 1)],
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scene in sorted(accumulators):
            accumulator = accumulators[scene]
            mean = accumulator["overall_sum"] / accumulator["pair_count"]
            row = {
                "scene": scene,
                "network": base_network(scene),
                "subject_count": len(accumulator["subjects"]),
                "pair_count": accumulator["pair_count"],
            }
            row.update({f"slot_{slot + 1:02d}": float(mean[slot]) for slot in range(slots)})
            writer.writerow(row)


def write_relation_statistics(
    path: Path,
    accumulators: dict,
    network_roles: dict[int, str],
    slots: int,
) -> None:
    fields = [
        "network",
        "split",
        "relation_index",
        "relation",
        "mean_relation_probability",
        "slot_id",
        "mean_raw_retrieval_weight",
        "mean_probability_weighted_retrieval",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for network in range(1, 10):
            accumulator = accumulators[network]
            count = accumulator["pair_count"]
            for relation_index, relation_name in enumerate(RELATION_NAMES):
                mean_probability = accumulator["relation_probability_sum"][relation_index] / count
                raw = accumulator["relation_raw_sum"][relation_index] / count
                weighted = accumulator["relation_weighted_sum"][relation_index] / count
                for slot in range(slots):
                    writer.writerow(
                        {
                            "network": network,
                            "split": network_roles[network],
                            "relation_index": relation_index,
                            "relation": relation_name,
                            "mean_relation_probability": float(mean_probability),
                            "slot_id": slot + 1,
                            "mean_raw_retrieval_weight": float(raw[slot]),
                            "mean_probability_weighted_retrieval": float(weighted[slot]),
                        }
                    )


def plot_combined(
    assignment: np.ndarray,
    retrieval: np.ndarray,
    network_roles: dict[int, str],
    output_stem: Path,
) -> None:
    slots = assignment.shape[0]
    slot_numbers = np.arange(1, slots + 1)
    fig = plt.figure(figsize=(10.0, 8.0))
    grid = fig.add_gridspec(2, 1, height_ratios=(1.05, 1.2), hspace=0.30)

    top = fig.add_subplot(grid[0])
    bottom_values = np.zeros(slots)
    for index, relation_name in enumerate(ASSIGNMENT_NAMES):
        values = assignment[:, index]
        top.bar(
            slot_numbers,
            values,
            bottom=bottom_values,
            width=0.84,
            color=ASSIGNMENT_COLORS[index],
            label=relation_name,
        )
        bottom_values += values
    top.set_xlim(0.5, slots + 0.5)
    top.set_ylim(0.0, 1.0)
    top.set_xticks(slot_numbers)
    top.set_ylabel("Assignment Weight")
    top.set_title("(a) Adaptive Relation Assignment", loc="left", fontweight="bold")
    top.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    top.spines["top"].set_visible(False)
    top.spines["right"].set_visible(False)

    heatmap = fig.add_subplot(grid[1])
    image = heatmap.imshow(
        retrieval,
        aspect="auto",
        interpolation="nearest",
        cmap="YlGnBu",
        extent=(0.5, slots + 0.5, 9.5, 0.5),
    )
    heatmap.set_xticks(slot_numbers)
    heatmap.set_yticks(np.arange(1, 10))
    heatmap.set_yticklabels(
        [f"Network {network} ({network_roles[network]})" for network in range(1, 10)]
    )
    heatmap.set_xlabel("Memory Slot")
    heatmap.set_ylabel("Simulation Network")
    heatmap.set_title("(b) Dataset-specific Retrieval Weights", loc="left", fontweight="bold")
    colorbar = fig.colorbar(image, ax=heatmap, pad=0.015, fraction=0.03)
    colorbar.set_label("Mean Retrieval Weight")

    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    experiment_dir = args.experiment_dir.resolve()
    checkpoint_path = args.checkpoint
    if not checkpoint_path.is_absolute():
        checkpoint_path = experiment_dir / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    split_path = checkpoint_path.parents[1] / "split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    network_roles = role_mapping(split)
    all_scenes = sorted(path.stem for path in PROCESSED_DIR.glob("*.npz"))

    device = resolve_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MemoryEC.from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    model.requires_grad_(False)

    assignment = torch.softmax(model.memory.relation_assignment.detach(), dim=-1).cpu().numpy()
    slots = assignment.shape[0]
    network_accumulators = defaultdict(lambda: new_accumulator(slots))
    scene_accumulators = defaultdict(lambda: new_accumulator(slots))

    pair_fields = [
        "network",
        "split",
        "scene",
        "subject",
        "source_roi",
        "target_roi",
        "prob_00",
        "prob_10",
        "prob_01",
        "prob_11",
        *[f"slot_{slot:02d}" for slot in range(1, slots + 1)],
    ]
    pair_path = output_dir / "pair_retrieval_weights.csv"
    loader = make_dataloader(
        "test",
        batch_size=args.batch_size,
        seed=int(checkpoint["seed"]),
        balanced=False,
        scenes=all_scenes,
    )

    with pair_path.open("w", newline="", encoding="utf-8") as pair_handle:
        pair_writer = csv.DictWriter(pair_handle, fieldnames=pair_fields)
        pair_writer.writeheader()
        with torch.inference_mode():
            for batch in loader:
                _, aux = model(batch["bold"].to(device), return_aux=True)
                relation_probs = aux["relation_probs"]
                memory_weights = aux["memory_weights"]
                nodes = relation_probs.shape[1]
                source, target = torch.triu_indices(nodes, nodes, offset=1, device=device)
                pair_probs = relation_probs[:, source, target]
                pair_weights = memory_weights[:, source, target]
                overall = torch.sum(pair_probs.unsqueeze(-1) * pair_weights, dim=-2)

                pair_probs_np = pair_probs.cpu().numpy()
                pair_weights_np = pair_weights.cpu().numpy()
                overall_np = overall.cpu().numpy()
                source_np = source.cpu().numpy()
                target_np = target.cpu().numpy()

                for batch_index, scene in enumerate(batch["scene"]):
                    network = int(batch["base_network"][batch_index])
                    subject = int(batch["subject"][batch_index])
                    role = network_roles[network]
                    sample_probs = pair_probs_np[batch_index]
                    sample_weights = pair_weights_np[batch_index]
                    sample_overall = overall_np[batch_index]
                    update_accumulator(
                        network_accumulators[network],
                        scene,
                        subject,
                        sample_overall,
                        sample_probs,
                        sample_weights,
                    )
                    update_accumulator(
                        scene_accumulators[scene],
                        scene,
                        subject,
                        sample_overall,
                        sample_probs,
                        sample_weights,
                    )
                    for pair_index in range(sample_overall.shape[0]):
                        row = {
                            "network": network,
                            "split": role,
                            "scene": scene,
                            "subject": subject,
                            "source_roi": int(source_np[pair_index]) + 1,
                            "target_roi": int(target_np[pair_index]) + 1,
                            "prob_00": float(sample_probs[pair_index, 0]),
                            "prob_10": float(sample_probs[pair_index, 1]),
                            "prob_01": float(sample_probs[pair_index, 2]),
                            "prob_11": float(sample_probs[pair_index, 3]),
                        }
                        row.update(
                            {
                                f"slot_{slot + 1:02d}": float(sample_overall[pair_index, slot])
                                for slot in range(slots)
                            }
                        )
                        pair_writer.writerow(row)

    assignment_path = output_dir / "selected_relation_assignment.csv"
    with assignment_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("slot_id", "null_weight", "directed_weight", "reciprocal_weight"))
        for slot, weights in enumerate(assignment, start=1):
            writer.writerow((slot, *[float(value) for value in weights]))

    dataset_path = output_dir / "dataset_retrieval_weights.csv"
    scene_path = output_dir / "scene_retrieval_weights.csv"
    relation_path = output_dir / "relation_specific_retrieval_weights.csv"
    write_wide_retrieval(dataset_path, network_accumulators, network_roles, slots)
    write_scene_retrieval(scene_path, scene_accumulators, slots)
    write_relation_statistics(relation_path, network_accumulators, network_roles, slots)

    retrieval_matrix = np.stack(
        [
            network_accumulators[network]["overall_sum"]
            / network_accumulators[network]["pair_count"]
            for network in range(1, 10)
        ]
    )
    figure_stem = output_dir / "memory_assignment_and_retrieval"
    plot_combined(assignment, retrieval_matrix, network_roles, figure_stem)

    metadata = {
        "checkpoint": str(checkpoint_path),
        "seed": int(checkpoint["seed"]),
        "fold": int(checkpoint_path.parents[1].name.split("_")[1]),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_val_loss": float(checkpoint["val_loss"]),
        "device": str(device),
        "model_frozen": all(not parameter.requires_grad for parameter in model.parameters()),
        "model_training_mode": model.training,
        "memory_slots": slots,
        "scenes": all_scenes,
        "network_roles": {str(key): value for key, value in network_roles.items()},
        "network_pair_counts": {
            str(network): network_accumulators[network]["pair_count"]
            for network in range(1, 10)
        },
        "weighting": "sum_c relation_probs[c] * memory_weights[c, slot]",
        "pair_selection": "upper triangular unordered ROI pairs; diagonal excluded",
    }
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(json.dumps(metadata, indent=2))
    print(f"dataset_retrieval_weights={dataset_path}")
    print(f"relation_specific_retrieval_weights={relation_path}")
    print(f"figure={figure_stem}")


if __name__ == "__main__":
    main()
