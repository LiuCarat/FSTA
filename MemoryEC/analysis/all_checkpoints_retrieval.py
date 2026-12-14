from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MemoryEC.data.simulation.loader import PROCESSED_DIR, base_network, make_dataloader
from MemoryEC.model.memory_ec import MemoryEC
from MemoryEC.analysis.scripts.common import resolve_device, role_mapping


CANDIDATE_RELATIONS = ("00_null", "10_forward", "01_reverse", "11_reciprocal")
ASSIGNMENT_RELATIONS = ("null", "directed", "reciprocal")
ANALYSIS_SEEDS = (42, 1234, 2024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path("MemoryEC/outputs/simulation/seeds"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("MemoryEC/analysis/results/all_checkpoints_retrieval"),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def new_network_accumulator(slots: int) -> dict:
    return {
        "pair_count": 0,
        "overall_sum": np.zeros(slots, dtype=np.float64),
        "candidate_probability_sum": np.zeros(4, dtype=np.float64),
        "candidate_raw_sum": np.zeros((4, slots), dtype=np.float64),
        "candidate_weighted_sum": np.zeros((4, slots), dtype=np.float64),
        "true_count": np.zeros(4, dtype=np.int64),
        "true_overall_sum": np.zeros((4, slots), dtype=np.float64),
        "true_branch_raw_sum": np.zeros((4, slots), dtype=np.float64),
        "true_branch_probability_sum": np.zeros(4, dtype=np.float64),
        "true_branch_weighted_sum": np.zeros((4, slots), dtype=np.float64),
        "scenes": set(),
        "subjects": set(),
    }


def update_network_accumulator(
    accumulator: dict,
    scene: str,
    subject: int,
    true_relation: np.ndarray,
    relation_probs: np.ndarray,
    memory_weights: np.ndarray,
    overall: np.ndarray,
) -> None:
    pair_count = overall.shape[0]
    accumulator["pair_count"] += pair_count
    accumulator["overall_sum"] += overall.sum(axis=0)
    accumulator["candidate_probability_sum"] += relation_probs.sum(axis=0)
    accumulator["candidate_raw_sum"] += memory_weights.sum(axis=0)
    accumulator["candidate_weighted_sum"] += (
        relation_probs[..., None] * memory_weights
    ).sum(axis=0)
    accumulator["scenes"].add(scene)
    accumulator["subjects"].add((scene, subject))

    for relation_index in range(4):
        mask = true_relation == relation_index
        count = int(mask.sum())
        if count == 0:
            continue
        accumulator["true_count"][relation_index] += count
        accumulator["true_overall_sum"][relation_index] += overall[mask].sum(axis=0)
        branch_weights = memory_weights[mask, relation_index]
        branch_probs = relation_probs[mask, relation_index]
        accumulator["true_branch_raw_sum"][relation_index] += branch_weights.sum(axis=0)
        accumulator["true_branch_probability_sum"][relation_index] += branch_probs.sum()
        accumulator["true_branch_weighted_sum"][relation_index] += (
            branch_probs[:, None] * branch_weights
        ).sum(axis=0)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_rows(
    seed: int,
    fold: int,
    checkpoint_label: str,
    assignment: np.ndarray,
    accumulators: dict[int, dict],
    network_roles: dict[int, str],
) -> dict[str, list[dict]]:
    assignment_rows = []
    network_rows = []
    candidate_rows = []
    true_rows = []
    count_rows = []
    slots = assignment.shape[0]

    for slot_id in range(1, slots + 1):
        for relation_index, relation in enumerate(ASSIGNMENT_RELATIONS):
            assignment_rows.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "checkpoint": checkpoint_label,
                    "slot_id": slot_id,
                    "relation": relation,
                    "assignment_weight": float(assignment[slot_id - 1, relation_index]),
                }
            )

    for network in range(1, 10):
        accumulator = accumulators[network]
        pair_count = accumulator["pair_count"]
        split = network_roles[network]
        common = {
            "seed": seed,
            "fold": fold,
            "checkpoint": checkpoint_label,
            "network": network,
            "split": split,
        }
        overall_mean = accumulator["overall_sum"] / pair_count
        for slot_index in range(slots):
            network_rows.append(
                {
                    **common,
                    "scene_count": len(accumulator["scenes"]),
                    "subject_count": len(accumulator["subjects"]),
                    "pair_count": pair_count,
                    "slot_id": slot_index + 1,
                    "mean_overall_retrieval_weight": float(overall_mean[slot_index]),
                }
            )

        for relation_index, relation in enumerate(CANDIDATE_RELATIONS):
            probability_sum = accumulator["candidate_probability_sum"][relation_index]
            mean_probability = probability_sum / pair_count
            raw_mean = accumulator["candidate_raw_sum"][relation_index] / pair_count
            weighted_mean = accumulator["candidate_weighted_sum"][relation_index] / pair_count
            normalized_weighted = (
                accumulator["candidate_weighted_sum"][relation_index] / probability_sum
                if probability_sum > 0
                else np.zeros(slots, dtype=np.float64)
            )
            for slot_index in range(slots):
                candidate_rows.append(
                    {
                        **common,
                        "relation_index": relation_index,
                        "relation": relation,
                        "pair_count": pair_count,
                        "slot_id": slot_index + 1,
                        "mean_prediction_probability": float(mean_probability),
                        "mean_raw_retrieval_weight": float(raw_mean[slot_index]),
                        "mean_probability_weighted_contribution": float(
                            weighted_mean[slot_index]
                        ),
                        "normalized_probability_weighted_retrieval_weight": float(
                            normalized_weighted[slot_index]
                        ),
                    }
                )

        for relation_index, relation in enumerate(CANDIDATE_RELATIONS):
            true_count = int(accumulator["true_count"][relation_index])
            branch_probability_sum = accumulator["true_branch_probability_sum"][relation_index]
            count_rows.append(
                {
                    **common,
                    "relation_index": relation_index,
                    "relation": relation,
                    "sample_count": true_count,
                }
            )
            if true_count == 0:
                overall_by_true = np.zeros(slots, dtype=np.float64)
                branch_raw = np.zeros(slots, dtype=np.float64)
                branch_weighted_mean = np.zeros(slots, dtype=np.float64)
                normalized_branch = np.zeros(slots, dtype=np.float64)
                mean_branch_probability = 0.0
            else:
                overall_by_true = accumulator["true_overall_sum"][relation_index] / true_count
                branch_raw = accumulator["true_branch_raw_sum"][relation_index] / true_count
                branch_weighted_mean = (
                    accumulator["true_branch_weighted_sum"][relation_index] / true_count
                )
                normalized_branch = (
                    accumulator["true_branch_weighted_sum"][relation_index]
                    / branch_probability_sum
                    if branch_probability_sum > 0
                    else np.zeros(slots, dtype=np.float64)
                )
                mean_branch_probability = branch_probability_sum / true_count
            for slot_index in range(slots):
                true_rows.append(
                    {
                        **common,
                        "relation_index": relation_index,
                        "relation": relation,
                        "sample_count": true_count,
                        "slot_id": slot_index + 1,
                        "mean_overall_retrieval_weight": float(
                            overall_by_true[slot_index]
                        ),
                        "mean_corresponding_branch_prediction_probability": float(
                            mean_branch_probability
                        ),
                        "mean_corresponding_branch_raw_retrieval_weight": float(
                            branch_raw[slot_index]
                        ),
                        "mean_corresponding_branch_weighted_contribution": float(
                            branch_weighted_mean[slot_index]
                        ),
                        "normalized_corresponding_branch_probability_weighted_weight": float(
                            normalized_branch[slot_index]
                        ),
                    }
                )

    return {
        "assignment": assignment_rows,
        "network": network_rows,
        "candidate": candidate_rows,
        "true": true_rows,
        "counts": count_rows,
    }


def write_checkpoint_outputs(output_dir: Path, rows: dict[str, list[dict]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "relation_assignment.csv",
        rows["assignment"],
        list(rows["assignment"][0]),
    )
    write_csv(
        output_dir / "network_retrieval_weights.csv",
        rows["network"],
        list(rows["network"][0]),
    )
    write_csv(
        output_dir / "candidate_relation_retrieval_weights.csv",
        rows["candidate"],
        list(rows["candidate"][0]),
    )
    write_csv(
        output_dir / "true_relation_retrieval_weights.csv",
        rows["true"],
        list(rows["true"][0]),
    )
    write_csv(
        output_dir / "true_relation_counts.csv",
        rows["counts"],
        list(rows["counts"][0]),
    )

    assignment_by_slot = defaultdict(dict)
    for row in rows["assignment"]:
        assignment_by_slot[row["slot_id"]][row["relation"]] = row["assignment_weight"]
    assignment_wide = [
        {
            "slot_id": slot_id,
            "null_weight": values["null"],
            "directed_weight": values["directed"],
            "reciprocal_weight": values["reciprocal"],
        }
        for slot_id, values in sorted(assignment_by_slot.items())
    ]
    write_csv(
        output_dir / "selected_relation_assignment.csv",
        assignment_wide,
        list(assignment_wide[0]),
    )

    network_by_id = defaultdict(dict)
    network_meta = {}
    for row in rows["network"]:
        network = row["network"]
        network_meta[network] = {
            "network": network,
            "split": row["split"],
            "scene_count": row["scene_count"],
            "subject_count": row["subject_count"],
            "pair_count": row["pair_count"],
        }
        network_by_id[network][row["slot_id"]] = row["mean_overall_retrieval_weight"]
    network_wide = []
    for network in sorted(network_by_id):
        row = network_meta[network]
        row.update(
            {
                f"slot_{slot_id:02d}": weight
                for slot_id, weight in sorted(network_by_id[network].items())
            }
        )
        network_wide.append(row)
    write_csv(
        output_dir / "dataset_retrieval_weights.csv",
        network_wide,
        list(network_wide[0]),
    )

    write_csv(
        output_dir / "relation_specific_retrieval_weights.csv",
        rows["candidate"],
        list(rows["candidate"][0]),
    )


def pair_header(slots: int) -> list[str]:
    fields = [
        "seed",
        "fold",
        "network",
        "split",
        "scene",
        "subject",
        "pair_id",
        "source_roi",
        "target_roi",
        "true_forward_edge",
        "true_reverse_edge",
        "true_relation_index",
        "true_relation",
        *[f"prob_{relation}" for relation in CANDIDATE_RELATIONS],
    ]
    fields.extend(f"overall_slot_{slot:02d}" for slot in range(1, slots + 1))
    for relation in CANDIDATE_RELATIONS:
        fields.extend(
            f"weight_{relation}_slot_{slot:02d}" for slot in range(1, slots + 1)
        )
    return fields


def analyze_checkpoint(
    checkpoint_path: Path,
    experiment_dir: Path,
    output_root: Path,
    all_scenes: list[str],
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, list[dict]], dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    seed = int(checkpoint["seed"])
    fold = int(checkpoint_path.parents[1].name.split("_")[1])
    split = json.loads((checkpoint_path.parents[1] / "split.json").read_text(encoding="utf-8"))
    network_roles = role_mapping(split)
    checkpoint_label = checkpoint_path.relative_to(experiment_dir).as_posix()
    checkpoint_output = output_root / f"seed_{seed}" / f"fold_{fold:02d}"
    checkpoint_output.mkdir(parents=True, exist_ok=True)

    model = MemoryEC.from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    model.requires_grad_(False)
    assignment = torch.softmax(model.memory.relation_assignment.detach(), dim=-1).cpu().numpy()
    slots = assignment.shape[0]
    accumulators = defaultdict(lambda: new_network_accumulator(slots))

    pair_path = checkpoint_output / "pair_retrieval_data.csv.gz"
    header = pair_header(slots)
    loader = make_dataloader(
        "test",
        batch_size=batch_size,
        seed=seed,
        balanced=False,
        scenes=all_scenes,
    )
    with gzip.open(pair_path, "wt", newline="", encoding="utf-8", compresslevel=6) as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        with torch.inference_mode():
            for batch in loader:
                _, aux = model(batch["bold"].to(device), return_aux=True)
                relation_probs = aux["relation_probs"]
                memory_weights = aux["memory_weights"]
                adjacency = batch["adj"].to(device)
                nodes = adjacency.shape[-1]
                source, target = torch.triu_indices(nodes, nodes, offset=1, device=device)
                pair_probs = relation_probs[:, source, target]
                pair_weights = memory_weights[:, source, target]
                overall = torch.sum(pair_probs.unsqueeze(-1) * pair_weights, dim=-2)
                forward_edge = adjacency[:, source, target].long()
                reverse_edge = adjacency[:, target, source].long()
                true_relation = forward_edge + 2 * reverse_edge

                probs_np = pair_probs.cpu().numpy()
                weights_np = pair_weights.cpu().numpy()
                overall_np = overall.cpu().numpy()
                forward_np = forward_edge.cpu().numpy()
                reverse_np = reverse_edge.cpu().numpy()
                true_np = true_relation.cpu().numpy()
                source_np = source.cpu().numpy()
                target_np = target.cpu().numpy()

                for batch_index, scene in enumerate(batch["scene"]):
                    network = int(batch["base_network"][batch_index])
                    subject = int(batch["subject"][batch_index])
                    split_name = network_roles[network]
                    update_network_accumulator(
                        accumulators[network],
                        scene,
                        subject,
                        true_np[batch_index],
                        probs_np[batch_index],
                        weights_np[batch_index],
                        overall_np[batch_index],
                    )
                    for pair_index in range(len(source_np)):
                        relation_index = int(true_np[batch_index, pair_index])
                        row = [
                            seed,
                            fold,
                            network,
                            split_name,
                            scene,
                            subject,
                            pair_index + 1,
                            int(source_np[pair_index]) + 1,
                            int(target_np[pair_index]) + 1,
                            int(forward_np[batch_index, pair_index]),
                            int(reverse_np[batch_index, pair_index]),
                            relation_index,
                            CANDIDATE_RELATIONS[relation_index],
                            *probs_np[batch_index, pair_index].tolist(),
                            *overall_np[batch_index, pair_index].tolist(),
                            *weights_np[batch_index, pair_index].reshape(-1).tolist(),
                        ]
                        writer.writerow(row)

    rows = checkpoint_rows(
        seed,
        fold,
        checkpoint_label,
        assignment,
        accumulators,
        network_roles,
    )
    write_checkpoint_outputs(checkpoint_output, rows)
    metadata = {
        "seed": seed,
        "fold": fold,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_val_loss": float(checkpoint["val_loss"]),
        "device": str(device),
        "model_frozen": all(not parameter.requires_grad for parameter in model.parameters()),
        "model_training_mode": model.training,
        "memory_slots": slots,
        "network_roles": {str(key): value for key, value in network_roles.items()},
        "network_pair_counts": {
            str(network): int(accumulators[network]["pair_count"])
            for network in range(1, 10)
        },
        "pair_file": pair_path.name,
        "pair_file_format": "gzip-compressed CSV",
        "direction_definition": (
            "For source_roi < target_roi: forward=A[source,target], "
            "reverse=A[target,source], relation=forward+2*reverse"
        ),
        "candidate_order": list(CANDIDATE_RELATIONS),
        "overall_weight": "sum_c relation_probability[c] * memory_weight[c, slot]",
        "normalized_candidate_weight": (
            "sum_pairs p_c*w_c divided by sum_pairs p_c; each relation row sums to one"
        ),
        "pair_mask": "upper triangular unordered ROI pairs; diagonal excluded",
    }
    (checkpoint_output / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return rows, metadata


def main() -> None:
    args = parse_args()
    experiment_dir = args.experiment_dir.resolve()
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    all_scenes = sorted(path.stem for path in PROCESSED_DIR.glob("*.npz"))
    checkpoint_paths = []
    for seed in ANALYSIS_SEEDS:
        checkpoint_paths.extend(
            experiment_dir.glob(
                f"seed_{seed}/repeat_*/fold_*/MemoryEC/MemoryEC_best.pt"
            )
        )
    checkpoint_paths.sort()
    if len(checkpoint_paths) != 27:
        raise RuntimeError(f"Expected 27 best checkpoints, found {len(checkpoint_paths)}")

    checkpoint_index = []
    for path in checkpoint_paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        checkpoint_index.append((int(checkpoint["seed"]), path))
    checkpoint_index.sort(key=lambda item: (item[0], item[1].as_posix()))

    combined = {
        "assignment": [],
        "network": [],
        "candidate": [],
        "true": [],
        "counts": [],
    }
    metadata_rows = []
    for index, (_, checkpoint_path) in enumerate(checkpoint_index, start=1):
        print(f"[{index:02d}/27] {checkpoint_path.relative_to(experiment_dir)}", flush=True)
        rows, metadata = analyze_checkpoint(
            checkpoint_path,
            experiment_dir,
            output_root,
            all_scenes,
            args.batch_size,
            device,
        )
        for name in combined:
            combined[name].extend(rows[name])
        metadata_rows.append(metadata)

    combined_dir = output_root / "combined"
    combined_dir.mkdir(exist_ok=True)
    filenames = {
        "assignment": "relation_assignment_all.csv",
        "network": "network_retrieval_weights_all.csv",
        "candidate": "candidate_relation_retrieval_weights_all.csv",
        "true": "true_relation_retrieval_weights_all.csv",
        "counts": "true_relation_counts_all.csv",
    }
    for name, filename in filenames.items():
        write_csv(combined_dir / filename, combined[name], list(combined[name][0]))

    manifest = {
        "checkpoint_count": len(metadata_rows),
        "seeds": sorted({row["seed"] for row in metadata_rows}),
        "folds": sorted({row["fold"] for row in metadata_rows}),
        "device": str(device),
        "scenes": all_scenes,
        "pair_storage": "one gzip-compressed CSV per seed/fold",
        "combined_row_counts": {name: len(rows) for name, rows in combined.items()},
        "checkpoints": metadata_rows,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (output_root / "README.md").write_text(
        """# All-checkpoint Memory Retrieval Analysis

This directory contains frozen-model retrieval statistics for seeds 42, 1234,
and 2024 across all nine cross-validation folds.

## Direction convention

For each upper-triangular ROI pair with `source_roi < target_roi`:

- `true_forward_edge = A[source_roi, target_roi]`
- `true_reverse_edge = A[target_roi, source_roi]`
- `true_relation_index = true_forward_edge + 2 * true_reverse_edge`
- relation order: `00_null`, `10_forward`, `01_reverse`, `11_reciprocal`

The diagonal is excluded and each unordered ROI pair is counted once.

## Retrieval definitions

- Overall retrieval: `sum_c p(c) * w(c, slot)`.
- Raw candidate retrieval: mean of `w(c, slot)` over pairs.
- Probability-weighted contribution: mean of `p(c) * w(c, slot)` over pairs.
- Normalized probability-weighted retrieval: `sum p(c)w(c, slot) / sum p(c)`.

The normalized candidate retrieval weights sum to one across slots for each
checkpoint, network, and candidate relation.

## Per-checkpoint files

- `pair_retrieval_data.csv.gz`: pair-level labels, relation probabilities,
  integrated retrieval weights, and all four raw candidate retrieval vectors.
- `relation_assignment.csv`: long-form adaptive relation assignment.
- `selected_relation_assignment.csv`: legacy-compatible 16 x 3 wide table.
- `network_retrieval_weights.csv`: long-form network-level overall retrieval.
- `dataset_retrieval_weights.csv`: legacy-compatible 9 x 16 wide table.
- `candidate_relation_retrieval_weights.csv`: candidate-branch statistics.
- `true_relation_retrieval_weights.csv`: statistics grouped by true relation.
- `true_relation_counts.csv`: true-relation sample counts.
- `analysis_metadata.json`: checkpoint, split, direction, and normalization metadata.

The `combined` directory concatenates every network-level and relation-level
table across all 27 checkpoints. Slot identifiers remain checkpoint-local and
are not aligned across checkpoints.
""",
        encoding="utf-8",
    )
    print(json.dumps(manifest["combined_row_counts"], indent=2))
    print(f"output_root={output_root}")


if __name__ == "__main__":
    main()
