"""Export final-checkpoint EC and memory statistics without plotting or retraining."""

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

from MemoryEC.data.real.loader import load_mtlnet
from MemoryEC.data.simulation.loader import SPLITS_PATH, base_network, load_splits, make_dataloader
from MemoryEC.model.memory_ec import MemoryEC
from MemoryEC.train import resolve_device
from MemoryEC.utils import adaptive_threshold, configure_determinism, zero_diagonal

DEFAULT_EXPERIMENT = Path(
    "MemoryEC/outputs/real/all_simulations_to_mtlnet_MemoryEC_hybrid_r1_"
    "relation_heads_best_lag5_i16_lags1-2-3_smooth"
)
CANDIDATES = ("00_null", "10_forward", "01_reverse", "11_reciprocal")
LOGICAL_RELATIONS = ("null", "directed", "reciprocal")
FOCUS_EDGES = {
    ("BA35", "BA36"): "BA35<->BA36", ("BA36", "BA35"): "BA35<->BA36",
    ("BA35", "ERC"): "BA35<->ERC<->SUB<->CA1", ("ERC", "BA35"): "BA35<->ERC<->SUB<->CA1",
    ("ERC", "SUB"): "BA35<->ERC<->SUB<->CA1", ("SUB", "ERC"): "BA35<->ERC<->SUB<->CA1",
    ("SUB", "CA1"): "BA35<->ERC<->SUB<->CA1", ("CA1", "SUB"): "BA35<->ERC<->SUB<->CA1",
    ("CA1", "CA23DG"): "CA1<->CA23DG", ("CA23DG", "CA1"): "CA1<->CA23DG",
    ("ERC", "CA23DG"): "ERC->CA23DG",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_EXPERIMENT / "repeat_01/MemoryEC_best.pt")
    parser.add_argument("--output-dir", type=Path, default=Path("MemoryEC/outputs/analysis/final_transfer_statistics"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args(argv)


def next_output_directory(path: Path) -> Path:
    if not path.exists():
        return path
    index = 2
    while (candidate := path.parent / f"{path.name}_run{index:02d}").exists():
        index += 1
    return candidate


def write_csv(path: Path, rows: list[dict], compress: bool = False) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if compress:
        handle = gzip.open(path, "wt", newline="", encoding="utf-8")
    else:
        handle = path.open("w", newline="", encoding="utf-8")
    with handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_model(path: Path, device: torch.device) -> tuple[MemoryEC, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = MemoryEC.from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().requires_grad_(False)
    return model, checkpoint


def logical_relation(indices: np.ndarray) -> np.ndarray:
    return np.where(indices == 0, 0, np.where(indices == 3, 2, 1))


def direction_supported_retrieval(probs: np.ndarray, weights: np.ndarray, reverse: bool = False) -> np.ndarray:
    directed = 2 if reverse else 1
    numerator = probs[..., directed, None] * weights[..., directed, :] + probs[..., 3, None] * weights[..., 3, :]
    denominator = probs[..., directed] + probs[..., 3]
    return numerator / np.maximum(denominator[..., None], np.finfo(np.float32).eps)


def assignment_exports(model: MemoryEC, output_dir: Path) -> None:
    assignment = model.memory.relation_assignment.softmax(dim=-1).detach().cpu().numpy()
    rows = []
    for slot, values in enumerate(assignment, start=1):
        rows.append({
            "slot_id": slot,
            "null_weight": float(values[0]),
            "directed_weight": float(values[1]),
            "reciprocal_weight": float(values[2]),
            "dominant_relation": LOGICAL_RELATIONS[int(values.argmax())],
            "dominant_weight": float(values.max()),
        })
    write_csv(output_dir / "relation_assignment.csv", rows)
    np.save(output_dir / "relation_assignment.npy", assignment)


def real_inference(model: MemoryEC, side: str, ratio: float, device: torch.device, batch_size: int, output_dir: Path) -> dict:
    data = load_mtlnet(side)
    bold = data["bold"]
    subjects, nodes, slots = len(bold), bold.shape[-1], model.memory_slots
    relation_probs = np.empty((subjects, nodes, nodes, 4), dtype=np.float32)
    evidence = np.empty_like(relation_probs)
    weights = np.empty((subjects, nodes, nodes, 4, slots), dtype=np.float32)
    edge_probs = np.empty((subjects, nodes, nodes), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, subjects, batch_size):
            stop = min(start + batch_size, subjects)
            logits, aux = model(torch.from_numpy(bold[start:stop]).float().to(device), return_aux=True)
            edge_probs[start:stop] = logits.sigmoid().cpu().numpy()
            relation_probs[start:stop] = aux["relation_probs"].cpu().numpy()
            evidence[start:stop] = aux["memory_logits"].cpu().numpy()
            weights[start:stop] = aux["memory_weights"].cpu().numpy()

    edge_probs = zero_diagonal(edge_probs)
    group_probs = zero_diagonal(edge_probs.mean(axis=0))
    threshold = adaptive_threshold(group_probs, ratio)
    group_binary = zero_diagonal((group_probs >= threshold).astype(np.uint8))
    reference = data["adj"].astype(np.uint8)
    roi_names = data["roi_names"].astype(str)
    subject_ids = data["subject_ids"]
    memory_probs = torch.from_numpy(evidence).softmax(dim=-1).numpy()
    comprehensive = np.sum(relation_probs[..., None] * weights, axis=-2)
    side_dir = output_dir / side
    side_dir.mkdir(parents=True)

    arrays = {
        "reference_adjacency": reference,
        "group_prediction_probability": group_probs,
        "group_prediction_binary": group_binary,
        "subject_prediction_probability": edge_probs,
        "subject_relation_probabilities": relation_probs,
        "subject_memory_evidence": evidence,
        "subject_memory_relation_probabilities": memory_probs,
        "subject_candidate_memory_weights": weights,
        "subject_comprehensive_memory_weights": comprehensive,
    }
    for name, array in arrays.items():
        np.save(side_dir / f"{name}.npy", array)
    write_csv(side_dir / "roi_order.csv", [
        {"roi_index": index, "roi_name": name, "coordinate_available": False}
        for index, name in enumerate(roi_names)
    ])

    edge_rows, subject_edge_rows = [], []
    for source in range(nodes):
        for target in range(nodes):
            if source == target:
                continue
            expected, predicted = int(reference[source, target]), int(group_binary[source, target])
            status = "matched" if expected and predicted else "extra" if predicted else "missed" if expected else "true_negative"
            focus = FOCUS_EDGES.get((roi_names[source], roi_names[target]), "")
            edge_rows.append({
                "hemisphere": side, "source_index": source, "target_index": target,
                "source_roi": roi_names[source], "target_roi": roi_names[target],
                "reference_label": expected, "prediction_probability": float(group_probs[source, target]),
                "prediction_binary": predicted, "status": status, "focus_pathway": focus,
            })
            for subject_index, subject_id in enumerate(subject_ids):
                subject_edge_rows.append({
                    "hemisphere": side, "subject_id": int(subject_id),
                    "source_index": source, "target_index": target,
                    "source_roi": roi_names[source], "target_roi": roi_names[target],
                    "reference_label": expected,
                    "prediction_probability": float(edge_probs[subject_index, source, target]),
                    "group_prediction_binary": predicted, "group_status": status, "focus_pathway": focus,
                })
    write_csv(side_dir / "effective_connectivity.csv", edge_rows)
    write_csv(side_dir / "focus_pathways.csv", [row for row in edge_rows if row["focus_pathway"]])
    write_csv(side_dir / "subject_edge_probabilities.csv.gz", subject_edge_rows, compress=True)

    upper_source, upper_target = np.triu_indices(nodes, k=1)
    metric_rows, candidate_rows, candidate_summary_rows, pair_rows, directed_rows = [], [], [], [], []
    dominant_matrix = np.zeros((nodes, nodes), dtype=np.int16)
    slot_matrices = np.zeros((slots, nodes, nodes), dtype=np.float32)
    distributions = {
        "comprehensive": np.zeros((3, slots), dtype=np.float64),
        "fixed_candidate": np.zeros((3, slots), dtype=np.float64),
        "counts": np.zeros(3, dtype=np.int64),
    }
    for pair_id, (source, target) in enumerate(zip(upper_source, upper_target)):
        true_index = int(reference[source, target] + 2 * reference[target, source])
        logical_index = int(logical_relation(np.asarray(true_index)))
        pair_overall = comprehensive[:, source, target]
        corresponding = weights[:, source, target, true_index]
        distributions["comprehensive"][logical_index] += pair_overall.sum(axis=0)
        distributions["fixed_candidate"][logical_index] += corresponding.sum(axis=0)
        distributions["counts"][logical_index] += subjects
        for subject_index, subject_id in enumerate(subject_ids):
            row = {
                "hemisphere": side, "subject_id": int(subject_id), "pair_id": pair_id,
                "source_index": int(source), "target_index": int(target),
                "source_roi": roi_names[source], "target_roi": roi_names[target],
                "true_relation_index": true_index, "true_relation": CANDIDATES[true_index],
                "forward_edge_probability": float(edge_probs[subject_index, source, target]),
                "reverse_edge_probability": float(edge_probs[subject_index, target, source]),
            }
            for candidate_index, candidate in enumerate(CANDIDATES):
                row[f"prob_{candidate}"] = float(relation_probs[subject_index, source, target, candidate_index])
                row[f"evidence_{candidate}"] = float(evidence[subject_index, source, target, candidate_index])
                row[f"memory_prob_{candidate}"] = float(memory_probs[subject_index, source, target, candidate_index])
                candidate_row = {
                    "hemisphere": side, "subject_id": int(subject_id), "pair_id": pair_id,
                    "source_index": int(source), "target_index": int(target),
                    "source_roi": roi_names[source], "target_roi": roi_names[target],
                    "true_relation": CANDIDATES[true_index], "candidate_relation": candidate,
                    "relation_probability": float(relation_probs[subject_index, source, target, candidate_index]),
                    "memory_evidence": float(evidence[subject_index, source, target, candidate_index]),
                    "memory_relation_probability": float(memory_probs[subject_index, source, target, candidate_index]),
                }
                candidate_row.update({
                    f"slot_{slot + 1:03d}": float(weights[subject_index, source, target, candidate_index, slot])
                    for slot in range(slots)
                })
                candidate_rows.append(candidate_row)
            metric_rows.append(row)

        mean, std = pair_overall.mean(axis=0), pair_overall.std(axis=0, ddof=1)
        dominant = int(mean.argmax())
        for slot in range(slots):
            pair_rows.append({
                "hemisphere": side, "pair_id": pair_id,
                "source_roi": roi_names[source], "target_roi": roi_names[target],
                "true_relation": CANDIDATES[true_index], "slot_id": slot + 1,
                "mean_comprehensive_weight": float(mean[slot]), "subject_sd": float(std[slot]),
                "dominant_slot": dominant + 1, "dominant_slot_weight": float(mean[dominant]),
            })
        for candidate_index, candidate in enumerate(CANDIDATES):
            candidate_values = weights[:, source, target, candidate_index]
            candidate_mean = candidate_values.mean(axis=0)
            candidate_std = candidate_values.std(axis=0, ddof=1)
            candidate_dominant = int(candidate_mean.argmax())
            for slot in range(slots):
                candidate_summary_rows.append({
                    "hemisphere": side, "pair_id": pair_id,
                    "source_roi": roi_names[source], "target_roi": roi_names[target],
                    "true_relation": CANDIDATES[true_index], "candidate_relation": candidate,
                    "mean_relation_probability": float(relation_probs[:, source, target, candidate_index].mean()),
                    "slot_id": slot + 1,
                    "mean_raw_retrieval_weight": float(candidate_mean[slot]),
                    "subject_sd": float(candidate_std[slot]),
                    "dominant_slot": candidate_dominant + 1,
                    "dominant_slot_weight": float(candidate_mean[candidate_dominant]),
                })
        forward = direction_supported_retrieval(relation_probs[:, source, target], weights[:, source, target])
        reverse = direction_supported_retrieval(relation_probs[:, source, target], weights[:, source, target], True)
        for edge_source, edge_target, values in ((source, target, forward), (target, source, reverse)):
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            dominant = int(mean.argmax())
            dominant_matrix[edge_source, edge_target] = dominant + 1
            slot_matrices[:, edge_source, edge_target] = mean
            for slot in range(slots):
                directed_rows.append({
                    "hemisphere": side, "source_index": int(edge_source), "target_index": int(edge_target),
                    "source_roi": roi_names[edge_source], "target_roi": roi_names[edge_target],
                    "reference_label": int(reference[edge_source, edge_target]), "slot_id": slot + 1,
                    "mean_direction_supported_weight": float(mean[slot]), "subject_sd": float(std[slot]),
                    "dominant_slot": dominant + 1, "dominant_slot_weight": float(mean[dominant]),
                })
    write_csv(side_dir / "subject_pair_metrics.csv.gz", metric_rows, compress=True)
    write_csv(side_dir / "subject_candidate_memory_weights.csv.gz", candidate_rows, compress=True)
    write_csv(side_dir / "pair_candidate_retrieval_summary.csv", candidate_summary_rows)
    write_csv(side_dir / "pair_comprehensive_retrieval_summary.csv", pair_rows)
    write_csv(side_dir / "directed_edge_retrieval_summary.csv", directed_rows)
    np.save(side_dir / "dominant_slot_matrix.npy", dominant_matrix)
    np.save(side_dir / "direction_supported_slot_weight_matrices.npy", slot_matrices)
    counts = {status: sum(row["status"] == status for row in edge_rows) for status in ("matched", "extra", "missed", "true_negative")}
    return {
        "side": side, "threshold": threshold, "counts": counts,
        "relation_distributions": distributions, "roi_names": roi_names.tolist(), "subject_count": subjects,
    }


def simulation_inference(model: MemoryEC, device: torch.device, batch_size: int, output_dir: Path) -> dict:
    split = load_splits(SPLITS_PATH)
    scenes = [scene for role in ("train", "val", "test") for scene in split[role]["scenes"]]
    original_roles = {scene: role for role in ("train", "val", "test") for scene in split[role]["scenes"]}
    loader = make_dataloader("test", batch_size=batch_size, seed=42, balanced=False, scenes=scenes)
    slots = model.memory_slots
    comprehensive_sum = np.zeros((3, slots), dtype=np.float64)
    fixed_sum = np.zeros((3, slots), dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    network_sum = defaultdict(lambda: np.zeros((3, slots), dtype=np.float64))
    network_counts = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    network_subjects = defaultdict(set)
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            _, aux = model(batch["bold"].to(device), return_aux=True)
            probs, weights = aux["relation_probs"], aux["memory_weights"]
            nodes = probs.shape[1]
            source, target = torch.triu_indices(nodes, nodes, offset=1, device=device)
            pair_probs, pair_weights = probs[:, source, target], weights[:, source, target]
            overall = torch.sum(pair_probs.unsqueeze(-1) * pair_weights, dim=-2)
            adjacency = batch["adj"].to(device)
            true_relation = adjacency[:, source, target].long() + 2 * adjacency[:, target, source].long()
            for sample_index, scene in enumerate(batch["scene"]):
                network = int(batch["base_network"][sample_index])
                network_subjects[network].add((scene, int(batch["subject"][sample_index])))
                exact = true_relation[sample_index].cpu().numpy()
                logical = logical_relation(exact)
                overall_np, weights_np = overall[sample_index].cpu().numpy(), pair_weights[sample_index].cpu().numpy()
                for relation_index in range(3):
                    mask = logical == relation_index
                    count = int(mask.sum())
                    if not count:
                        continue
                    corresponding = weights_np[mask][np.arange(count), exact[mask]]
                    comprehensive_sum[relation_index] += overall_np[mask].sum(axis=0)
                    fixed_sum[relation_index] += corresponding.sum(axis=0)
                    counts[relation_index] += count
                    network_sum[network][relation_index] += overall_np[mask].sum(axis=0)
                    network_counts[network][relation_index] += count
            if batch_index == 1 or batch_index % 10 == 0 or batch_index == len(loader):
                print(f"Simulation inference: batch {batch_index}/{len(loader)}", flush=True)
    comprehensive_mean, fixed_mean = comprehensive_sum / counts[:, None], fixed_sum / counts[:, None]
    rows = []
    for relation_index, relation in enumerate(LOGICAL_RELATIONS):
        for slot in range(slots):
            rows.append({
                "domain": "simulation_source_training",
                "training_membership": "all_18_scenes_used_for_checkpoint_training",
                "relation": relation, "sample_count": int(counts[relation_index]), "slot_id": slot + 1,
                "mean_comprehensive_weight": float(comprehensive_mean[relation_index, slot]),
                "mean_fixed_corresponding_candidate_weight": float(fixed_mean[relation_index, slot]),
            })
    write_csv(output_dir / "simulation_relation_retrieval.csv", rows)
    network_rows = []
    for network in range(1, 10):
        network_scenes = [scene for scene in scenes if base_network(scene) == network]
        for relation_index, relation in enumerate(LOGICAL_RELATIONS):
            relation_count = int(network_counts[network][relation_index])
            mean = (
                network_sum[network][relation_index] / relation_count
                if relation_count else np.full(slots, np.nan)
            )
            for slot in range(slots):
                network_rows.append({
                    "network": network, "original_legacy_split": original_roles[network_scenes[0]],
                    "checkpoint_training_membership": "source_training", "scene_count": len(network_scenes),
                    "subject_count": len(network_subjects[network]), "relation": relation,
                    "sample_count": relation_count, "slot_id": slot + 1,
                    "mean_comprehensive_weight": float(mean[slot]),
                })
    write_csv(output_dir / "simulation_network_relation_retrieval.csv", network_rows)
    return {"comprehensive": comprehensive_mean, "fixed_candidate": fixed_mean, "counts": counts, "scenes": scenes}


def overlap_exports(simulation: dict, real_results: list[dict], output_dir: Path) -> None:
    overlap_rows, distribution_rows = [], []
    for result in real_results:
        real = result["relation_distributions"]
        for method in ("comprehensive", "fixed_candidate"):
            simulation_values = simulation[method]
            real_values = real[method] / real["counts"][:, None]
            for domain, values, counts in (
                ("simulation_source_training", simulation_values, simulation["counts"]),
                (f"mtlnet_{result['side']}", real_values, real["counts"]),
            ):
                for relation_index, relation in enumerate(LOGICAL_RELATIONS):
                    for slot in range(values.shape[1]):
                        distribution_rows.append({
                            "hemisphere_comparison": result["side"], "method": method,
                            "domain": domain, "relation": relation, "sample_count": int(counts[relation_index]),
                            "slot_id": slot + 1, "mean_retrieval_weight": float(values[relation_index, slot]),
                        })
            for sim_index, sim_relation in enumerate(LOGICAL_RELATIONS):
                for real_index, real_relation in enumerate(LOGICAL_RELATIONS):
                    first, second = simulation_values[sim_index], real_values[real_index]
                    overlap_rows.append({
                        "hemisphere": result["side"], "method": method,
                        "simulation_relation": sim_relation, "real_relation": real_relation,
                        "histogram_intersection_overlap": float(np.minimum(first, second).sum()),
                        "cosine_similarity": float(np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))),
                        "simulation_sample_count": int(simulation["counts"][sim_index]),
                        "real_sample_count": int(real["counts"][real_index]),
                    })
    write_csv(output_dir / "sim_to_real_relation_distributions.csv", distribution_rows)
    write_csv(output_dir / "sim_to_real_retrieval_overlap_3x3.csv", overlap_rows)


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    configure_determinism()
    device = resolve_device(args.device)
    checkpoint_path = args.checkpoint.resolve()
    experiment_dir = checkpoint_path.parents[1]
    config = json.loads((experiment_dir / "config.json").read_text(encoding="utf-8"))
    ratio = float(config["ratio"])
    output_dir = next_output_directory(args.output_dir.resolve())
    output_dir.mkdir(parents=True)
    model, checkpoint = load_model(checkpoint_path, device)
    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print(f"Frozen eval inference; ratio={ratio}; slots={model.memory_slots}; device={device}", flush=True)
    assignment_exports(model, output_dir)
    real_results = []
    for side in ("left", "right"):
        print(f"MTLnet {side}: extracting EC and memory statistics", flush=True)
        result = real_inference(model, side, ratio, device, args.batch_size, output_dir)
        real_results.append(result)
        print(f"MTLnet {side}: threshold={result['threshold']:.6f}; {result['counts']}", flush=True)
    print("Simulation source domain: all 18 checkpoint-training scenes", flush=True)
    simulation = simulation_inference(model, device, args.batch_size, output_dir)
    overlap_exports(simulation, real_results, output_dir)

    coordinate_candidates = []
    for root in (PROJECT_ROOT / "dataset/MTLnet", PROJECT_ROOT / "MemoryEC/data/real"):
        for path in root.rglob("*"):
            if path.is_file() and any(token in path.name.lower() for token in ("coord", "centroid", ".node")):
                coordinate_candidates.append(str(path.relative_to(PROJECT_ROOT)))
    coordinate_status = {
        "reliable_roi_coordinates_available": False,
        "segmentation_file_available": False,
        "coordinate_candidates_found": coordinate_candidates,
        "note": "MTLnet contains ROI time courses and structural summary CSV files, but no ROI coordinates, atlas segmentation, or BrainNet .node file. No coordinates were synthesized.",
    }
    save_json(output_dir / "coordinate_availability.json", coordinate_status)
    save_json(output_dir / "data_dictionary.json", {
        "scope": "Frozen checkpoint inference only; no training, fine-tuning, threshold search, or plotting.",
        "common": {
            "relation_assignment.csv": "128 Slot soft assignments over Null, Directed, and Reciprocal.",
            "simulation_relation_retrieval.csv": "Source-training simulation retrieval distributions grouped by true logical relation.",
            "simulation_network_relation_retrieval.csv": "Per-network source-training comprehensive retrieval summaries.",
            "sim_to_real_relation_distributions.csv": "Slot distributions used for overlap comparisons.",
            "sim_to_real_retrieval_overlap_3x3.csv": "Left/right 3x3 simulation-to-real relation overlap matrices for comprehensive and fixed-candidate retrieval.",
        },
        "per_hemisphere": {
            "effective_connectivity.csv": "All 42 non-diagonal directed group edges with reference, probability, binary prediction, and status.",
            "focus_pathways.csv": "Requested hippocampal pathways, copied from the complete EC table.",
            "subject_edge_probabilities.csv.gz": "All 23 subjects and all 42 directed edges.",
            "subject_pair_metrics.csv.gz": "All unordered ROI pairs with four relation probabilities, four Memory Evidence values, Memory-only probabilities, and both directed edge probabilities.",
            "subject_candidate_memory_weights.csv.gz": "All subjects, unordered pairs, four candidate branches, and all 128 raw Slot weights.",
            "pair_candidate_retrieval_summary.csv": "Candidate-specific mean, subject SD, and dominant Slot for every unordered pair.",
            "pair_comprehensive_retrieval_summary.csv": "Prediction-probability-weighted comprehensive retrieval mean, subject SD, and dominant Slot.",
            "directed_edge_retrieval_summary.csv": "Direction-supported (10+11 or 01+11) Slot weights for every directed edge.",
            "reference_adjacency.npy": "7x7 reference adjacency.",
            "group_prediction_probability.npy": "7x7 group mean final edge probabilities.",
            "group_prediction_binary.npy": "7x7 ratio-thresholded group prediction.",
            "dominant_slot_matrix.npy": "7x7 one-based dominant direction-supported Slot IDs; diagonal is zero.",
            "direction_supported_slot_weight_matrices.npy": "128x7x7 direction-supported mean retrieval weights.",
            "subject_candidate_memory_weights.npy": "23x7x7x4x128 complete raw retrieval tensor.",
        },
        "candidate_order": list(CANDIDATES),
        "direction_supported_definition": "For i->j: (p10*w10 + p11*w11)/(p10+p11); for j->i: (p01*w01 + p11*w11)/(p01+p11).",
        "comprehensive_definition": "sum_c p_c*w_c over 00, 10, 01, 11.",
    })
    save_json(output_dir / "experiment_summary.json", {
        "checkpoint": str(checkpoint_path), "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_selection": checkpoint.get("selection"), "checkpoint_training_loss": checkpoint.get("training_loss"),
        "model_config": checkpoint["model_config"], "threshold_method": "ratio", "ratio": ratio,
        "simulation_domain_status": "source training data: all 18 scenes were used to train this checkpoint",
        "simulation_scenes": simulation["scenes"],
        "real_results": [{
            "hemisphere": result["side"], "subjects": result["subject_count"],
            "roi_names": result["roi_names"], "threshold": result["threshold"], **result["counts"],
        } for result in real_results],
        "overlap_definition": "sum(min(p_slot, q_slot)) for normalized mean slot distributions",
        "fixed_candidate_control": "Raw branch matching true relation: 00, direction-specific 10/01, or 11; no predicted-probability weighting.",
        "coordinates": coordinate_status,
    })
    print(f"Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
