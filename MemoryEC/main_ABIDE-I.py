"""Pretrain MemoryEC on simulations and classify ABIDE-I subjects with SVM."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MemoryEC import main_MTLnet as simulation_transfer
from MemoryEC.model.memory_ec import MemoryEC
from MemoryEC.train import resolve_device
from MemoryEC.utils import configure_determinism, save_json, set_seed
from MemoryEC.utils.classification import (
    DEFAULT_CLASSIFIER_CONFIG,
    evaluate_grouped_svm,
    print_fold_summary,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "dataset" / "ABIDE-I"
ROI_DIR = DATA_DIR / "cpac" / "filt_noglobal"
PHENOTYPE_PATH = DATA_DIR / "Phenotypic_Processing.csv"
OUTPUT_DIR = PROJECT_ROOT / "MemoryEC" / "outputs" / "classification"
ROI_COUNT = 90
INFERENCE_BATCH_SIZE = 16


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])

    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--memory-slots", type=int, default=128)
    parser.add_argument("--attention-heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--checkpoint-selection", choices=("final", "best"), default="best")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--lambda-memory", type=float, default=0.3)

    parser.add_argument("--max-lag", type=int, default=5) # 5
    parser.add_argument("--interaction-dim", type=int, default=16)
    parser.add_argument("--interaction-lags", type=int, nargs="+", default=[1, 2, 3])

    parser.add_argument("--use-temporal-smoothing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoothing-prob", type=float, default=0.4)
    parser.add_argument("--smoothing-min", type=float, default=0.15)
    parser.add_argument("--smoothing-max", type=float, default=0.35)

    return parser.parse_args(argv)


def read_phenotypes(path: Path) -> dict[int, dict[str, str]]:
    phenotypes = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            subject_id = int(float(row["SUB_ID"]))
            phenotypes[subject_id] = row
    return phenotypes


def collect_subjects(roi_dir: Path, phenotype_path: Path) -> list[dict]:
    phenotypes = read_phenotypes(phenotype_path)
    subjects = []
    for path in sorted(roi_dir.glob("*_rois_aal.1D")):
        match = re.search(r"(\d+)_rois_aal$", path.stem)
        if match is None:
            continue
        subject_id = int(match.group(1))
        phenotype = phenotypes.get(subject_id)
        if phenotype is None or phenotype.get("DX_GROUP") not in {"1", "2"}:
            continue
        subjects.append(
            {
                "subject_id": subject_id,
                "path": path,
                "site": phenotype["SITE_ID"],
                "label": int(phenotype["DX_GROUP"] == "1"),
                "diagnosis": "ASD" if phenotype["DX_GROUP"] == "1" else "Control",
            }
        )
    return subjects


def load_bold(path: Path) -> np.ndarray:
    bold = np.loadtxt(path, skiprows=1, dtype=np.float32)
    return bold[None, :] if bold.ndim == 1 else bold


def extract_ec_features(
    model: MemoryEC,
    subjects: list[dict],
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, dict]:
    by_length: dict[int, list[int]] = defaultdict(list)
    bold_data = []
    roi_labels = None
    source_roi_counts = set()
    for index, subject in enumerate(subjects):
        with subject["path"].open(encoding="utf-8") as handle:
            source_roi_labels = handle.readline().strip().split()
        if len(source_roi_labels) < ROI_COUNT:
            raise ValueError(f"Expected at least {ROI_COUNT} ROI columns in {subject['path']}")
        current_roi_labels = source_roi_labels[:ROI_COUNT]
        if roi_labels is None:
            roi_labels = current_roi_labels
        elif current_roi_labels != roi_labels:
            raise ValueError(f"First {ROI_COUNT} ROI columns differ in {subject['path']}")
        full_bold = load_bold(subject["path"])
        source_roi_counts.add(full_bold.shape[1])
        if full_bold.shape[1] < ROI_COUNT:
            raise ValueError(f"Expected at least {ROI_COUNT} ROI columns in {subject['path']}")
        bold = full_bold[:, :ROI_COUNT]
        bold_data.append(bold)
        by_length[bold.shape[0]].append(index)

    if len(source_roi_counts) != 1:
        raise ValueError(f"Expected a consistent source ROI count, found {sorted(source_roi_counts)}")
    source_roi_count = source_roi_counts.pop()
    roi_count = ROI_COUNT
    upper_source, upper_target = np.triu_indices(roi_count, k=1)
    feature_count = roi_count * (roi_count - 1)
    features = np.empty((len(subjects), feature_count), dtype=np.float32)
    batches = sum(math.ceil(len(indices) / batch_size) for indices in by_length.values())
    completed_batches = 0
    completed_subjects = 0
    model.eval()
    model.requires_grad_(False)

    with torch.inference_mode():
        for length, indices in sorted(by_length.items()):
            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                batch = torch.from_numpy(np.stack([bold_data[i] for i in batch_indices])).to(device)
                _, aux = model(batch, return_aux=True)
                relation_probs = aux["relation_probs"]
                forward = relation_probs[:, upper_source, upper_target, 1] + relation_probs[
                    :, upper_source, upper_target, 3
                ]
                reverse = relation_probs[:, upper_source, upper_target, 2] + relation_probs[
                    :, upper_source, upper_target, 3
                ]
                directed = torch.zeros(
                    (len(batch_indices), roi_count, roi_count),
                    dtype=forward.dtype,
                    device=device,
                )
                directed[:, upper_source, upper_target] = forward
                directed[:, upper_target, upper_source] = reverse
                off_diagonal = ~torch.eye(roi_count, dtype=torch.bool, device=device)
                features[np.asarray(batch_indices)] = directed[:, off_diagonal].cpu().numpy()
                completed_batches += 1
                completed_subjects += len(batch_indices)
                if completed_batches == 1 or completed_batches % 50 == 0 or completed_batches == batches:
                    print(
                        f"EC extraction: batch={completed_batches}/{batches} "
                        f"subjects={completed_subjects}/{len(subjects)} "
                        f"timepoints={length}",
                        flush=True,
                    )

    metadata = {
        "subject_count": len(subjects),
        "roi_count": roi_count,
        "source_roi_count": source_roi_count,
        "excluded_trailing_roi_count": source_roi_count - roi_count,
        "feature_type": "continuous directed EC marginal probabilities",
        "feature_count": feature_count,
        "diagonal_excluded": True,
        "binarization": False,
        "roi_labels": roi_labels,
        "time_lengths": {str(length): len(indices) for length, indices in sorted(by_length.items())},
    }
    return features, metadata


def evaluate_svm(
    features: np.ndarray,
    subjects: list[dict],
    seed: int,
    args: argparse.Namespace,
) -> tuple[list[dict], list[dict]]:
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    groups = np.asarray([subject["site"] for subject in subjects])
    fold_rows, generic_predictions = evaluate_grouped_svm(
        features,
        labels,
        groups,
        seed,
        config=DEFAULT_CLASSIFIER_CONFIG,
        positive_label=1,
        sample_ids=[subject["subject_id"] for subject in subjects],
        class_names={0: "Control", 1: "ASD"},
    )
    prediction_rows = [
        {
            "seed": row["seed"],
            "fold": row["fold"],
            "subject_id": row["sample_id"],
            "site": row["group"],
            "diagnosis": row["true_class"],
            "label_asd": row["true_label"],
            "asd_probability": row["positive_probability"],
            "prediction": row["predicted_class"],
        }
        for row in generic_predictions
    ]
    for row in fold_rows:
        row["train_subjects"] = row.pop("train_samples")
        row["test_subjects"] = row.pop("test_samples")
        row["train_sites"] = row.pop("train_groups")
        row["test_sites"] = row.pop("test_groups")
    return fold_rows, prediction_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def next_run_directory(output_dir: Path, run_name: str) -> Path:
    base = output_dir / run_name
    if not base.exists():
        return base
    run_index = 2
    while True:
        candidate = output_dir / f"{run_name}_run{run_index:02d}"
        if not candidate.exists():
            return candidate
        run_index += 1


def run_seed(
    args: argparse.Namespace,
    seed_index: int,
    seed: int,
    subjects: list[dict],
    scenes: list[str],
    run_dir: Path,
) -> tuple[list[dict], list[dict]]:
    set_seed(seed)
    repeat_dir = run_dir / f"seed_{seed}" / "simulation_pretrain"
    repeat_dir.mkdir(parents=True)
    print(
        f"Simulation pretraining: seed={seed}; scenes={len(scenes)}; "
        f"checkpoint={args.checkpoint_selection}",
        flush=True,
    )
    simulation_transfer.train_full_simulation(args, seed_index, seed, repeat_dir, scenes)
    checkpoint_path = simulation_transfer.checkpoint_path(repeat_dir, args.checkpoint_selection)
    print(f"Frozen checkpoint: {checkpoint_path}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    model = MemoryEC.from_config(checkpoint["model_config"]).to(args.device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    model.requires_grad_(False)

    features, feature_metadata = extract_ec_features(
        model,
        subjects,
        args.device,
        INFERENCE_BATCH_SIZE,
    )
    print(
        f"EC features ready: shape={features.shape}; ROI=AAL{feature_metadata['roi_count']}; ",
        flush=True,
    )
    del model

    seed_dir = run_dir / f"seed_{seed}"
    fold_rows, prediction_rows = evaluate_svm(features, subjects, seed, args)
    write_csv(seed_dir / "subject_predictions.csv", prediction_rows)
    return fold_rows, prediction_rows


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    configure_determinism()
    args.device = str(resolve_device(args.device))
    output_dir = OUTPUT_DIR.resolve()
    c_label = "-".join(f"{value:g}" for value in DEFAULT_CLASSIFIER_CONFIG.c_values)
    run_name = (
        f"MemoryEC_ABIDE-I_C-PAC_{args.checkpoint_selection}_"
        f"seeds{'-'.join(map(str, args.seeds))}_"
        f"lag{args.max_lag}_i{args.interaction_dim}_"
        f"svm-rbf-scale_c{c_label}"
    )
    run_dir = next_run_directory(output_dir, run_name)
    if run_dir.name != run_name:
        print(f"Output already exists; saving this repeat to: {run_dir}", flush=True)

    subjects = collect_subjects(ROI_DIR, PHENOTYPE_PATH)
    scenes = simulation_transfer.all_simulation_scenes()
    if len(subjects) < DEFAULT_CLASSIFIER_CONFIG.outer_folds:
        raise ValueError(
            f"Only {len(subjects)} labeled subjects for "
            f"{DEFAULT_CLASSIFIER_CONFIG.outer_folds} folds"
        )
    run_dir.mkdir(parents=True)
    save_json(
        {
            "seeds": args.seeds,
            "simulation_scenes": scenes,
            "subject_count": len(subjects),
            "class_counts": {
                "ASD": sum(subject["label"] == 1 for subject in subjects),
                "Control": sum(subject["label"] == 0 for subject in subjects),
            },
            "site_count": len({subject["site"] for subject in subjects}),
            "training_parameters": {
                key: getattr(args, key)
                for key in (
                    "hidden_dim", "memory_slots", "attention_heads", "dropout",
                    "learning_rate", "batch_size", "epochs", "checkpoint_selection",
                    "patience", "min_delta", "lambda_memory", "max_lag",
                    "interaction_dim", "interaction_lags", "use_temporal_smoothing",
                    "smoothing_prob", "smoothing_min", "smoothing_max",
                )
            },
            "classification_parameters": {
                "roi_count": ROI_COUNT,
                "feature_count": ROI_COUNT * (ROI_COUNT - 1),
                "feature_type": "continuous directed EC probabilities",
                "outer_folds": DEFAULT_CLASSIFIER_CONFIG.outer_folds,
                "inner_folds": DEFAULT_CLASSIFIER_CONFIG.inner_folds,
                "svm_kernel": "rbf",
                "svm_gamma": "scale",
                "svm_c": list(DEFAULT_CLASSIFIER_CONFIG.c_values),
                "probability_threshold": DEFAULT_CLASSIFIER_CONFIG.probability_threshold,
                "site_grouped_cv": True,
                "thresholding_memoryec_output": False,
            },
        },
        run_dir / "config.json",
    )
    print(
        "Parameters: "
        + json.dumps(
            {
                "seeds": args.seeds,
                "memory_slots": args.memory_slots,
                "hidden_dim": args.hidden_dim,
                "checkpoint_selection": args.checkpoint_selection,
                "smoothing": args.use_temporal_smoothing,
                "outer_folds": DEFAULT_CLASSIFIER_CONFIG.outer_folds,
                "inner_folds": DEFAULT_CLASSIFIER_CONFIG.inner_folds,
                "svm_kernel": "rbf",
                "svm_gamma": "scale",
                "svm_c": list(DEFAULT_CLASSIFIER_CONFIG.c_values),
                "subjects": len(subjects),
                "sites": len({subject['site'] for subject in subjects}),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    all_fold_rows = []
    for seed_index, seed in enumerate(args.seeds, start=1):
        print(
            f"\nSeed {seed_index}/{len(args.seeds)} (seed={seed})",
            flush=True,
        )
        fold_rows, _ = run_seed(args, seed_index, seed, subjects, scenes, run_dir)
        print_fold_summary(seed, fold_rows)
        all_fold_rows.extend(fold_rows)

    write_csv(run_dir / "all_seeds_classification_metrics.csv", all_fold_rows)


if __name__ == "__main__":
    main()
