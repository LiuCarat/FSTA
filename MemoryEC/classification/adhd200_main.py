"""Pretrain MemoryEC on simulations and classify ADHD200 subjects with SVM."""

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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MemoryEC import real_main as simulation_transfer
from MemoryEC.model.memory_ec import MemoryEC
from MemoryEC.train import resolve_device
from MemoryEC.utils import configure_determinism, save_json, set_seed


DATA_DIR = PROJECT_ROOT / "dataset" / "ADHD200"
ROI_DIR = DATA_DIR / "cpac" / "filt_noglobal"
PHENOTYPE_PATH = DATA_DIR / "Phenotypic_Processing.csv"
OUTPUT_DIR = PROJECT_ROOT / "MemoryEC" / "outputs" / "classification"
ROI_COUNT = 90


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

    parser.add_argument("--inference-batch-size", type=int, default=16)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--roi-dir", type=Path, default=ROI_DIR)
    parser.add_argument("--phenotype", type=Path, default=PHENOTYPE_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args(argv)


def read_phenotypes(path: Path) -> dict[int, dict[str, str]]:
    phenotypes = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            subject_id = int(float(row["ScanDir ID"]))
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
        if phenotype is None or phenotype.get("DX") not in {"0", "1", "2", "3"}:
            continue
        subjects.append(
            {
                "subject_id": subject_id,
                "path": path,
                "site": phenotype["Site"],
                "label": int(phenotype["DX"] != "0"),
                "diagnosis": "ADHD" if phenotype["DX"] != "0" else "Control",
            }
        )
    return subjects


def load_bold(path: Path) -> np.ndarray:
    bold = np.loadtxt(path, skiprows=1, dtype=np.float32)
    bold = bold[None, :] if bold.ndim == 1 else bold
    return bold[:, 2:]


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
            source_roi_labels = handle.readline().strip().split()[4:]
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


def make_cv(seed: int, folds: int) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)


def classification_metrics(y_true: np.ndarray, score: np.ndarray, prediction: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
    }


def evaluate_svm(
    features: np.ndarray,
    subjects: list[dict],
    seed: int,
    args: argparse.Namespace,
) -> tuple[list[dict], list[dict]]:
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    sites = np.asarray([subject["site"] for subject in subjects])
    predictions = np.full(len(subjects), -1, dtype=np.int8)
    scores = np.full(len(subjects), np.nan, dtype=np.float64)
    folds = np.full(len(subjects), -1, dtype=np.int16)
    fold_rows = []

    outer_cv = make_cv(seed, args.outer_folds)
    c_values = [0.1, 1, 5, 10]
    parameter_grid = {"svc__C": c_values}
    for fold, (train_index, test_index) in enumerate(
        outer_cv.split(features, labels, sites), start=1
    ):
        print(
            f"SVM seed={seed}: outer fold {fold}/{args.outer_folds} "
            f"train={len(train_index)} test={len(test_index)}; ",
            flush=True,
        )
        inner_cv = make_cv(seed + fold, args.inner_folds)
        pipeline = make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=seed,
            ),
        )
        search = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(features[train_index], labels[train_index], groups=sites[train_index])
        fold_score = search.predict_proba(features[test_index])[:, 1]
        fold_prediction = (fold_score >= 0.5).astype(np.int8)
        predictions[test_index] = fold_prediction
        scores[test_index] = fold_score
        folds[test_index] = fold
        metric_row = classification_metrics(labels[test_index], fold_score, fold_prediction)
        best_params = search.best_params_
        best_kernel = "rbf"
        best_gamma = "scale"
        fold_rows.append(
            {
                "seed": seed,
                "fold": fold,
                "train_subjects": len(train_index),
                "test_subjects": len(test_index),
                "train_sites": len(set(sites[train_index])),
                "test_sites": len(set(sites[test_index])),
                "best_kernel": best_kernel,
                "best_c": float(best_params["svc__C"]),
                "best_gamma": best_gamma,
                **metric_row,
            }
        )
        print(
            f"Fold {fold:02d} best model: C={best_params['svc__C']:g} |"
            + " | ".join(f"{METRIC_LABELS[key]} {format_metric(metric_row[key])}" for key in METRIC_ORDER),
            flush=True,
        )

    prediction_rows = [
        {
            "seed": seed,
            "fold": int(folds[index]),
            "subject_id": subject["subject_id"],
            "site": subject["site"],
            "diagnosis": subject["diagnosis"],
            "label_adhd": int(labels[index]),
            "adhd_probability": float(scores[index]),
            "prediction": "ADHD" if predictions[index] else "Control",
        }
        for index, subject in enumerate(subjects)
    ]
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


METRIC_ORDER = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "auroc",
    "auprc",
)
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 score",
    "auroc": "AUROC",
    "auprc": "AUPRC",
}


def format_metric(value: float) -> str:
    return f"{100 * value:.2f}"


def print_fold_summary(seed: int, fold_rows: list[dict]) -> None:
    folds = fold_rows
    print(f"\n{len(folds)}-fold classification summary — seed {seed}", flush=True)
    print("Metric       | " + " | ".join(f"{METRIC_LABELS[key]:>9}" for key in METRIC_ORDER), flush=True)
    means = [np.mean([row[metric] for row in folds]) * 100 for metric in METRIC_ORDER]
    standard_deviations = [np.std([row[metric] for row in folds], ddof=1) * 100 for metric in METRIC_ORDER]
    print("Mean ± SD    | " + " | ".join(f"{mean:.2f} ± {sd:.2f}" for mean, sd in zip(means, standard_deviations)), flush=True)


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
        args.inference_batch_size,
    )
    print(
        f"EC features ready: shape={features.shape}; ROI=AAL{feature_metadata['roi_count']}; ",
        flush=True,
    )
    model_config = model.config()
    del model

    seed_dir = run_dir / f"seed_{seed}"
    fold_rows, prediction_rows = evaluate_svm(features, subjects, seed, args)
    for row in fold_rows:
        row["checkpoint"] = str(checkpoint_path.relative_to(run_dir))
        row["feature_count"] = features.shape[1]
    for row in prediction_rows:
        row["checkpoint"] = str(checkpoint_path.relative_to(run_dir))
    write_csv(seed_dir / "classification_metrics.csv", fold_rows)
    write_csv(seed_dir / "subject_predictions.csv", prediction_rows)
    save_json(
        {
            "seed": seed,
            "checkpoint": str(checkpoint_path),
            "model_config": model_config,
            "feature_extraction": feature_metadata,
            "svm": {
                "kernel": "rbf",
                "gamma": "scale",
                "candidate_c_values": [0.1, 1, 5, 10],
                "outer_cv": "StratifiedGroupKFold grouped by acquisition site",
                "inner_cv": "StratifiedGroupKFold grouped by acquisition site",
                "probability_threshold": 0.5,
            },
        },
        seed_dir / "run_metadata.json",
    )
    return fold_rows, prediction_rows


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    configure_determinism()
    args.device = str(resolve_device(args.device))
    args.output_dir = args.output_dir.resolve()
    run_name = (
        f"MemoryEC_ADHD200_C-PAC_{args.checkpoint_selection}_"
        f"seeds{'-'.join(map(str, args.seeds))}_"
        f"lag{args.max_lag}_i{args.interaction_dim}_"
        "svm-rbf-scale_c0.1-1-5-10"
    )
    run_dir = next_run_directory(args.output_dir, run_name)
    if run_dir.name != run_name:
        print(f"Output already exists; saving this repeat to: {run_dir}", flush=True)

    subjects = collect_subjects(args.roi_dir, args.phenotype)
    scenes = simulation_transfer.all_simulation_scenes()
    if len(subjects) < args.outer_folds:
        raise ValueError(f"Only {len(subjects)} labeled subjects for {args.outer_folds} folds")
    run_dir.mkdir(parents=True)
    save_json(
        {
            "seeds": args.seeds,
            "simulation_scenes": scenes,
            "subject_count": len(subjects),
            "class_counts": {
                "ADHD": sum(subject["label"] == 1 for subject in subjects),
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
                "outer_folds": args.outer_folds,
                "inner_folds": args.inner_folds,
                "svm_kernel": "rbf",
                "svm_gamma": "scale",
                "svm_c": [0.1, 1, 5, 10],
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
                "outer_folds": args.outer_folds,
                "inner_folds": args.inner_folds,
                "svm_kernel": "rbf",
                "svm_gamma": "scale",
                "svm_c": [0.1, 1, 5, 10],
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
