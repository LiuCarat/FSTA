"""Run subject-specific F-SRNGC connectivity classification on ABIDE-I."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
for path in (HERE, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from MemoryEC.utils import configure_determinism, save_json
from MemoryEC.utils.classification import (
    DEFAULT_CLASSIFIER_CONFIG,
    METRIC_ORDER,
    evaluate_grouped_svm,
    grouped_stratified_cv,
    print_fold_summary,
)
from run_memoryec_simulation import (
    build_model,
    fit_candidate,
    full_data_info_shap,
    lagged_samples,
)


MODEL_NAME = "F-SRNGC"
ROI_COUNT = 90
DEFAULT_OUTPUT_DIR = HERE / "outputs" / "abide_i_within_network"


def load_memoryec_abide_module():
    path = PROJECT_ROOT / "MemoryEC" / "main_ABIDE-I.py"
    spec = importlib.util.spec_from_file_location("memoryec_abide_reference", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load MemoryEC ABIDE-I reference from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ABIDE_REFERENCE = load_memoryec_abide_module()


def set_all_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str, gpu_id: int) -> torch.device:
    if device_name == "auto":
        device_name = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    elif device_name == "cuda":
        device_name = f"cuda:{gpu_id}"
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if device.index is not None and not 0 <= device.index < torch.cuda.device_count():
            raise ValueError(
                f"Invalid CUDA device {device.index}; available={torch.cuda.device_count()}"
            )
        torch.cuda.set_device(device)
    return device


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def atomic_save_array(array: np.ndarray, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    temporary.replace(path)


def load_abide_data(
    subjects: list[dict],
) -> tuple[list[np.ndarray], list[str], np.ndarray]:
    series: list[np.ndarray] = []
    roi_labels: list[str] | None = None
    original_lengths = np.zeros(len(subjects), dtype=np.int16)
    source_roi_counts = set()
    for index, subject in enumerate(subjects):
        with subject["path"].open(encoding="utf-8") as handle:
            labels = handle.readline().strip().split()
        if len(labels) < ROI_COUNT:
            raise ValueError(f"Expected at least {ROI_COUNT} ROI labels in {subject['path']}")
        labels = labels[:ROI_COUNT]
        if roi_labels is None:
            roi_labels = labels
        elif labels != roi_labels:
            raise ValueError(f"First {ROI_COUNT} ROI labels differ in {subject['path']}")
        full_bold = ABIDE_REFERENCE.load_bold(subject["path"])
        source_roi_counts.add(full_bold.shape[1])
        original_lengths[index] = full_bold.shape[0]
        values = np.asarray(full_bold[:, :ROI_COUNT], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite BOLD values in {subject['path']}")
        series.append(values)
    if source_roi_counts != {116}:
        raise ValueError(f"Expected 116 source ROIs, found {sorted(source_roi_counts)}")
    return series, roi_labels or [], original_lengths


def chronological_split_and_normalize(
    bold: np.ndarray,
    lag: int,
) -> tuple[TensorDataset, TensorDataset, torch.Tensor, dict]:
    timepoints = len(bold)
    split_index = int(0.7 * timepoints)
    if split_index <= lag or timepoints - split_index <= lag:
        raise ValueError(
            f"Time length {timepoints} cannot support chronological 70/30 split with lag={lag}"
        )
    train_raw = bold[:split_index]
    train_mean = train_raw.mean(axis=0, keepdims=True)
    train_std = train_raw.std(axis=0, keepdims=True).clip(min=1e-6)
    normalized = ((bold - train_mean) / train_std).astype(np.float32, copy=False)
    normalized_tensor = torch.from_numpy(normalized)
    train_segment = normalized_tensor[:split_index].unsqueeze(0)
    validation_segment = normalized_tensor[split_index:].unsqueeze(0)
    train_x, train_y = lagged_samples(train_segment, lag)
    validation_x, validation_y = lagged_samples(validation_segment, lag)
    details = {
        "timepoints": timepoints,
        "train_end_exclusive": split_index,
        "train_timepoints": split_index,
        "validation_start_inclusive": split_index,
        "validation_timepoints": timepoints - split_index,
        "train_lagged_samples": len(train_x),
        "validation_lagged_samples": len(validation_x),
        "full_info_shap_samples": timepoints - lag,
        "cross_boundary_lagged_samples": 0,
    }
    return (
        TensorDataset(train_x, train_y),
        TensorDataset(validation_x, validation_y),
        normalized_tensor.unsqueeze(0),
        details,
    )


def parameter_config(args: argparse.Namespace) -> dict:
    return {
        "lr": args.learning_rate,
        "hidden_dim": args.hidden_dim,
        "layers": args.layers,
        "dropout": args.dropout,
        "ind_lambda": args.ind_lambda,
        "int_lambda": args.int_lambda,
        "weight_decay": args.weight_decay,
    }


def subject_seed(seed: int, subject_id: int) -> int:
    return int((seed * 1_000_003 + subject_id * 97) % (2**31 - 1))


def fit_and_score_subject(
    bold: np.ndarray,
    subject_id: int,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
    subject_cache_dir: Path,
) -> tuple[np.ndarray, dict]:
    train_dataset, val_dataset, normalized_full, split_details = (
        chronological_split_and_normalize(bold, args.lag)
    )
    params = parameter_config(args)
    fit_seed = subject_seed(seed, subject_id)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, fit_details = fit_candidate(
        train_dataset,
        val_dataset,
        ROI_COUNT,
        args.lag,
        params,
        args,
        fit_seed,
        device,
        f"ABIDE subject={subject_id} seed={seed}",
    )
    checkpoint_path = subject_cache_dir / "best_model.pt"
    atomic_torch_save(
        {
            "model_state": model.state_dict(),
            "nodes": ROI_COUNT,
            "lag": args.lag,
            "parameters": params,
            "fit_seed": fit_seed,
            "best_epoch": fit_details["best_epoch"],
            "best_val_prediction_mse": fit_details["best_val_prediction_mse"],
        },
        checkpoint_path,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(ROI_COUNT, args.lag, params, device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    model.requires_grad_(False)
    scoring_started = time.time()
    score = full_data_info_shap(
        model,
        normalized_full,
        args.lag,
        args.importance_batch_size,
        device,
    ).astype(np.float32, copy=False)
    scoring_seconds = time.time() - scoring_started
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    if score.shape != (ROI_COUNT, ROI_COUNT):
        raise ValueError(f"Unexpected Info-Shap matrix for subject {subject_id}: {score.shape}")
    if not np.isfinite(score).all() or not np.all(np.diag(score) == 0):
        raise ValueError(f"Invalid continuous Info-Shap matrix for subject {subject_id}")
    details = {
        "seed": seed,
        "subject_id": subject_id,
        "fit_seed": fit_seed,
        **split_details,
        "best_epoch": int(fit_details["best_epoch"]),
        "best_validation_prediction_mse": float(
            fit_details["best_val_prediction_mse"]
        ),
        "epochs_run": int(fit_details["epochs_run"]),
        "training_seconds": float(fit_details["training_seconds"]),
        "info_shap_seconds": scoring_seconds,
        "peak_cuda_memory_bytes": peak_memory,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "parameters": params,
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return score, details


def flatten_off_diagonal(matrices: np.ndarray) -> np.ndarray:
    return matrices[:, ~np.eye(matrices.shape[-1], dtype=bool)]


def format_fold_rows(rows: list[dict]) -> list[dict]:
    formatted = []
    for source in rows:
        row = dict(source)
        row["train_subjects"] = row.pop("train_samples")
        row["test_subjects"] = row.pop("test_samples")
        row["train_sites"] = row.pop("train_groups")
        row["test_sites"] = row.pop("test_groups")
        row["feature_count"] = ROI_COUNT * (ROI_COUNT - 1)
        formatted.append(row)
    return formatted


def format_predictions(rows: list[dict]) -> list[dict]:
    return [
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
        for row in rows
    ]


def training_signature(args: argparse.Namespace) -> dict:
    return {
        "model": "official ResidualMLP",
        "penalty": "F-SRNGC Fast-Shap, one Rademacher random projection",
        "optimizer": "Adam",
        "lag": args.lag,
        "learning_rate": args.learning_rate,
        "hidden_dim": args.hidden_dim,
        "layers": args.layers,
        "dropout": args.dropout,
        "ind_lambda": args.ind_lambda,
        "int_lambda": args.int_lambda,
        "weight_decay": args.weight_decay,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "importance_batch_size": args.importance_batch_size,
        "selection_metric": "validation one-step prediction MSE only",
        "subject_protocol": "one independently initialized model and optimizer per subject",
        "time_split": "chronological 70% train / 30% validation",
        "cross_boundary_lagged_samples": False,
        "normalization": "per-ROI mean/std fitted on training time segment only",
        "info_shap_data": "full subject sequence after validation-only checkpoint selection",
        "lag_aggregation": "native SRNGC max over lag; no second aggregation",
        "diagnosis_labels_used": False,
    }


def experiment_name(args: argparse.Namespace) -> str:
    seeds = "-".join(map(str, args.seeds))
    return f"F-SRNGC_ABIDE-I_lag{args.lag}_epochs{args.max_epochs}_seeds{seeds}"


def extract_seed_matrices(
    subjects: list[dict],
    series: list[np.ndarray],
    seed: int,
    args: argparse.Namespace,
    seed_dir: Path,
    device: torch.device,
) -> tuple[np.ndarray, list[dict]]:
    final_path = seed_dir / "ec_continuous.npz"
    if args.resume and final_path.is_file():
        with np.load(final_path, allow_pickle=False) as archive:
            expected_ids = np.asarray(
                [subject["subject_id"] for subject in subjects], dtype=np.int64
            )
            if not np.array_equal(archive["subject_ids"], expected_ids):
                raise ValueError(f"Saved subject order differs for seed={seed}")
            records = json.loads(archive["subject_training_json"].item())
            return archive["ec"].astype(np.float32), records

    cache_root = seed_dir / ".subject_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    matrices = np.empty((len(subjects), ROI_COUNT, ROI_COUNT), dtype=np.float32)
    records: list[dict] = []
    for index, (subject, bold) in enumerate(zip(subjects, series)):
        subject_id = int(subject["subject_id"])
        subject_cache_dir = cache_root / f"{index:04d}_{subject_id}"
        subject_cache_dir.mkdir(parents=True, exist_ok=True)
        matrix_path = subject_cache_dir / "ec_continuous.npy"
        metadata_path = subject_cache_dir / "run.json"
        if args.resume and matrix_path.is_file() and metadata_path.is_file():
            matrix = np.load(matrix_path, allow_pickle=False).astype(np.float32)
            details = json.loads(metadata_path.read_text(encoding="utf-8"))
            status = "cached"
        else:
            matrix, details = fit_and_score_subject(
                bold,
                subject_id,
                seed,
                args,
                device,
                subject_cache_dir,
            )
            details.update({
                "site": str(subject["site"]),
                "diagnosis_label_used_for_training_or_selection": False,
            })
            atomic_save_array(matrix, matrix_path)
            save_json(details, metadata_path)
            status = "trained"
        if matrix.shape != (ROI_COUNT, ROI_COUNT):
            raise ValueError(f"Invalid cached matrix for subject {subject_id}: {matrix.shape}")
        matrices[index] = matrix
        records.append(details)
        completed = index + 1
        if completed == 1 or completed % args.subject_log_every == 0 or completed == len(subjects):
            print(
                f"seed={seed} subject={subject_id} progress={completed}/{len(subjects)} "
                f"status={status} best_epoch={details['best_epoch']} "
                f"val_mse={details['best_validation_prediction_mse']:.7g} "
                f"train_s={details['training_seconds']:.1f} "
                f"peak_cuda_gib={details['peak_cuda_memory_bytes'] / 2**30:.3f}",
                flush=True,
            )
    return matrices, records


def completed_seed_outputs(seed_dir: Path) -> bool:
    required = (
        "run.json",
        "ec_continuous.npz",
        "classification_metrics.csv",
        "subject_predictions.csv",
    )
    return all((seed_dir / name).is_file() for name in required)


def run_seed(
    subjects: list[dict],
    series: list[np.ndarray],
    roi_labels: list[str],
    original_lengths: np.ndarray,
    seed: int,
    args: argparse.Namespace,
    run_dir: Path,
    device: torch.device,
) -> list[dict]:
    seed_dir = run_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and completed_seed_outputs(seed_dir):
        with (seed_dir / "classification_metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        numeric = {
            "seed", "fold", "train_subjects", "test_subjects", "train_sites",
            "test_sites", "best_c", "accuracy", "precision", "recall", "f1",
            "auroc", "auprc", "feature_count",
        }
        converted = [
            {key: float(value) if key in numeric else value for key, value in row.items()}
            for row in rows
        ]
        print(f"seed={seed} already complete; skipping subject fits", flush=True)
        print_fold_summary(seed, converted)
        return converted

    matrices, subject_records = extract_seed_matrices(
        subjects, series, seed, args, seed_dir, device
    )
    subject_ids = np.asarray([subject["subject_id"] for subject in subjects], dtype=np.int64)
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    sites = np.asarray([subject["site"] for subject in subjects], dtype=str)
    final_path = seed_dir / "ec_continuous.npz"
    if not final_path.is_file():
        np.savez_compressed(
            final_path,
            ec=matrices,
            subject_ids=subject_ids,
            labels=labels,
            sites=sites,
            roi_labels=np.asarray(roi_labels, dtype=str),
            original_lengths=original_lengths,
            train_end_indices=np.asarray(
                [record["train_end_exclusive"] for record in subject_records],
                dtype=np.int16,
            ),
            subject_training_json=np.asarray(json.dumps(subject_records)),
        )

    features = flatten_off_diagonal(matrices)
    if features.shape != (len(subjects), ROI_COUNT * (ROI_COUNT - 1)):
        raise AssertionError(f"Unexpected F-SRNGC feature shape: {features.shape}")
    fold_rows, prediction_rows = evaluate_grouped_svm(
        features,
        labels,
        sites,
        seed,
        config=DEFAULT_CLASSIFIER_CONFIG,
        positive_label=1,
        sample_ids=subject_ids.tolist(),
        class_names={0: "Control", 1: "ASD"},
    )
    fold_rows = format_fold_rows(fold_rows)
    prediction_rows = format_predictions(prediction_rows)
    write_csv(fold_rows, seed_dir / "classification_metrics.csv")
    write_csv(prediction_rows, seed_dir / "subject_predictions.csv")
    save_json(
        {
            "model": MODEL_NAME,
            "seed": seed,
            "protocol": "subject-specific Within-network F-SRNGC followed by nested site-grouped SVM",
            "subject_count": len(subjects),
            "direction": "official graph[target,source] transposed to EC[source,target]",
            "continuous_ec": True,
            "thresholding": False,
            "feature_count": int(features.shape[1]),
            "training": training_signature(args),
            "subject_training": subject_records,
            "classification": {
                "outer_folds": DEFAULT_CLASSIFIER_CONFIG.outer_folds,
                "inner_folds": DEFAULT_CLASSIFIER_CONFIG.inner_folds,
                "groups": "SITE_ID",
                "candidate_c": list(DEFAULT_CLASSIFIER_CONFIG.c_values),
                "probability_threshold": DEFAULT_CLASSIFIER_CONFIG.probability_threshold,
            },
        },
        seed_dir / "run.json",
    )
    print_fold_summary(seed, fold_rows)
    cache_root = seed_dir / ".subject_cache"
    if cache_root.is_dir():
        shutil.rmtree(cache_root)
    return fold_rows


def validate_grouped_splits(subjects: list[dict], seed: int) -> dict:
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    sites = np.asarray([subject["site"] for subject in subjects])
    dummy = np.zeros((len(subjects), 1), dtype=np.float32)
    coverage = np.zeros(len(subjects), dtype=np.int8)
    rows = []
    for fold, (train_index, test_index) in enumerate(
        grouped_stratified_cv(seed, DEFAULT_CLASSIFIER_CONFIG.outer_folds).split(
            dummy, labels, sites
        ),
        start=1,
    ):
        overlap = set(sites[train_index]) & set(sites[test_index])
        if overlap:
            raise AssertionError(f"Site leakage in fold {fold}: {sorted(overlap)}")
        coverage[test_index] += 1
        rows.append({
            "fold": fold,
            "train_subjects": len(train_index),
            "test_subjects": len(test_index),
            "train_sites": len(set(sites[train_index])),
            "test_sites": len(set(sites[test_index])),
        })
    if not np.all(coverage == 1):
        raise AssertionError("Each subject must appear in exactly one outer test fold")
    return {"folds": rows, "coverage_exactly_once": True, "site_disjoint": True}


def smoke_test(args: argparse.Namespace, device: torch.device) -> None:
    subjects = ABIDE_REFERENCE.collect_subjects(
        ABIDE_REFERENCE.ROI_DIR, ABIDE_REFERENCE.PHENOTYPE_PATH
    )
    if len(subjects) != 871:
        raise AssertionError(f"Expected 871 subjects, found {len(subjects)}")
    series, roi_labels, lengths = load_abide_data(subjects)
    shortest_index = int(np.argmin(lengths))
    longest_index = int(np.argmax(lengths))
    for index in (shortest_index, longest_index):
        _, _, normalized, split = chronological_split_and_normalize(
            series[index], args.lag
        )
        train_end = split["train_end_exclusive"]
        train_mean = normalized[0, :train_end].mean(dim=0)
        if float(train_mean.abs().max()) > 1e-4:
            raise AssertionError("Training-segment normalization mean is not approximately zero")
        if split["train_lagged_samples"] != split["train_timepoints"] - args.lag:
            raise AssertionError("Training lag samples cross a split boundary")
        if split["validation_lagged_samples"] != split["validation_timepoints"] - args.lag:
            raise AssertionError("Validation lag samples cross a split boundary")

    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.max_epochs = min(args.max_epochs, 2)
    smoke_args.patience = 1
    smoke_args.log_every = 1
    subject = subjects[shortest_index]
    temporary = Path("/tmp") / f"srngc_abide_smoke_{os.getpid()}"
    temporary.mkdir(parents=True, exist_ok=True)
    try:
        matrix, details = fit_and_score_subject(
            series[shortest_index],
            int(subject["subject_id"]),
            args.seeds[0],
            smoke_args,
            device,
            temporary,
        )
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    features = flatten_off_diagonal(matrix[None])
    if matrix.shape != (ROI_COUNT, ROI_COUNT) or features.shape != (1, 8010):
        raise AssertionError(
            f"Unexpected smoke shapes: matrix={matrix.shape}, features={features.shape}"
        )
    report = {
        "model": MODEL_NAME,
        "official_components": {
            "predictor": "ResidualMLP",
            "regularizer": "Fast-Shap with one Rademacher projection",
            "score": "empirical Info-Shap",
            "lag_aggregation": "native max over lag",
        },
        "device": str(device),
        "subjects": len(subjects),
        "class_counts": dict(Counter(subject["diagnosis"] for subject in subjects)),
        "sites": len({subject["site"] for subject in subjects}),
        "roi_count": len(roi_labels),
        "length_range": [int(lengths.min()), int(lengths.max())],
        "shortest_split": chronological_split_and_normalize(
            series[shortest_index], args.lag
        )[3],
        "longest_split": chronological_split_and_normalize(
            series[longest_index], args.lag
        )[3],
        "trained_subject": int(subject["subject_id"]),
        "training_result": details,
        "matrix_shape": list(matrix.shape),
        "feature_count": int(features.shape[1]),
        "continuous_range": [float(matrix.min()), float(matrix.max())],
        "direction": "EC[source,target] = official graph[target,source].T",
        "classification_cv": validate_grouped_splits(subjects, args.seeds[0]),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--hidden-dim", type=int, default=50)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ind-lambda", type=float, default=1e-4)
    parser.add_argument("--int-lambda", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--importance-batch-size", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--subject-log-every", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    positive = (
        args.lag,
        args.hidden_dim,
        args.layers,
        args.max_epochs,
        args.patience,
        args.batch_size,
        args.importance_batch_size,
        args.log_every,
        args.subject_log_every,
    )
    if min(positive) < 1:
        parser.error("lag, dimensions, epochs, patience, and batch sizes must be positive")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning-rate must be positive and weight-decay nonnegative")
    if args.ind_lambda < 0 or args.int_lambda < 0:
        parser.error("Fast-Shap regularization strengths must be nonnegative")
    if not 0 <= args.dropout < 1:
        parser.error("dropout must be in [0, 1)")
    return args


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    configure_determinism()
    device = resolve_device(args.device, args.gpu_id)
    if args.smoke_test:
        smoke_test(args, device)
        return

    subjects = ABIDE_REFERENCE.collect_subjects(
        ABIDE_REFERENCE.ROI_DIR, ABIDE_REFERENCE.PHENOTYPE_PATH
    )
    if len(subjects) != 871:
        raise ValueError(f"Expected 871 ABIDE-I subjects, found {len(subjects)}")
    series, roi_labels, original_lengths = load_abide_data(subjects)
    run_dir = args.output or DEFAULT_OUTPUT_DIR
    config_path = run_dir / "config.json"
    expected_config = {
        "model": MODEL_NAME,
        "dataset": "ABIDE-I C-PAC filt_noglobal AAL90",
        "seeds": args.seeds,
        "subject_count": len(subjects),
        "class_counts": dict(Counter(subject["diagnosis"] for subject in subjects)),
        "site_count": len({subject["site"] for subject in subjects}),
        "roi_count": ROI_COUNT,
        "feature_count": ROI_COUNT * (ROI_COUNT - 1),
        "training": training_signature(args),
        "direction": "official graph[target,source] transposed to EC[source,target]",
        "classification": {
            "outer_folds": DEFAULT_CLASSIFIER_CONFIG.outer_folds,
            "inner_folds": DEFAULT_CLASSIFIER_CONFIG.inner_folds,
            "c_values": list(DEFAULT_CLASSIFIER_CONFIG.c_values),
            "probability_threshold": DEFAULT_CLASSIFIER_CONFIG.probability_threshold,
            "site_grouped": True,
        },
        "device": str(device),
    }
    if run_dir.exists() and any(run_dir.iterdir()) and not config_path.is_file() and not args.resume:
        raise FileExistsError(f"Refusing to write into non-empty output directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if config_path.is_file():
        if not args.resume:
            raise FileExistsError(f"Refusing to overwrite {config_path}; pass --resume")
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        saved_comparable = {key: value for key, value in saved.items() if key != "device"}
        expected_comparable = {
            key: value for key, value in expected_config.items() if key != "device"
        }
        if saved_comparable != expected_comparable:
            raise ValueError("Resume configuration differs from the existing F-SRNGC ABIDE-I run")
    else:
        save_json(expected_config, config_path)

    print(
        f"F-SRNGC ABIDE-I: subjects={len(subjects)} seeds={len(args.seeds)} "
        f"independent_fits={len(subjects) * len(args.seeds)} "
        f"max_epochs={args.max_epochs} patience={args.patience} device={device}",
        flush=True,
    )
    all_rows: list[dict] = []
    for seed in args.seeds:
        all_rows.extend(
            run_seed(
                subjects,
                series,
                roi_labels,
                original_lengths,
                seed,
                args,
                run_dir,
                device,
            )
        )
    write_csv(all_rows, run_dir / "all_seeds_classification_metrics.csv")
    summaries = []
    for seed in args.seeds:
        rows = [row for row in all_rows if int(float(row["seed"])) == seed]
        summary = {"seed": seed}
        for metric in METRIC_ORDER:
            values = np.asarray([float(row[metric]) for row in rows]) * 100
            summary[f"{metric}_mean_percent"] = float(values.mean())
            summary[f"{metric}_sd_percent"] = float(values.std(ddof=1))
        summaries.append(summary)
    write_csv(summaries, run_dir / "summary.csv")
    print(f"Results: {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
