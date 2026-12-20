"""Run subject-wise CR-VAE effective-connectivity classification on ABIDE-I."""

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


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
for path in (HERE, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from MemoryEC.utils import configure_determinism, save_json, zero_diagonal
from MemoryEC.utils.classification import (
    DEFAULT_CLASSIFIER_CONFIG,
    METRIC_ORDER,
    evaluate_grouped_svm,
    print_fold_summary,
)
from models.cgru_error import CRVAE, train_phase1


MODEL_NAME = "CR-VAE"
ROI_COUNT = 90
DEFAULT_OUTPUT_DIR = HERE / "outputs" / "abide_i_subjectwise"


def load_memoryec_abide_module():
    path = PROJECT_ROOT / "MemoryEC" / "main_ABIDE-I.py"
    spec = importlib.util.spec_from_file_location("memoryec_abide_reference", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load MemoryEC ABIDE-I reference from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ABIDE_REFERENCE = load_memoryec_abide_module()


def set_seed(seed: int) -> None:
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
        if full_bold.shape[0] <= 20:
            raise ValueError(
                f"Subject {subject['subject_id']} has too few timepoints: {full_bold.shape[0]}"
            )
        values = full_bold[:, :ROI_COUNT]
        mean = values.mean(axis=0, keepdims=True)
        std = values.std(axis=0, keepdims=True).clip(min=1e-6)
        series.append(((values - mean) / std).astype(np.float32, copy=False))
    if source_roi_counts != {116}:
        raise ValueError(f"Expected 116 source ROIs, found {sorted(source_roi_counts)}")
    return series, roi_labels or [], original_lengths


def subject_training_seed(seed: int, subject_id: int) -> int:
    return int((seed * 1_000_003 + subject_id * 97) % (2**31 - 1))


def fit_subject_ec(
    bold: np.ndarray,
    subject_id: int,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
    max_iter: int | None = None,
    hidden: int | None = None,
) -> tuple[np.ndarray, list[float], int, float]:
    fit_seed = subject_training_seed(seed, subject_id)
    set_seed(fit_seed)
    nodes = bold.shape[1]
    model = CRVAE(
        nodes,
        np.ones((nodes, nodes), dtype=np.float32),
        args.hidden if hidden is None else hidden,
    ).to(device)
    started = time.time()
    history = train_phase1(
        model,
        torch.from_numpy(bold[None]).to(device),
        context=args.context,
        lr=args.learning_rate,
        max_iter=args.max_iter if max_iter is None else max_iter,
        lam=args.lambda_sparse,
        lam_ridge=args.lambda_ridge,
        check_every=args.check_every if max_iter is None else 1,
        batch_size=args.batch_size,
        verbose=args.verbose if max_iter is None else 0,
    )
    with torch.inference_mode():
        raw_target_source = model.GC(threshold=False).detach().cpu().numpy()
    matrix = zero_diagonal(raw_target_source.T.astype(np.float32, copy=False))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return matrix, history, parameter_count, time.time() - started


def flatten_off_diagonal(matrices: np.ndarray) -> np.ndarray:
    return matrices[:, ~np.eye(matrices.shape[-1], dtype=bool)]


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


def training_signature(args: argparse.Namespace) -> dict:
    return {
        "strategy": "one independently fitted unsupervised CR-VAE per subject",
        "context": args.context,
        "hidden": args.hidden,
        "max_iter": args.max_iter,
        "check_every": args.check_every,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "lambda_sparse": args.lambda_sparse,
        "lambda_ridge": args.lambda_ridge,
        "preprocessing": "full-sequence per-subject per-ROI z-score",
        "variable_length": True,
        "internal_windows": "all overlapping CR-VAE context windows",
        "diagnosis_labels_used": False,
    }


def experiment_name(args: argparse.Namespace) -> str:
    seeds = "-".join(map(str, args.seeds))
    return f"CR-VAE_ABIDE-I_context{args.context}_iter{args.max_iter}_seeds{seeds}"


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
            saved_ids = archive["subject_ids"].astype(np.int64)
            expected_ids = np.asarray([subject["subject_id"] for subject in subjects])
            if not np.array_equal(saved_ids, expected_ids):
                raise ValueError(f"Saved ABIDE subject order differs for seed={seed}")
            return archive["ec"].astype(np.float32), []

    cache_dir = seed_dir / ".subject_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    matrices = np.empty((len(subjects), ROI_COUNT, ROI_COUNT), dtype=np.float32)
    subject_rows: list[dict] = []
    for index, (subject, bold) in enumerate(zip(subjects, series)):
        subject_id = int(subject["subject_id"])
        cache_path = cache_dir / f"{index:04d}_{subject_id}.npy"
        metadata_path = cache_dir / f"{index:04d}_{subject_id}.json"
        if args.resume and cache_path.is_file() and metadata_path.is_file():
            matrix = np.load(cache_path, allow_pickle=False)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if matrix.shape != (ROI_COUNT, ROI_COUNT):
                raise ValueError(f"Invalid cached EC shape for subject {subject_id}: {matrix.shape}")
            status = "cached"
        else:
            matrix, history, parameter_count, elapsed = fit_subject_ec(
                bold, subject_id, seed, args, device
            )
            metadata = {
                "seed": seed,
                "subject_id": subject_id,
                "site": subject["site"],
                "diagnosis_label_used": False,
                "timepoints": int(len(bold)),
                "context_windows": int(len(bold) - args.context),
                "fit_seed": subject_training_seed(seed, subject_id),
                "parameter_count": parameter_count,
                "training_history": history,
                "elapsed_seconds": elapsed,
            }
            atomic_save_array(matrix, cache_path)
            save_json(metadata, metadata_path)
            status = "trained"
        matrices[index] = matrix
        subject_rows.append({**metadata, "status": status})
        completed = index + 1
        if completed == 1 or completed % args.log_every == 0 or completed == len(subjects):
            print(
                f"seed={seed} CR-VAE subjects={completed}/{len(subjects)} "
                f"subject={subject_id} timepoints={len(bold)} status={status}",
                flush=True,
            )
    return matrices, subject_rows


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
    final_path = seed_dir / "ec_continuous.npz"
    matrices, subject_rows = extract_seed_matrices(
        subjects, series, seed, args, seed_dir, device
    )
    subject_ids = np.asarray([subject["subject_id"] for subject in subjects], dtype=np.int64)
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    sites = np.asarray([subject["site"] for subject in subjects], dtype=str)
    if not final_path.is_file():
        np.savez_compressed(
            final_path,
            ec=matrices,
            subject_ids=subject_ids,
            labels=labels,
            sites=sites,
            roi_labels=np.asarray(roi_labels, dtype=str),
            original_lengths=original_lengths,
        )
    if subject_rows:
        write_csv(subject_rows, seed_dir / "subject_fit_log.csv")

    features = flatten_off_diagonal(matrices)
    if features.shape != (len(subjects), ROI_COUNT * (ROI_COUNT - 1)):
        raise AssertionError(f"Unexpected CR-VAE feature shape: {features.shape}")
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
    print_fold_summary(seed, fold_rows)
    save_json(
        {
            "model": MODEL_NAME,
            "seed": seed,
            "protocol": "subject-wise unsupervised CR-VAE fitting followed by nested site-grouped SVM",
            "estimator_scope": "each subject is fitted independently using only that subject's BOLD sequence",
            "test_label_or_cross_subject_leakage": False,
            "direction": "CR-VAE GC[target, source] transposed to EC[source, target]",
            "continuous_ec": True,
            "thresholding": False,
            "feature_count": int(features.shape[1]),
            "training": training_signature(args),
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
    cache_dir = seed_dir / ".subject_cache"
    if cache_dir.is_dir():
        shutil.rmtree(cache_dir)
    return fold_rows


def smoke_test(args: argparse.Namespace, device: torch.device) -> None:
    subjects = ABIDE_REFERENCE.collect_subjects(
        ABIDE_REFERENCE.ROI_DIR, ABIDE_REFERENCE.PHENOTYPE_PATH
    )
    if len(subjects) != 871:
        raise AssertionError(f"Expected 871 subjects, found {len(subjects)}")
    series, roi_labels, lengths = load_abide_data(subjects)
    test_indices = [int(np.argmin(lengths)), int(np.argmax(lengths))]
    matrices = []
    reports = []
    for index in test_indices:
        subject = subjects[index]
        matrix, history, parameter_count, elapsed = fit_subject_ec(
            series[index],
            int(subject["subject_id"]),
            args.seeds[0],
            args,
            device,
            max_iter=1,
            hidden=min(args.hidden, 8),
        )
        if matrix.shape != (ROI_COUNT, ROI_COUNT):
            raise AssertionError(f"Unexpected EC shape: {matrix.shape}")
        if not np.all(np.diag(matrix) == 0) or not np.isfinite(matrix).all():
            raise AssertionError("CR-VAE EC matrix has an invalid diagonal or non-finite values")
        matrices.append(matrix)
        reports.append(
            {
                "subject_id": int(subject["subject_id"]),
                "timepoints": int(len(series[index])),
                "context_windows": int(len(series[index]) - args.context),
                "history": history,
                "parameter_count_hidden8": parameter_count,
                "elapsed_seconds": elapsed,
                "continuous_range": [float(matrix.min()), float(matrix.max())],
            }
        )
    features = flatten_off_diagonal(np.stack(matrices))
    if features.shape != (2, 8010):
        raise AssertionError(f"Unexpected smoke feature shape: {features.shape}")
    print(
        json.dumps(
            {
                "model": MODEL_NAME,
                "device": str(device),
                "subjects": len(subjects),
                "class_counts": dict(Counter(subject["diagnosis"] for subject in subjects)),
                "sites": len({subject["site"] for subject in subjects}),
                "roi_count": len(roi_labels),
                "original_length_range": [int(lengths.min()), int(lengths.max())],
                "variable_length_full_sequence": True,
                "direction": "EC[source, target] = CR-VAE GC[target, source].T",
                "matrix_shape": [ROI_COUNT, ROI_COUNT],
                "feature_count": int(features.shape[1]),
                "subjects_checked": reports,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--context", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=5e-2)
    parser.add_argument("--lambda-sparse", type=float, default=0.01)
    parser.add_argument("--lambda-ridge", type=float, default=0.0)
    parser.add_argument("--verbose", type=int, choices=(0, 1), default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    if args.context < 11:
        parser.error("--context must be at least 11 for the CR-VAE encoder")
    positive = (
        args.hidden,
        args.max_iter,
        args.check_every,
        args.batch_size,
        args.log_every,
    )
    if min(positive) < 1:
        parser.error("hidden, max-iter, check-every, batch-size, and log-every must be positive")
    if args.learning_rate <= 0 or args.lambda_sparse < 0 or args.lambda_ridge < 0:
        parser.error("learning-rate must be positive and regularization values nonnegative")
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
    print(
        f"CR-VAE ABIDE-I: subjects={len(subjects)} seeds={len(args.seeds)} "
        f"independent_fits={len(subjects) * len(args.seeds)} "
        f"iterations_per_fit={args.max_iter} device={device}",
        flush=True,
    )
    run_dir = args.output or DEFAULT_OUTPUT_DIR / experiment_name(args)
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
        "direction": "CR-VAE GC[target, source] transposed to EC[source, target]",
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
            raise ValueError("Resume configuration differs from the existing CR-VAE ABIDE-I run")
    else:
        save_json(expected_config, config_path)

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
        rows = [row for row in all_rows if int(row["seed"]) == seed]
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
