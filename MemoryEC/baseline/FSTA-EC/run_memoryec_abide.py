"""Leakage-free FSTA-EC connectivity classification on ABIDE-I."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
for path in (PROJECT_ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from MemoryEC.utils import configure_determinism, save_json, zero_diagonal
from MemoryEC.utils.classification import (
    DEFAULT_CLASSIFIER_CONFIG,
    METRIC_LABELS,
    METRIC_ORDER,
    classification_metrics,
    grouped_stratified_cv,
    print_fold_summary,
)
from model.FSTA import FSTA
from model.Optim import ScheduledOptim
from utils.utils import loss_func


MODEL_NAME = "FSTA-EC"
TIMEPOINTS = 78
WINDOW_STRIDE = 39
ROI_COUNT = 90
OUTPUT_DIR = HERE / "outputs" / "abide_i_within_network"


def load_memoryec_abide_module():
    path = PROJECT_ROOT / "MemoryEC" / "main_ABIDE-I.py"
    spec = importlib.util.spec_from_file_location("memoryec_abide_reference", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load MemoryEC ABIDE-I reference from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ABIDE_REFERENCE = load_memoryec_abide_module()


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


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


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


def model_options(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        nodes_num=ROI_COUNT,
        time_num=TIMEPOINTS,
        d_model=args.d_model,
        d_inner_hid=args.d_inner_hid,
        d_k=args.d_k,
        d_v=args.d_v,
        n_head=args.n_head,
        alpha_sp=args.alpha_sp,
        soft_threshold=0.5,
        dropout=args.dropout,
        num_hidden_layers=1,
        num_attention_heads=2,
        hidden_act="gelu",
        attention_probs_dropout_prob=0.5,
        hidden_dropout_prob=0.5,
        initializer_range=0.02,
        no_filters=False,
        model_name="FMLPRec",
        weight_decay=0.0,
        adam_beta1=0.9,
        adam_beta2=0.999,
        variance=5,
    )


def build_model(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[FSTA, ScheduledOptim, loss_func]:
    options = model_options(args)
    model = FSTA(
        options,
        TIMEPOINTS,
        args.d_model,
        args.d_inner_hid,
        args.n_head,
        args.d_k,
        args.d_v,
        dropout=args.dropout,
    ).to(device)
    optimizer = ScheduledOptim(
        optim.Adam(
            [{"params": model.parameters()}],
            betas=(args.adam_beta1, args.adam_beta2),
            eps=1e-9,
        ),
        args.lr_mul,
        args.d_model,
        args.warmup_steps,
    )
    criterion = loss_func(alpha_sp=args.alpha_sp).to(device)
    return model, optimizer, criterion


def training_signature(args: argparse.Namespace) -> dict:
    return {
        "window_size": TIMEPOINTS,
        "window_stride": WINDOW_STRIDE,
        "terminal_alignment": True,
        "nodes": ROI_COUNT,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "d_model": args.d_model,
        "d_inner_hid": args.d_inner_hid,
        "d_k": args.d_k,
        "d_v": args.d_v,
        "n_head": args.n_head,
        "dropout": args.dropout,
        "alpha_sp": args.alpha_sp,
        "lr_mul": args.lr_mul,
        "warmup_steps": args.warmup_steps,
        "adam_betas": [args.adam_beta1, args.adam_beta2],
        "subject_preprocessing": "full-sequence per-subject per-ROI z-score, then sliding windows",
        "training_sampling": "one uniformly sampled window per training subject per epoch",
        "training_labels_used": False,
    }


def sliding_window_starts(length: int) -> list[int]:
    if length < TIMEPOINTS:
        raise ValueError(f"Sequence length {length} is shorter than window_size={TIMEPOINTS}")
    starts = list(range(0, length - TIMEPOINTS + 1, WINDOW_STRIDE))
    final_start = length - TIMEPOINTS
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def load_abide_data(
    subjects: list[dict],
) -> tuple[list[np.ndarray], list[list[int]], list[str], np.ndarray]:
    data: list[np.ndarray] = []
    starts_by_subject: list[list[int]] = []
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
        if full_bold.shape[0] < TIMEPOINTS:
            raise ValueError(
                f"Subject {subject['subject_id']} has only {full_bold.shape[0]} timepoints"
            )
        values = full_bold[:, :ROI_COUNT]
        mean = values.mean(axis=0, keepdims=True)
        std = values.std(axis=0, keepdims=True).clip(min=1e-6)
        standardized = ((values - mean) / std).astype(np.float32, copy=False)
        data.append(standardized)
        starts_by_subject.append(sliding_window_starts(len(standardized)))
    if source_roi_counts != {116}:
        raise ValueError(f"Expected 116 source ROIs, found {sorted(source_roi_counts)}")
    return data, starts_by_subject, roi_labels or [], original_lengths


def sample_balanced_epoch_windows(
    data: list[np.ndarray],
    starts_by_subject: list[list[int]],
    indices: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    subject_order = rng.permutation(indices)
    selected_starts = np.empty(len(subject_order), dtype=np.int32)
    windows = np.empty((len(subject_order), TIMEPOINTS, ROI_COUNT), dtype=np.float32)
    for local_index, subject_index in enumerate(subject_order):
        start = int(rng.choice(starts_by_subject[int(subject_index)]))
        selected_starts[local_index] = start
        windows[local_index] = data[int(subject_index)][start : start + TIMEPOINTS]
    return windows, subject_order, selected_starts


def make_epoch_loader(windows: np.ndarray, batch_size: int) -> torch.utils.data.DataLoader:
    tensor = torch.from_numpy(windows)
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(tensor),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )


def train_fold_model(
    seed: int,
    fold: int,
    train_index: np.ndarray,
    data: list[np.ndarray],
    starts_by_subject: list[list[int]],
    args: argparse.Namespace,
    fold_dir: Path,
    device: torch.device,
) -> tuple[FSTA, dict]:
    final_path = fold_dir / "final_model.pt"
    latest_path = fold_dir / ".latest_training_state.pt"
    signature = training_signature(args)
    model, optimizer, criterion = build_model(args, device)
    start_epoch = 1
    history: list[dict] = []

    if args.resume and latest_path.is_file():
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if (
            state.get("signature") != signature
            or state.get("seed") != seed
            or state.get("fold") != fold
            or state.get("train_subject_ids") != train_index.tolist()
        ):
            raise ValueError(f"Resume settings differ for seed={seed} fold={fold}")
        model.load_state_dict(state["model_state"], strict=True)
        optimizer._optimizer.load_state_dict(state["optimizer_state"])
        optimizer.n_steps = int(state["optimizer_steps"])
        start_epoch = int(state["completed_epoch"]) + 1
        history = list(state["history"])
        restore_rng_state(state["rng_state"])
        print(
            f"seed={seed} fold={fold} resume_epoch={start_epoch}", flush=True
        )
    elif args.resume and final_path.is_file():
        checkpoint = torch.load(final_path, map_location=device, weights_only=False)
        if (
            checkpoint.get("signature") != signature
            or checkpoint.get("seed") != seed
            or checkpoint.get("fold") != fold
            or checkpoint.get("train_subject_ids") != train_index.tolist()
        ):
            raise ValueError(f"Saved checkpoint settings differ for seed={seed} fold={fold}")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval()
        model.requires_grad_(False)
        return model, checkpoint

    started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        windows, subject_order, _ = sample_balanced_epoch_windows(
            data,
            starts_by_subject,
            train_index,
            seed + fold * 1_000_003 + epoch,
        )
        if len(np.unique(subject_order)) != len(train_index):
            raise AssertionError("Balanced epoch sampling must use every training subject once")
        loader = make_epoch_loader(windows, args.batch_size)
        model.train()
        losses = []
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            prediction, attention = model(batch)
            loss = criterion(prediction, attention, batch)
            loss.backward()
            optimizer.step_and_update_lr()
            losses.append(float(loss.detach()))
        epoch_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "training_loss": epoch_loss})
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(
                f"seed={seed} fold={fold} epoch={epoch:03d}/{args.epochs} "
                f"loss={epoch_loss:.6f}",
                flush=True,
            )
        atomic_torch_save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer._optimizer.state_dict(),
            "optimizer_steps": optimizer.n_steps,
            "completed_epoch": epoch,
            "history": history,
            "rng_state": capture_rng_state(),
            "signature": signature,
            "seed": seed,
            "fold": fold,
            "train_subject_ids": train_index.tolist(),
        }, latest_path)

    checkpoint = {
        "model_state": model.state_dict(),
        "completed_epoch": args.epochs,
        "final_training_loss": history[-1]["training_loss"],
        "history": history,
        "signature": signature,
        "seed": seed,
        "fold": fold,
        "train_subject_ids": train_index.tolist(),
        "elapsed_training_seconds": time.time() - started,
        "selection": "fixed final epoch following the official FSTA-EC training protocol",
    }
    atomic_torch_save(checkpoint, final_path)
    latest_path.unlink(missing_ok=True)
    model.eval()
    model.requires_grad_(False)
    return model, checkpoint


def infer_subject_matrices(
    model: FSTA,
    data: list[np.ndarray],
    starts_by_subject: list[list[int]],
    indices: np.ndarray,
    device: torch.device,
    log_prefix: str,
) -> tuple[np.ndarray, int, float]:
    matrices = np.zeros((len(indices), ROI_COUNT, ROI_COUNT), dtype=np.float32)
    model.eval()
    model.requires_grad_(False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    with torch.inference_mode():
        for local_index, subject_index in enumerate(indices):
            subject_matrices = []
            for start in starts_by_subject[int(subject_index)]:
                window = data[int(subject_index)][start : start + TIMEPOINTS]
                sample = torch.from_numpy(window[None]).to(device)
                _, attention = model(sample)
                subject_matrices.append(attention.detach().cpu().numpy().T)
            matrix = np.mean(subject_matrices, axis=0, dtype=np.float64).astype(np.float32)
            matrices[local_index] = zero_diagonal(matrix)
            completed = local_index + 1
            if completed == 1 or completed % 50 == 0 or completed == len(indices):
                peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
                print(
                    f"{log_prefix} EC inference: {completed}/{len(indices)} "
                    f"peak_cuda_gib={peak / 2**30:.3f}",
                    flush=True,
                )
    peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return matrices, peak_bytes, time.time() - started


def flatten_off_diagonal(matrices: np.ndarray) -> np.ndarray:
    return matrices[:, ~np.eye(matrices.shape[-1], dtype=bool)]


def classify_fold(
    train_features: np.ndarray,
    test_features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    seed: int,
    fold: int,
) -> tuple[dict, np.ndarray, np.ndarray]:
    inner_cv = grouped_stratified_cv(seed + fold, DEFAULT_CLASSIFIER_CONFIG.inner_folds)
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
        {"svc__C": list(DEFAULT_CLASSIFIER_CONFIG.c_values)},
        scoring="roc_auc",
        cv=inner_cv,
        n_jobs=1,
        refit=True,
    )
    search.fit(
        train_features,
        labels[train_index],
        groups=groups[train_index],
    )
    positive_index = int(np.flatnonzero(search.classes_ == 1)[0])
    scores = search.predict_proba(test_features)[:, positive_index]
    predictions = (
        scores >= DEFAULT_CLASSIFIER_CONFIG.probability_threshold
    ).astype(np.int8)
    metrics = classification_metrics(labels[test_index], scores, predictions)
    row = {
        "seed": seed,
        "fold": fold,
        "train_subjects": len(train_index),
        "test_subjects": len(test_index),
        "train_sites": len(set(groups[train_index])),
        "test_sites": len(set(groups[test_index])),
        "best_kernel": "rbf",
        "best_c": float(search.best_params_["svc__C"]),
        "best_gamma": "scale",
        **metrics,
    }
    rendered = " | ".join(
        f"{METRIC_LABELS[key]} {100 * metrics[key]:.2f}" for key in METRIC_ORDER
    )
    print(
        f"Fold {fold:02d} best model: C={row['best_c']:g} | {rendered}",
        flush=True,
    )
    return row, scores, predictions


def validate_outer_splits(subjects: list[dict], seed: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    groups = np.asarray([subject["site"] for subject in subjects])
    dummy = np.zeros((len(subjects), 1), dtype=np.float32)
    splits = []
    coverage = np.zeros(len(subjects), dtype=np.int8)
    rows = []
    for fold, (train_index, test_index) in enumerate(
        grouped_stratified_cv(seed, DEFAULT_CLASSIFIER_CONFIG.outer_folds).split(
            dummy, labels, groups
        ),
        start=1,
    ):
        if set(groups[train_index]) & set(groups[test_index]):
            raise AssertionError(f"Site leakage detected in fold {fold}")
        coverage[test_index] += 1
        splits.append((train_index, test_index))
        rows.append({
            "fold": fold,
            "train": len(train_index),
            "test": len(test_index),
            "train_sites": len(set(groups[train_index])),
            "test_sites": len(set(groups[test_index])),
        })
    if not np.all(coverage == 1):
        raise AssertionError("Every subject must occur in exactly one outer test fold")
    return splits, {"folds": rows, "coverage_exactly_once": True, "site_disjoint": True}


def smoke_test(args: argparse.Namespace, device: torch.device) -> None:
    subjects = ABIDE_REFERENCE.collect_subjects(
        ABIDE_REFERENCE.ROI_DIR, ABIDE_REFERENCE.PHENOTYPE_PATH
    )
    if len(subjects) != 871:
        raise AssertionError(f"Expected 871 subjects, found {len(subjects)}")
    data, starts_by_subject, _, original_lengths = load_abide_data(subjects)
    for length in (TIMEPOINTS, 116, 316):
        starts = sliding_window_starts(length)
        covered = np.zeros(length, dtype=bool)
        for start in starts:
            covered[start : start + TIMEPOINTS] = True
        if not covered.all() or starts[-1] != length - TIMEPOINTS:
            raise AssertionError(f"Sliding windows do not fully cover length={length}: {starts}")
    if sliding_window_starts(TIMEPOINTS) != [0]:
        raise AssertionError("A sequence equal to window_size must produce exactly one window")
    if sliding_window_starts(116) != [0, 38]:
        raise AssertionError("Terminal alignment for length=116 is incorrect")
    splits, split_report = validate_outer_splits(subjects, args.seeds[0])
    train_index, test_index = splits[0]
    if set(train_index) & set(test_index):
        raise AssertionError("Outer train/test subject leakage")
    seed_everything(args.seeds[0])
    model, optimizer, criterion = build_model(args, device)
    balanced_windows, balanced_subjects, _ = sample_balanced_epoch_windows(
        data,
        starts_by_subject,
        train_index,
        args.seeds[0],
    )
    if len(balanced_subjects) != len(train_index) or len(np.unique(balanced_subjects)) != len(train_index):
        raise AssertionError("Each training subject must contribute exactly one window per epoch")
    batch = torch.from_numpy(balanced_windows[:2]).to(device)
    model.train()
    optimizer.zero_grad()
    prediction, attention = model(batch)
    loss = criterion(prediction, attention, batch)
    if not torch.isfinite(loss):
        raise AssertionError("FSTA-EC smoke training loss is not finite")
    loss.backward()
    if not any(parameter.grad is not None for parameter in model.parameters()):
        raise AssertionError("FSTA-EC received no gradients")
    optimizer.step_and_update_lr()
    inference_index = next(
        (int(index) for index in test_index if len(starts_by_subject[int(index)]) > 1),
        int(test_index[0]),
    )
    matrices, peak, elapsed = infer_subject_matrices(
        model,
        data,
        starts_by_subject,
        np.asarray([inference_index]),
        device,
        "smoke",
    )
    matrix = matrices[0]
    if matrix.shape != (ROI_COUNT, ROI_COUNT) or not np.all(np.diag(matrix) == 0):
        raise AssertionError(f"Unexpected EC matrix shape or diagonal: {matrix.shape}")
    report = {
        "model": MODEL_NAME,
        "protocol": "outer-fold training-subject-only unsupervised FSTA-EC",
        "zero_shot_simulation_transfer": False,
        "zero_shot_limitation": "FSTA Fourier parameters are fixed to both time_num and nodes_num",
        "device": str(device),
        "subjects": len(subjects),
        "class_counts": dict(Counter(subject["diagnosis"] for subject in subjects)),
        "sites": len({subject["site"] for subject in subjects}),
        "original_time_lengths": {
            str(length): int(np.sum(original_lengths == length))
            for length in sorted(set(original_lengths.tolist()))
        },
        "window_size": TIMEPOINTS,
        "window_stride": WINDOW_STRIDE,
        "terminal_alignment": True,
        "full_sequence_coverage": True,
        "training_sampling": "one uniformly sampled window per training subject per epoch",
        "inference_windows_for_smoke_subject": len(starts_by_subject[inference_index]),
        "inference_aggregation": "mean continuous EC over independently inferred windows",
        "training_batch_loss": float(loss.detach()),
        "matrix_shape": list(matrix.shape),
        "feature_count": ROI_COUNT * (ROI_COUNT - 1),
        "direction": "matrix[source, target] = official FSTA spatial_attention.T",
        "continuous_range": [float(matrix.min()), float(matrix.max())],
        "peak_cuda_memory_bytes": peak,
        "elapsed_single_subject_all_windows_inference_seconds": elapsed,
        "classification_cv": split_report,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def experiment_name(args: argparse.Namespace) -> str:
    return (
        f"FSTA-EC_ABIDE-I_C-PAC_window{TIMEPOINTS}_stride{WINDOW_STRIDE}_e{args.epochs}_"
        f"seeds{'-'.join(map(str, args.seeds))}"
    )


def run_seed(
    seed: int,
    args: argparse.Namespace,
    subjects: list[dict],
    data: list[np.ndarray],
    starts_by_subject: list[list[int]],
    roi_labels: list[str],
    original_lengths: np.ndarray,
    run_dir: Path,
    device: torch.device,
) -> list[dict]:
    seed_dir = run_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    groups = np.asarray([subject["site"] for subject in subjects])
    subject_ids = np.asarray([subject["subject_id"] for subject in subjects], dtype=np.int64)
    splits, split_report = validate_outer_splits(subjects, seed)
    out_of_fold_matrices = np.zeros(
        (len(subjects), ROI_COUNT, ROI_COUNT), dtype=np.float32
    )
    fold_rows: list[dict] = []
    prediction_rows: list[dict] = []

    for fold, (train_index, test_index) in enumerate(splits, start=1):
        fold_dir = seed_dir / f"fold_{fold:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_run_path = fold_dir / "run.json"
        fold_ec_path = fold_dir / "test_ec_continuous.npz"
        fold_metrics_path = fold_dir / "classification_metrics.csv"
        fold_predictions_path = fold_dir / "subject_predictions.csv"
        if (
            args.resume
            and fold_run_path.is_file()
            and fold_ec_path.is_file()
            and fold_metrics_path.is_file()
            and fold_predictions_path.is_file()
        ):
            with np.load(fold_ec_path, allow_pickle=False) as archive:
                saved_index = archive["subject_indices"].astype(int)
                if not np.array_equal(saved_index, test_index):
                    raise ValueError(f"Saved test indices differ for seed={seed} fold={fold}")
                out_of_fold_matrices[test_index] = archive["ec"]
            metric_row = next(csv.DictReader(fold_metrics_path.open(encoding="utf-8")))
            numeric_metrics = {
                "seed", "fold", "train_subjects", "test_subjects", "train_sites",
                "test_sites", "best_c", "accuracy", "precision", "recall", "f1",
                "auroc", "auprc", "feature_count",
            }
            fold_rows.append({
                key: (float(value) if key in numeric_metrics else value)
                for key, value in metric_row.items()
            })
            prediction_rows.extend(csv.DictReader(fold_predictions_path.open(encoding="utf-8")))
            print(f"seed={seed} fold={fold} already complete; skipping", flush=True)
            continue

        seed_everything(seed)
        model, checkpoint = train_fold_model(
            seed,
            fold,
            train_index,
            data,
            starts_by_subject,
            args,
            fold_dir,
            device,
        )
        train_matrices, train_peak, train_inference_seconds = infer_subject_matrices(
            model,
            data,
            starts_by_subject,
            train_index,
            device,
            f"seed={seed} fold={fold} train",
        )
        test_matrices, test_peak, test_inference_seconds = infer_subject_matrices(
            model,
            data,
            starts_by_subject,
            test_index,
            device,
            f"seed={seed} fold={fold} test",
        )
        train_features = flatten_off_diagonal(train_matrices)
        test_features = flatten_off_diagonal(test_matrices)
        row, scores, predictions = classify_fold(
            train_features,
            test_features,
            labels,
            groups,
            train_index,
            test_index,
            seed,
            fold,
        )
        row["feature_count"] = train_features.shape[1]
        row["checkpoint"] = str(
            (fold_dir / "final_model.pt").relative_to(run_dir)
        )
        fold_rows.append(row)
        current_predictions = [{
            "seed": seed,
            "fold": fold,
            "subject_id": int(subject_ids[subject_index]),
            "site": str(groups[subject_index]),
            "diagnosis": "ASD" if labels[subject_index] == 1 else "Control",
            "label_asd": int(labels[subject_index]),
            "asd_probability": float(scores[local_index]),
            "prediction": "ASD" if predictions[local_index] == 1 else "Control",
        } for local_index, subject_index in enumerate(test_index)]
        prediction_rows.extend(current_predictions)
        out_of_fold_matrices[test_index] = test_matrices
        np.savez_compressed(
            fold_ec_path,
            ec=test_matrices,
            subject_indices=test_index.astype(np.int32),
            subject_ids=subject_ids[test_index],
            labels=labels[test_index],
            sites=groups[test_index].astype(str),
            roi_labels=np.asarray(roi_labels, dtype=str),
            original_lengths=original_lengths[test_index],
            window_counts=np.asarray(
                [len(starts_by_subject[int(index)]) for index in test_index],
                dtype=np.int16,
            ),
        )
        write_csv([row], fold_metrics_path)
        write_csv(current_predictions, fold_predictions_path)
        save_json({
            "seed": seed,
            "fold": fold,
            "protocol": "FSTA-EC is trained without labels on outer training subjects only",
            "train_subject_indices": train_index.tolist(),
            "test_subject_indices": test_index.tolist(),
            "train_sites": sorted(set(groups[train_index].tolist())),
            "test_sites": sorted(set(groups[test_index].tolist())),
            "site_overlap": sorted(
                set(groups[train_index]) & set(groups[test_index])
            ),
            "test_subjects_used_for_fsta_training": False,
            "diagnosis_labels_used_for_fsta_training": False,
            "model_selection": checkpoint["selection"],
            "completed_epochs": checkpoint["completed_epoch"],
            "final_training_loss": checkpoint["final_training_loss"],
            "training_signature": training_signature(args),
            "train_window_count_range": [
                min(len(starts_by_subject[int(index)]) for index in train_index),
                max(len(starts_by_subject[int(index)]) for index in train_index),
            ],
            "test_window_count_range": [
                min(len(starts_by_subject[int(index)]) for index in test_index),
                max(len(starts_by_subject[int(index)]) for index in test_index),
            ],
            "window_construction_after_outer_split": True,
            "inference_aggregation": "mean continuous EC over independently inferred windows",
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "direction": "matrix[source, target] = official FSTA spatial_attention.T",
            "continuous_ec": True,
            "thresholding": False,
            "train_inference_peak_cuda_memory_bytes": train_peak,
            "test_inference_peak_cuda_memory_bytes": test_peak,
            "train_inference_seconds": train_inference_seconds,
            "test_inference_seconds": test_inference_seconds,
            "classification_metrics": row,
        }, fold_run_path)
        del model, train_matrices, test_matrices, train_features, test_features
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ordered_predictions = sorted(
        prediction_rows, key=lambda row: int(row["subject_id"])
    )
    write_csv(fold_rows, seed_dir / "classification_metrics.csv")
    write_csv(ordered_predictions, seed_dir / "subject_predictions.csv")
    np.savez_compressed(
        seed_dir / "ec_continuous_oof.npz",
        ec=out_of_fold_matrices,
        subject_ids=subject_ids,
        labels=labels,
        sites=groups.astype(str),
        roi_labels=np.asarray(roi_labels, dtype=str),
        original_lengths=original_lengths,
        window_counts=np.asarray(
            [len(starts) for starts in starts_by_subject], dtype=np.int16
        ),
    )
    print_fold_summary(seed, fold_rows)
    save_json({
        "seed": seed,
        "model": MODEL_NAME,
        "protocol": "within-network outer-fold training-subject-only unsupervised feature extraction",
        "zero_shot_simulation_transfer": False,
        "zero_shot_limitation": "FSTA complex Fourier weights are parameterized by nodes_num and time_num",
        "outer_split_validation": split_report,
        "window_size": TIMEPOINTS,
        "window_stride": WINDOW_STRIDE,
        "terminal_alignment": True,
        "full_sequence_coverage": True,
        "training_sampling": "one uniformly sampled window per outer-training subject per epoch",
        "preprocessing": "per-subject per-ROI z-score over the full sequence before windowing",
        "inference_aggregation": "mean continuous EC over independently inferred windows",
        "continuous_ec_file": "ec_continuous_oof.npz",
        "continuous_ec_semantics": "each subject matrix is inferred only by the model whose outer fold treats that subject as test",
        "classification": {
            "outer_folds": DEFAULT_CLASSIFIER_CONFIG.outer_folds,
            "inner_folds": DEFAULT_CLASSIFIER_CONFIG.inner_folds,
            "groups": "SITE_ID",
            "candidate_c": list(DEFAULT_CLASSIFIER_CONFIG.c_values),
            "probability_threshold": DEFAULT_CLASSIFIER_CONFIG.probability_threshold,
        },
    }, seed_dir / "run.json")
    return fold_rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=301)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--d-model", type=int, default=16)
    parser.add_argument("--d-inner-hid", type=int, default=64)
    parser.add_argument("--d-k", type=int, default=8)
    parser.add_argument("--d-v", type=int, default=8)
    parser.add_argument("--n-head", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--alpha-sp", type=float, default=0.8)
    parser.add_argument("--warmup-steps", type=int, default=4000)
    parser.add_argument("--lr-mul", type=float, default=1.2)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.98)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    positive = (
        args.epochs,
        args.batch_size,
        args.log_every,
        args.d_model,
        args.d_inner_hid,
        args.d_k,
        args.d_v,
        args.n_head,
        args.warmup_steps,
    )
    if min(positive) < 1:
        parser.error("epochs, batch/model dimensions, log-every, and warmup-steps must be positive")
    if not 0 <= args.dropout < 1:
        parser.error("dropout must be in [0, 1)")
    if args.alpha_sp < 0 or args.lr_mul <= 0:
        parser.error("alpha-sp must be nonnegative and lr-mul must be positive")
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
    data, starts_by_subject, roi_labels, original_lengths = load_abide_data(subjects)
    run_dir = args.output or OUTPUT_DIR / experiment_name(args)
    config_path = run_dir / "config.json"
    expected_config = {
        "model": MODEL_NAME,
        "seeds": args.seeds,
        "training": training_signature(args),
        "protocol": "five outer site-grouped folds; train FSTA without labels on outer training subjects only",
        "zero_shot_simulation_transfer": False,
        "zero_shot_limitation": "node-specific Fourier weights prevent unchanged small-network-to-AAL90 checkpoint transfer",
        "subject_count": len(subjects),
        "class_counts": dict(Counter(subject["diagnosis"] for subject in subjects)),
        "site_count": len({subject["site"] for subject in subjects}),
        "roi_count": ROI_COUNT,
        "feature_count": ROI_COUNT * (ROI_COUNT - 1),
        "continuous_ec": True,
        "windowing": {
            "window_size": TIMEPOINTS,
            "stride": WINDOW_STRIDE,
            "terminal_alignment": True,
            "full_sequence_coverage": True,
            "construction": "outer split first; training and test subject windows used separately",
            "training_sampling": "one uniformly sampled window per outer-training subject per epoch",
            "inference_aggregation": "mean continuous EC over independently inferred windows",
        },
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
            raise ValueError("Resume configuration differs from the existing FSTA-EC ABIDE-I run")
    else:
        save_json(expected_config, config_path)

    all_rows: list[dict] = []
    for seed in args.seeds:
        all_rows.extend(
            run_seed(
                seed,
                args,
                subjects,
                data,
                starts_by_subject,
                roi_labels,
                original_lengths,
                run_dir,
                device,
            )
        )
    write_csv(all_rows, run_dir / "all_seeds_classification_metrics.csv")
    summary_rows = []
    for seed in args.seeds:
        seed_rows = [row for row in all_rows if int(float(row["seed"])) == seed]
        summary = {"seed": seed}
        for metric in METRIC_ORDER:
            values = np.asarray([float(row[metric]) for row in seed_rows]) * 100
            summary[f"{metric}_mean_percent"] = float(values.mean())
            summary[f"{metric}_sd_percent"] = float(values.std(ddof=1))
        summary_rows.append(summary)
    write_csv(summary_rows, run_dir / "summary.csv")
    print(f"Results: {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
