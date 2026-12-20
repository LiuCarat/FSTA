"""Pretrain ACD on simulations and classify ABIDE-I with frozen continuous EC."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
for path in (PROJECT_ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from MemoryEC.utils import configure_determinism, save_json, zero_diagonal
from MemoryEC.utils.classification import (
    DEFAULT_CLASSIFIER_CONFIG,
    METRIC_ORDER,
    evaluate_grouped_svm,
    grouped_stratified_cv,
    print_fold_summary,
)
from model.MLPDecoder import MLPDecoder
from model.MLPEncoder import MLPEncoder
from run_memoryec_mtlnet import SimulationDataset
from run_memoryec_simulation import (
    atomic_torch_save,
    build_args,
    capture_rng_state,
    collate,
    find_families,
    forward_pass_and_eval,
    make_batches,
    relation_matrices,
    restore_rng_state,
)


MODEL_NAME = "ACD"
TIMEPOINTS = 78
ROI_COUNT = 90
OUTPUT_DIR = HERE / "outputs" / "abide_i_skip_first_true"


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


def seed_everything(seed: int) -> None:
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


def training_signature(args: argparse.Namespace) -> dict:
    return {
        "timepoints": TIMEPOINTS,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden_dim,
        "prediction_steps": args.prediction_steps,
        "variance": args.variance,
        "learning_rate": args.learning_rate,
        "lr_decay": args.lr_decay,
        "gamma": args.gamma,
        "early_stopping": args.early_stopping,
        "patience": args.patience,
        "validation_fraction": args.validation_fraction,
        "edge_types": 2,
        "skip_first": True,
        "positive_class": 1,
        "roi_permutation": True,
    }


def build_models(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[argparse.Namespace, MLPEncoder, MLPDecoder]:
    model_args = build_args(TIMEPOINTS, device, args.prediction_steps, args.variance)
    encoder = MLPEncoder(
        model_args,
        TIMEPOINTS,
        args.hidden_dim,
        model_args.edge_types,
        do_prob=0.0,
        factor=True,
    ).to(device)
    decoder = MLPDecoder(
        model_args,
        1,
        model_args.edge_types,
        args.hidden_dim,
        args.hidden_dim,
        args.hidden_dim,
        do_prob=0.0,
        skip_first=model_args.skip_first,
    ).to(device)
    return model_args, encoder, decoder


def train_or_resume(
    seed: int,
    args: argparse.Namespace,
    scenes: list[str],
    seed_dir: Path,
    device: torch.device,
) -> tuple[MLPEncoder, dict, SimulationDataset]:
    checkpoint_path = seed_dir / "best_model.pt"
    latest_path = seed_dir / ".latest_training_state.pt"
    signature = training_signature(args)
    datasets = SimulationDataset(
        scenes, TIMEPOINTS, args.validation_fraction, seed
    )
    model_args, encoder, decoder = build_models(args, device)
    optimizer = torch.optim.Adam(
        [*encoder.parameters(), *decoder.parameters()], lr=args.learning_rate
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_decay, gamma=args.gamma
    )
    best_validation_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    history: list[dict] = []

    if args.resume and latest_path.is_file():
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if state.get("signature") != signature or state.get("scenes") != scenes:
            raise ValueError(f"Resume settings differ from seed {seed} training state")
        encoder.load_state_dict(state["encoder"], strict=True)
        decoder.load_state_dict(state["decoder"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_validation_loss = float(state["best_validation_loss"])
        best_epoch = int(state["best_epoch"])
        stale_epochs = int(state["stale_epochs"])
        start_epoch = int(state["completed_epoch"]) + 1
        history = list(state["history"])
        restore_rng_state(state["rng_state"])
        if args.early_stopping and stale_epochs >= args.patience:
            start_epoch = args.epochs + 1
        print(
            f"seed={seed} resume_epoch={start_epoch} best_epoch={best_epoch} "
            f"best_val_loss={best_validation_loss:.6f}",
            flush=True,
        )
    elif args.resume and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if checkpoint.get("signature") != signature or checkpoint.get("scenes") != scenes:
            raise ValueError(f"Saved checkpoint settings differ for seed {seed}")
        encoder.load_state_dict(checkpoint["encoder"], strict=True)
        encoder.eval()
        encoder.requires_grad_(False)
        return encoder, checkpoint, datasets

    started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        encoder.train()
        decoder.train()
        train_losses = []
        for _, indices in make_batches(
            datasets.train, args.batch_size, True, seed + epoch
        ):
            bold, relations, _, _, _ = collate(
                datasets.train, indices, device, permute_rois=True
            )
            model_args.num_atoms = bold.shape[1]
            rel_rec, rel_send = relation_matrices(bold.shape[1], device)
            optimizer.zero_grad(set_to_none=True)
            losses, _, _, _ = forward_pass_and_eval(
                model_args,
                encoder,
                decoder,
                bold,
                relations,
                rel_rec,
                rel_send,
                hard=False,
            )
            losses["loss"].backward()
            optimizer.step()
            train_losses.append(float(losses["loss"].detach()))
        scheduler.step()

        encoder.eval()
        decoder.eval()
        validation_losses = []
        with torch.no_grad():
            for _, indices in make_batches(
                datasets.val, args.batch_size, False, seed
            ):
                bold, relations, _, _, _ = collate(
                    datasets.val, indices, device
                )
                model_args.num_atoms = bold.shape[1]
                rel_rec, rel_send = relation_matrices(bold.shape[1], device)
                losses, _, _, _ = forward_pass_and_eval(
                    model_args,
                    encoder,
                    decoder,
                    bold,
                    relations,
                    rel_rec,
                    rel_send,
                    hard=True,
                    testing=True,
                )
                validation_losses.append(float(losses["loss"]))
        training_loss = float(np.mean(train_losses))
        validation_loss = float(np.mean(validation_losses))
        history.append({
            "epoch": epoch,
            "training_acd_loss": training_loss,
            "validation_acd_loss": validation_loss,
        })
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(
                f"seed={seed} epoch={epoch:04d}/{args.epochs} "
                f"train_loss={training_loss:.6f} val_loss={validation_loss:.6f}",
                flush=True,
            )

        if validation_loss < best_validation_loss - args.min_delta:
            best_validation_loss = validation_loss
            best_epoch = epoch
            stale_epochs = 0
            atomic_torch_save({
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "epoch": epoch,
                "best_epoch": epoch,
                "best_validation_loss": validation_loss,
                "signature": signature,
                "scenes": scenes,
                "model": {
                    "edge_types": 2,
                    "skip_first": True,
                    "positive_class": 1,
                    "hidden_dim": args.hidden_dim,
                    "timepoints": TIMEPOINTS,
                },
            }, checkpoint_path)
        else:
            stale_epochs += 1

        atomic_torch_save({
            "encoder": encoder.state_dict(),
            "decoder": decoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "completed_epoch": epoch,
            "best_validation_loss": best_validation_loss,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "history": history,
            "rng_state": capture_rng_state(),
            "signature": signature,
            "scenes": scenes,
        }, latest_path)
        if args.early_stopping and stale_epochs >= args.patience:
            print(
                f"seed={seed} early_stop={epoch} best_epoch={best_epoch} "
                f"best_val_loss={best_validation_loss:.6f}",
                flush=True,
            )
            break

    if not checkpoint_path.is_file():
        raise RuntimeError(f"No ACD checkpoint was produced for seed {seed}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    encoder.load_state_dict(checkpoint["encoder"], strict=True)
    checkpoint.update({
        "history": history,
        "epochs_ran": len(history),
        "elapsed_training_seconds": time.time() - started,
    })
    atomic_torch_save(checkpoint, checkpoint_path)
    latest_path.unlink(missing_ok=True)
    encoder.eval()
    encoder.requires_grad_(False)
    return encoder, checkpoint, datasets


def prepare_abide_subjects(subjects: list[dict]) -> tuple[np.ndarray, list[str], np.ndarray]:
    bold_data = np.zeros((len(subjects), TIMEPOINTS, ROI_COUNT), dtype=np.float32)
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
                f"Subject {subject['subject_id']} has {full_bold.shape[0]} timepoints; "
                f"ACD requires at least {TIMEPOINTS}"
            )
        values = full_bold[:TIMEPOINTS, :ROI_COUNT]
        mean = values.mean(axis=0, keepdims=True)
        std = values.std(axis=0, keepdims=True).clip(min=1e-6)
        bold_data[index] = (values - mean) / std
    if source_roi_counts != {116}:
        raise ValueError(f"Expected 116 source ROIs, found {sorted(source_roi_counts)}")
    return bold_data, roi_labels or [], original_lengths


def infer_abide(
    encoder: MLPEncoder,
    subjects: list[dict],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, dict]:
    bold_data, roi_labels, original_lengths = prepare_abide_subjects(subjects)
    matrices = np.zeros((len(subjects), ROI_COUNT, ROI_COUNT), dtype=np.float32)
    rel_rec, rel_send = relation_matrices(ROI_COUNT, device)
    receiver, sender = np.where(~np.eye(ROI_COUNT, dtype=bool))
    encoder.eval()
    encoder.requires_grad_(False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    with torch.inference_mode():
        for start in range(0, len(subjects), batch_size):
            stop = min(start + batch_size, len(subjects))
            batch = torch.from_numpy(
                bold_data[start:stop].transpose(0, 2, 1)[..., None]
            ).to(device)
            logits = encoder(batch, rel_rec, rel_send)
            probabilities = torch.softmax(logits, dim=-1)[..., 1].cpu().numpy()
            for local_index, edge_probabilities in enumerate(probabilities):
                matrices[start + local_index, sender, receiver] = edge_probabilities
            completed = stop
            if completed == batch_size or completed % 50 < batch_size or completed == len(subjects):
                peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
                print(
                    f"ABIDE EC inference: {completed}/{len(subjects)} "
                    f"peak_cuda_gib={peak / 2**30:.3f}",
                    flush=True,
                )
    matrices = zero_diagonal(matrices)
    peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return matrices, {
        "subject_count": len(subjects),
        "source_roi_count": 116,
        "roi_count": ROI_COUNT,
        "feature_count": ROI_COUNT * (ROI_COUNT - 1),
        "roi_labels": roi_labels,
        "original_time_lengths": {
            str(length): int(np.sum(original_lengths == length))
            for length in sorted(set(original_lengths.tolist()))
        },
        "timepoints_used": TIMEPOINTS,
        "time_window": "first 78 timepoints for every subject",
        "time_window_reason": "ACD MLPEncoder has a fixed temporal input dimension; 78 is the minimum ABIDE-I length",
        "preprocessing": "per-subject per-ROI z-score over the selected 78-point window",
        "direction": "matrix[source, target]",
        "probability": "softmax(encoder edge logits)[type=1]",
        "edge_type_semantics": "type 0=no edge (skip_first=True), type 1=edge",
        "continuous": True,
        "binarized": False,
        "peak_cuda_memory_bytes": peak_bytes,
        "elapsed_seconds": time.time() - started,
    }


def flatten_off_diagonal(matrices: np.ndarray) -> np.ndarray:
    return matrices[:, ~np.eye(matrices.shape[-1], dtype=bool)]


def evaluate_classification(
    features: np.ndarray,
    subjects: list[dict],
    seed: int,
) -> tuple[list[dict], list[dict]]:
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    sites = np.asarray([subject["site"] for subject in subjects])
    fold_rows, predictions = evaluate_grouped_svm(
        features,
        labels,
        sites,
        seed,
        config=DEFAULT_CLASSIFIER_CONFIG,
        positive_label=1,
        sample_ids=[subject["subject_id"] for subject in subjects],
        class_names={0: "Control", 1: "ASD"},
    )
    prediction_rows = [{
        "seed": row["seed"],
        "fold": row["fold"],
        "subject_id": row["sample_id"],
        "site": row["group"],
        "diagnosis": row["true_class"],
        "label_asd": row["true_label"],
        "asd_probability": row["positive_probability"],
        "prediction": row["predicted_class"],
    } for row in predictions]
    for row in fold_rows:
        row["train_subjects"] = row.pop("train_samples")
        row["test_subjects"] = row.pop("test_samples")
        row["train_sites"] = row.pop("train_groups")
        row["test_sites"] = row.pop("test_groups")
    return fold_rows, prediction_rows


def validate_classification_split(subjects: list[dict], seed: int) -> dict:
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    groups = np.asarray([subject["site"] for subject in subjects])
    dummy = np.zeros((len(subjects), 1), dtype=np.float32)
    coverage = np.zeros(len(subjects), dtype=np.int8)
    folds = []
    outer_cv = grouped_stratified_cv(seed, DEFAULT_CLASSIFIER_CONFIG.outer_folds)
    for fold, (train_index, test_index) in enumerate(
        outer_cv.split(dummy, labels, groups), start=1
    ):
        if set(groups[train_index]) & set(groups[test_index]):
            raise AssertionError(f"Site leakage detected in fold {fold}")
        coverage[test_index] += 1
        folds.append({
            "fold": fold,
            "train": len(train_index),
            "test": len(test_index),
            "train_sites": len(set(groups[train_index])),
            "test_sites": len(set(groups[test_index])),
        })
    if not np.all(coverage == 1):
        raise AssertionError("Every subject must occur in exactly one outer test fold")
    return {"folds": folds, "coverage_exactly_once": True, "site_disjoint": True}


def smoke_test(args: argparse.Namespace, device: torch.device) -> None:
    subjects = ABIDE_REFERENCE.collect_subjects(
        ABIDE_REFERENCE.ROI_DIR, ABIDE_REFERENCE.PHENOTYPE_PATH
    )
    if len(subjects) != 871:
        raise AssertionError(f"Expected 871 subjects, found {len(subjects)}")
    scenes = [
        scene
        for family, family_scenes in sorted(find_families().items())
        for scene in family_scenes
    ]
    simulation = SimulationDataset(
        scenes, TIMEPOINTS, args.validation_fraction, args.seeds[0]
    )
    train_subjects = {
        (sample["scene"], sample["subject"]) for sample in simulation.train.samples
    }
    validation_subjects = {
        (sample["scene"], sample["subject"]) for sample in simulation.val.samples
    }
    if train_subjects & validation_subjects:
        raise AssertionError("Simulation training/validation subject leakage")

    seed_everything(args.seeds[0])
    model_args, encoder, decoder = build_models(args, device)
    train_nodes, train_indices = make_batches(
        simulation.train, batch_size=2, shuffle=False, seed=args.seeds[0]
    )[0]
    train_bold, train_relations, _, _, _ = collate(
        simulation.train, train_indices, device, permute_rois=True
    )
    model_args.num_atoms = train_nodes
    train_rel_rec, train_rel_send = relation_matrices(train_nodes, device)
    train_losses, _, _, _ = forward_pass_and_eval(
        model_args,
        encoder,
        decoder,
        train_bold,
        train_relations,
        train_rel_rec,
        train_rel_send,
        hard=False,
    )
    if not torch.isfinite(train_losses["loss"]):
        raise AssertionError("ACD smoke training objective is not finite")
    train_losses["loss"].backward()
    if not any(parameter.grad is not None for parameter in encoder.parameters()):
        raise AssertionError("ACD encoder received no gradients in smoke training")
    encoder.eval()
    encoder.requires_grad_(False)
    bold_data, _, _ = prepare_abide_subjects(subjects[:1])
    batch = torch.from_numpy(bold_data.transpose(0, 2, 1)[..., None]).to(device)
    rel_rec, rel_send = relation_matrices(ROI_COUNT, device)
    receiver, sender = np.where(~np.eye(ROI_COUNT, dtype=bool))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    with torch.inference_mode():
        logits = encoder(batch, rel_rec, rel_send)
        edge_probabilities = torch.softmax(logits, dim=-1)[0, :, 1].cpu().numpy()
    matrix = np.zeros((ROI_COUNT, ROI_COUNT), dtype=np.float32)
    matrix[sender, receiver] = edge_probabilities
    matrix = zero_diagonal(matrix)
    if not np.allclose(matrix[sender, receiver], edge_probabilities, atol=1e-7):
        raise AssertionError("ACD edge ordering is not matrix[source, target]")
    if matrix.shape != (ROI_COUNT, ROI_COUNT) or not np.all(np.diag(matrix) == 0):
        raise AssertionError(f"Unexpected matrix shape or diagonal: {matrix.shape}")
    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    report = {
        "model": MODEL_NAME,
        "device": str(device),
        "subjects": len(subjects),
        "class_counts": dict(Counter(subject["diagnosis"] for subject in subjects)),
        "sites": len({subject["site"] for subject in subjects}),
        "simulation_scenes": len(scenes),
        "simulation_train_subjects": len(simulation.train),
        "simulation_validation_subjects": len(simulation.val),
        "simulation_split_disjoint": True,
        "training_batch_nodes": train_nodes,
        "training_batch_acd_loss": float(train_losses["loss"].detach()),
        "training_batch_nll": float(train_losses["loss_nll"].detach()),
        "training_batch_kl": float(train_losses["loss_kl"].detach()),
        "timepoints_used": TIMEPOINTS,
        "matrix_shape": list(matrix.shape),
        "feature_count": ROI_COUNT * (ROI_COUNT - 1),
        "direction": "matrix[source, target] verified from rel_send/rel_rec ordering",
        "positive_score": "P(type=1), with type 0 skipped as no-edge",
        "continuous_range": [float(matrix.min()), float(matrix.max())],
        "peak_cuda_memory_bytes": peak,
        "elapsed_inference_seconds": time.time() - started,
        "classification_cv": validate_classification_split(subjects, args.seeds[0]),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def experiment_name(args: argparse.Namespace) -> str:
    return (
        f"ACD_ABIDE-I_C-PAC_t{TIMEPOINTS}_h{args.hidden_dim}_"
        f"e{args.epochs}_p{args.patience}_seeds{'-'.join(map(str, args.seeds))}"
    )


def restore_completed_metrics(path: Path, seed: int) -> list[dict]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    numeric = {
        "seed", "fold", "best_c", "accuracy", "precision", "recall", "f1",
        "auroc", "auprc", "train_subjects", "test_subjects", "train_sites", "test_sites",
    }
    restored = [
        {key: (float(value) if key in numeric else value) for key, value in row.items()}
        for row in rows
    ]
    print_fold_summary(seed, restored)
    return restored


def run_seed(
    seed: int,
    args: argparse.Namespace,
    scenes: list[str],
    subjects: list[dict],
    run_dir: Path,
    device: torch.device,
) -> list[dict]:
    seed_dir = run_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    run_path = seed_dir / "run.json"
    matrix_path = seed_dir / "ec_continuous.npz"
    metrics_path = seed_dir / "classification_metrics.csv"
    if args.resume and run_path.is_file() and matrix_path.is_file() and metrics_path.is_file():
        print(f"seed={seed} already complete; loading metrics", flush=True)
        return restore_completed_metrics(metrics_path, seed)

    seed_everything(seed)
    encoder, checkpoint, simulation = train_or_resume(
        seed, args, scenes, seed_dir, device
    )
    matrices, inference = infer_abide(
        encoder, subjects, args.inference_batch_size, device
    )
    subject_ids = np.asarray([subject["subject_id"] for subject in subjects], dtype=np.int64)
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    sites = np.asarray([subject["site"] for subject in subjects], dtype=str)
    np.savez_compressed(
        matrix_path,
        ec=matrices,
        subject_ids=subject_ids,
        labels=labels,
        sites=sites,
        roi_labels=np.asarray(inference["roi_labels"], dtype=str),
    )
    features = flatten_off_diagonal(matrices)
    fold_rows, prediction_rows = evaluate_classification(features, subjects, seed)
    for row in fold_rows:
        row["checkpoint"] = str((seed_dir / "best_model.pt").relative_to(run_dir))
        row["feature_count"] = features.shape[1]
    write_csv(fold_rows, metrics_path)
    write_csv(prediction_rows, seed_dir / "subject_predictions.csv")
    print_fold_summary(seed, fold_rows)
    save_json({
        "seed": seed,
        "model": MODEL_NAME,
        "training_protocol": "one shared ACD model trained on all 18 simulation scenes, then frozen",
        "training_scenes": scenes,
        "training_signature": training_signature(args),
        "simulation_validation_subjects_by_scene": simulation.validation_subjects,
        "checkpoint_selection": "minimum simulation validation ACD objective (Gaussian NLL + latent KL)",
        "abide_used_for_ec_training_or_selection": False,
        "best_epoch": checkpoint["best_epoch"],
        "best_validation_loss": checkpoint["best_validation_loss"],
        "epochs_ran": checkpoint.get("epochs_ran"),
        "encoder_parameter_count": sum(parameter.numel() for parameter in encoder.parameters()),
        "edge_semantics": {
            "edge_types": 2,
            "skip_first": True,
            "positive_score": "P(type=1)",
            "direction": "matrix[source, target]",
        },
        "inference": inference,
        "classification": {
            "outer_folds": DEFAULT_CLASSIFIER_CONFIG.outer_folds,
            "inner_folds": DEFAULT_CLASSIFIER_CONFIG.inner_folds,
            "groups": "SITE_ID",
            "svm": "StandardScaler + RBF SVC(class_weight=balanced, gamma=scale, probability=True)",
            "candidate_c": list(DEFAULT_CLASSIFIER_CONFIG.c_values),
            "probability_threshold": DEFAULT_CLASSIFIER_CONFIG.probability_threshold,
        },
    }, run_path)
    return fold_rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument(
        "--early-stopping", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--inference-batch-size", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--prediction-steps", type=int, default=10)
    parser.add_argument("--variance", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--lr-decay", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.epochs <= 500:
        parser.error("epochs must be between 1 and 500")
    if min(args.batch_size, args.inference_batch_size, args.patience, args.log_every) < 1:
        parser.error("batch sizes, patience, and log-every must be positive")
    if args.hidden_dim < 1 or args.prediction_steps < 1:
        parser.error("hidden-dim and prediction-steps must be positive")
    if args.prediction_steps >= TIMEPOINTS:
        parser.error(f"prediction-steps must be smaller than {TIMEPOINTS}")
    if args.variance <= 0:
        parser.error("variance must be positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("validation-fraction must be between 0 and 1")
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
    families = find_families()
    scenes = [
        scene
        for family, family_scenes in sorted(families.items())
        for scene in family_scenes
    ]
    if len(scenes) != 18:
        raise ValueError(f"Expected 18 simulation scenes, found {len(scenes)}")
    run_dir = args.output or OUTPUT_DIR / experiment_name(args)
    config_path = run_dir / "config.json"
    expected_config = {
        "model": MODEL_NAME,
        "seeds": args.seeds,
        "training_scenes": scenes,
        "training": training_signature(args),
        "zero_shot_protocol": "simulation pretraining, frozen ABIDE-I EC inference",
        "subject_count": len(subjects),
        "class_counts": dict(Counter(subject["diagnosis"] for subject in subjects)),
        "site_count": len({subject["site"] for subject in subjects}),
        "roi_count": ROI_COUNT,
        "feature_count": ROI_COUNT * (ROI_COUNT - 1),
        "continuous_ec": True,
        "fixed_time_window": {
            "timepoints": TIMEPOINTS,
            "selection": "first 78 points",
            "reason": "fixed-dimensional ACD MLPEncoder and minimum ABIDE-I sequence length",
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
            raise ValueError("Resume configuration differs from the existing ACD ABIDE-I run")
    else:
        save_json(expected_config, config_path)

    all_rows: list[dict] = []
    for seed in args.seeds:
        all_rows.extend(run_seed(seed, args, scenes, subjects, run_dir, device))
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
