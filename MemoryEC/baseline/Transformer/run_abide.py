"""Zero-shot Transformer EC transfer from simulations to ABIDE-I classification."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MemoryEC.baseline.Transformer.model import TransformerRelationModel
from MemoryEC.data.simulation.loader import make_dataloader
from MemoryEC.pretrain import all_simulation_scenes
from MemoryEC.train import resolve_device
from MemoryEC.utils import (
    configure_determinism,
    masked_bce_loss,
    save_json,
    set_seed,
    zero_diagonal,
)
from MemoryEC.utils.augmentation import build_temporal_smoothing
from MemoryEC.utils.classification import (
    DEFAULT_CLASSIFIER_CONFIG,
    METRIC_ORDER,
    evaluate_grouped_svm,
    grouped_stratified_cv,
    print_fold_summary,
)


MODEL_NAME = "Transformer"
ROI_COUNT = 90
DEFAULT_OUTPUT = HERE / "outputs" / "abide_i"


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


def capture_rng_state(smoothing=None) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if smoothing is not None:
        state["smoothing"] = smoothing.generator.get_state()
    return state


def restore_rng_state(state: dict, smoothing=None) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    if smoothing is not None and "smoothing" in state:
        smoothing.generator.set_state(state["smoothing"])


def configure_exact_attention(device: torch.device) -> dict:
    configuration = {
        "implementation": "torch.nn.MultiheadAttention with need_weights=False",
        "attention_scope": "all ordered non-diagonal node-pair tokens",
        "approximate": False,
    }
    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        configuration["cuda_sdpa_backends_enabled"] = ["flash", "memory_efficient", "math"]
    return configuration


def training_signature(args: argparse.Namespace) -> dict:
    return {
        "hidden_dim": args.hidden_dim,
        "attention_heads": args.attention_heads,
        "transformer_dim": args.transformer_dim,
        "feedforward_dim": args.feedforward_dim,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "weight_decay": args.weight_decay,
        "use_temporal_smoothing": args.use_temporal_smoothing,
        "smoothing_prob": args.smoothing_prob,
        "smoothing_min": args.smoothing_min,
        "smoothing_max": args.smoothing_max,
        "roi_permutation": True,
    }


def model_from_args(args: argparse.Namespace, device: torch.device) -> TransformerRelationModel:
    return TransformerRelationModel(
        hidden_dim=args.hidden_dim,
        attention_heads=args.attention_heads,
        dropout=args.dropout,
        transformer_dim=args.transformer_dim,
        feedforward_dim=args.feedforward_dim,
    ).to(device)


def train_epoch(
    model: TransformerRelationModel,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    smoothing,
) -> tuple[float, dict]:
    model.train()
    total_loss = 0.0
    total_edges = 0
    total_relation_loss = 0.0
    total_pairs = 0
    total_edge_loss = 0.0
    for batch in loader:
        bold = batch["bold"].to(device)
        adjacency = batch["adj"].to(device)
        if smoothing is not None:
            bold = smoothing(bold)
        logits = model(bold)
        nodes = adjacency.shape[-1]
        edge_loss = masked_bce_loss(logits, adjacency)
        source, target = torch.triu_indices(nodes, nodes, offset=1, device=device)
        forward_logits = logits[:, source, target]
        reverse_logits = logits[:, target, source]
        relation_log_probs = torch.stack(
            (
                F.logsigmoid(-forward_logits) + F.logsigmoid(-reverse_logits),
                F.logsigmoid(forward_logits) + F.logsigmoid(-reverse_logits),
                F.logsigmoid(-forward_logits) + F.logsigmoid(reverse_logits),
                F.logsigmoid(forward_logits) + F.logsigmoid(reverse_logits),
            ),
            dim=-1,
        )
        relation_targets = (
            adjacency[:, source, target] + 2 * adjacency[:, target, source]
        ).long()
        relation_loss = F.nll_loss(
            relation_log_probs.reshape(-1, 4), relation_targets.reshape(-1)
        )
        loss = relation_loss + edge_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        edge_count = bold.shape[0] * nodes * (nodes - 1)
        pair_count = bold.shape[0] * source.numel()
        total_loss += float(loss.detach()) * edge_count
        total_edge_loss += float(edge_loss.detach()) * edge_count
        total_relation_loss += float(relation_loss.detach()) * pair_count
        total_edges += edge_count
        total_pairs += pair_count
    return total_loss / total_edges, {
        "edge_bce": total_edge_loss / total_edges,
        "relation_nll": total_relation_loss / total_pairs,
    }


def train_or_resume(
    seed: int,
    args: argparse.Namespace,
    scenes: list[str],
    seed_dir: Path,
    device: torch.device,
) -> tuple[TransformerRelationModel, dict]:
    best_path = seed_dir / "best_model.pt"
    latest_path = seed_dir / ".latest_training.pt"
    signature = training_signature(args)
    model = model_from_args(args, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loader = make_dataloader(
        "train",
        batch_size=args.batch_size,
        seed=seed,
        permute_rois=True,
        balanced=False,
        scenes=scenes,
    )
    smoothing = build_temporal_smoothing(args, seed, device)
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    history: list[dict] = []

    if args.resume and latest_path.is_file():
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if state.get("signature") != signature or state.get("scenes") != scenes:
            raise ValueError(f"Resume configuration differs for seed {seed}")
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        best_loss = float(state["best_loss"])
        best_epoch = int(state["best_epoch"])
        stale_epochs = int(state["stale_epochs"])
        start_epoch = int(state["completed_epoch"]) + 1
        history = list(state["history"])
        restore_rng_state(state["rng_state"], smoothing)
        print(
            f"seed={seed} resume_epoch={start_epoch} best_epoch={best_epoch} "
            f"best_loss={best_loss:.6f}",
            flush=True,
        )
    elif args.resume and best_path.is_file():
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        if checkpoint.get("signature") != signature or checkpoint.get("scenes") != scenes:
            raise ValueError(f"Saved checkpoint configuration differs for seed {seed}")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        return model, checkpoint

    started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        if hasattr(loader.batch_sampler, "set_epoch"):
            loader.batch_sampler.set_epoch(epoch)
        train_loss, metrics = train_epoch(model, loader, device, optimizer, smoothing)
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics})
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(
                f"seed={seed} epoch={epoch:04d}/{args.epochs} "
                f"train_loss={train_loss:.6f} edge_bce={metrics['edge_bce']:.6f} "
                f"relation_nll={metrics['relation_nll']:.6f}",
                flush=True,
            )
        if train_loss < best_loss - args.min_delta:
            best_loss = train_loss
            best_epoch = epoch
            stale_epochs = 0
            atomic_torch_save({
                "model_state": model.state_dict(),
                "model_config": model.config(),
                "epoch": epoch,
                "train_loss": train_loss,
                "seed": seed,
                "signature": signature,
                "scenes": scenes,
            }, best_path)
        else:
            stale_epochs += 1
        atomic_torch_save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "completed_epoch": epoch,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "history": history,
            "rng_state": capture_rng_state(smoothing),
            "signature": signature,
            "scenes": scenes,
        }, latest_path)
        if stale_epochs >= args.patience:
            print(
                f"seed={seed} early_stop={epoch} best_epoch={best_epoch} "
                f"best_loss={best_loss:.6f}",
                flush=True,
            )
            break

    if not best_path.is_file():
        raise RuntimeError(f"No Transformer checkpoint was produced for seed {seed}")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    checkpoint.update({
        "history": history,
        "best_epoch": best_epoch,
        "best_training_loss": best_loss,
        "epochs_ran": len(history),
        "elapsed_training_seconds": time.time() - started,
    })
    atomic_torch_save(checkpoint, best_path)
    latest_path.unlink(missing_ok=True)
    return model, checkpoint


def collect_subject_data(subjects: list[dict]) -> tuple[list[np.ndarray], list[str], dict[int, list[int]]]:
    bold_data: list[np.ndarray] = []
    roi_labels: list[str] | None = None
    source_roi_counts = set()
    by_length: dict[int, list[int]] = defaultdict(list)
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
        if full_bold.shape[1] < ROI_COUNT:
            raise ValueError(f"Expected at least {ROI_COUNT} ROI columns in {subject['path']}")
        bold = full_bold[:, :ROI_COUNT].astype(np.float32, copy=False)
        bold_data.append(bold)
        by_length[bold.shape[0]].append(index)
    if len(source_roi_counts) != 1:
        raise ValueError(f"Inconsistent source ROI counts: {sorted(source_roi_counts)}")
    return bold_data, roi_labels or [], by_length


def infer_abide(
    model: TransformerRelationModel,
    subjects: list[dict],
    device: torch.device,
    batch_size: int,
    attention_configuration: dict,
) -> tuple[np.ndarray, dict]:
    attention_configuration.update(configure_exact_attention(device))
    bold_data, roi_labels, by_length = collect_subject_data(subjects)
    matrices = np.zeros((len(subjects), ROI_COUNT, ROI_COUNT), dtype=np.float32)
    model.eval()
    model.requires_grad_(False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    completed = 0
    started = time.time()
    with torch.inference_mode():
        for length, indices in sorted(by_length.items()):
            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                batch = torch.from_numpy(
                    np.stack([bold_data[index] for index in batch_indices])
                ).to(device)
                probabilities = zero_diagonal(model(batch).sigmoid().cpu().numpy())
                matrices[np.asarray(batch_indices)] = probabilities
                completed += len(batch_indices)
                if completed == len(batch_indices) or completed % 25 < len(batch_indices) or completed == len(subjects):
                    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
                    print(
                        f"ABIDE EC inference: {completed}/{len(subjects)} timepoints={length} "
                        f"peak_cuda_gib={peak / 2**30:.3f}",
                        flush=True,
                    )
    peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return matrices, {
        "subject_count": len(subjects),
        "roi_count": ROI_COUNT,
        "ordered_pair_tokens_per_subject": ROI_COUNT * (ROI_COUNT - 1),
        "feature_count": ROI_COUNT * (ROI_COUNT - 1),
        "roi_labels": roi_labels,
        "time_lengths": {str(key): len(value) for key, value in sorted(by_length.items())},
        "continuous": True,
        "binarized": False,
        "diagonal_excluded_from_features": True,
        "direction": "matrix[source, target]",
        "attention": attention_configuration,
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


def validate_cv(subjects: list[dict], seed: int) -> dict:
    labels = np.asarray([subject["label"] for subject in subjects], dtype=np.int8)
    groups = np.asarray([subject["site"] for subject in subjects])
    dummy = np.zeros((len(subjects), 1), dtype=np.float32)
    coverage = np.zeros(len(subjects), dtype=np.int8)
    fold_sizes = []
    for fold, (train_index, test_index) in enumerate(
        grouped_stratified_cv(seed, DEFAULT_CLASSIFIER_CONFIG.outer_folds).split(
            dummy, labels, groups
        ),
        start=1,
    ):
        if set(groups[train_index]) & set(groups[test_index]):
            raise AssertionError(f"Site leakage detected in outer fold {fold}")
        coverage[test_index] += 1
        fold_sizes.append({
            "fold": fold,
            "train": len(train_index),
            "test": len(test_index),
            "train_sites": len(set(groups[train_index])),
            "test_sites": len(set(groups[test_index])),
        })
    if not np.all(coverage == 1):
        raise AssertionError("Outer CV does not cover every subject exactly once")
    return {"folds": fold_sizes, "coverage_exactly_once": True, "site_disjoint": True}


def smoke_test(args: argparse.Namespace, device: torch.device) -> None:
    subjects = ABIDE_REFERENCE.collect_subjects(
        ABIDE_REFERENCE.ROI_DIR, ABIDE_REFERENCE.PHENOTYPE_PATH
    )
    if len(subjects) != 871:
        raise AssertionError(f"Expected 871 ABIDE-I subjects, found {len(subjects)}")
    set_seed(args.seeds[0])
    attention = configure_exact_attention(device)
    model = model_from_args(args, device)
    sample = torch.from_numpy(
        ABIDE_REFERENCE.load_bold(subjects[0]["path"])[:, :ROI_COUNT][None].astype(np.float32)
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    with torch.inference_mode():
        logits, auxiliary = model(sample, return_aux=True)
        matrix = zero_diagonal(logits.sigmoid().cpu().numpy())[0]
        pair_probabilities = logits.sigmoid()[
            0, auxiliary["source"], auxiliary["target"]
        ].cpu().numpy()
        source = auxiliary["source"].cpu().numpy()
        target = auxiliary["target"].cpu().numpy()
    if not np.allclose(matrix[source, target], pair_probabilities, atol=1e-6):
        raise AssertionError("Ordered-pair probability mapping is not matrix[source, target]")
    if matrix.shape != (ROI_COUNT, ROI_COUNT) or not np.all(np.diag(matrix) == 0):
        raise AssertionError(f"Unexpected EC shape/diagonal: {matrix.shape}")
    cv = validate_cv(subjects, args.seeds[0])
    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    report = {
        "model": MODEL_NAME,
        "device": str(device),
        "subjects": len(subjects),
        "class_counts": dict(Counter(subject["diagnosis"] for subject in subjects)),
        "sites": len({subject["site"] for subject in subjects}),
        "matrix_shape": list(matrix.shape),
        "ordered_pair_tokens": len(source),
        "feature_count": int((~np.eye(ROI_COUNT, dtype=bool)).sum()),
        "direction": "matrix[source, target] verified against ordered-pair indices",
        "continuous_range": [float(matrix.min()), float(matrix.max())],
        "attention": attention,
        "peak_cuda_memory_bytes": peak,
        "elapsed_inference_seconds": time.time() - started,
        "classification_cv": cv,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def experiment_name(args: argparse.Namespace) -> str:
    smoothing = "smooth" if args.use_temporal_smoothing else "nosmooth"
    return (
        f"Transformer_ABIDE-I_C-PAC_h{args.hidden_dim}_e{args.epochs}_"
        f"p{args.patience}_{smoothing}_seeds{'-'.join(map(str, args.seeds))}"
    )


def run_seed(
    seed: int,
    args: argparse.Namespace,
    scenes: list[str],
    subjects: list[dict],
    run_dir: Path,
    device: torch.device,
    attention_configuration: dict,
) -> list[dict]:
    seed_dir = run_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    run_path = seed_dir / "run.json"
    matrix_path = seed_dir / "ec_continuous.npz"
    metrics_path = seed_dir / "classification_metrics.csv"
    if args.resume and run_path.is_file() and matrix_path.is_file() and metrics_path.is_file():
        rows = list(csv.DictReader(metrics_path.open(encoding="utf-8")))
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

    set_seed(seed)
    model, checkpoint = train_or_resume(seed, args, scenes, seed_dir, device)
    matrices, inference = infer_abide(
        model,
        subjects,
        device,
        args.inference_batch_size,
        attention_configuration,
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
        "training_scenes": scenes,
        "training_signature": training_signature(args),
        "checkpoint_selection": "minimum simulation training relation NLL plus off-diagonal BCE",
        "abide_used_for_ec_training_or_selection": False,
        "best_epoch": checkpoint["best_epoch"],
        "best_training_loss": checkpoint["best_training_loss"],
        "epochs_ran": checkpoint["epochs_ran"],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "model_config": model.config(),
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
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--attention-heads", type=int, default=2)
    parser.add_argument("--transformer-dim", type=int)
    parser.add_argument("--feedforward-dim", type=int)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--inference-batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--use-temporal-smoothing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoothing-prob", type=float, default=0.4)
    parser.add_argument("--smoothing-min", type=float, default=0.15)
    parser.add_argument("--smoothing-max", type=float, default=0.35)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    if args.hidden_dim < 1 or args.attention_heads < 1:
        parser.error("hidden-dim and attention-heads must be positive")
    if args.transformer_dim is not None and (
        args.transformer_dim < 1 or args.transformer_dim % args.attention_heads
    ):
        parser.error("transformer-dim must be positive and divisible by attention-heads")
    if args.feedforward_dim is not None and args.feedforward_dim < 1:
        parser.error("feedforward-dim must be positive")
    if min(args.batch_size, args.inference_batch_size, args.epochs, args.patience, args.log_every) < 1:
        parser.error("batch sizes, epochs, patience, and log-every must be positive")
    if not 0 <= args.smoothing_prob <= 1:
        parser.error("smoothing-prob must be in [0, 1]")
    if not 0 <= args.smoothing_min <= args.smoothing_max < 0.5:
        parser.error("smoothing strengths must satisfy 0 <= min <= max < 0.5")
    return args


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    configure_determinism()
    device = resolve_device(args.device)
    attention_configuration = configure_exact_attention(device)
    if args.smoke_test:
        smoke_test(args, device)
        return
    subjects = ABIDE_REFERENCE.collect_subjects(
        ABIDE_REFERENCE.ROI_DIR, ABIDE_REFERENCE.PHENOTYPE_PATH
    )
    if len(subjects) != 871:
        raise ValueError(f"Expected 871 ABIDE-I subjects, found {len(subjects)}")
    scenes = all_simulation_scenes()
    run_dir = args.output or DEFAULT_OUTPUT / experiment_name(args)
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
        "attention": attention_configuration,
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
        comparable_saved = {key: value for key, value in saved.items() if key != "device"}
        comparable_expected = {key: value for key, value in expected_config.items() if key != "device"}
        if comparable_saved != comparable_expected:
            raise ValueError("Resume configuration differs from the existing Transformer ABIDE-I run")
    else:
        save_json(expected_config, config_path)

    all_rows: list[dict] = []
    for seed in args.seeds:
        rows = run_seed(
            seed, args, scenes, subjects, run_dir, device, attention_configuration
        )
        all_rows.extend(rows)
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


if __name__ == "__main__":
    main()
