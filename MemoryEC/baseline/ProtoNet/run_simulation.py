"""Train the binary ProtoNet edge baseline on MemoryEC simulation folds."""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from MemoryEC.baseline.ProtoNet.model import ProtoNetEdgeModel
from MemoryEC.data.simulation.loader import PROCESSED_DIR, base_network, make_dataloader
from MemoryEC.main_Sim import evaluate_method, family_scenes, fold_split
from MemoryEC.train import resolve_device
from MemoryEC.utils import directed_metrics, masked_bce_loss, save_json, set_seed, zero_diagonal


OUTPUTS = HERE / "outputs" / "simulation"
MODEL_NAME = "ProtoNet"


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def seed_everything(seed: int) -> None:
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def build_training_prototypes(
    model: ProtoNetEdgeModel,
    scenes: list[str],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate positive/negative class means from the training scenes only."""
    loader = make_dataloader(
        "train",
        batch_size=args.batch_size,
        seed=args.seed,
        permute_rois=False,
        balanced=False,
        scenes=scenes,
    )
    model.eval()
    prototype_sums = None
    prototype_counts = torch.zeros(2, dtype=torch.long, device=device)
    with torch.no_grad():
        for batch in loader:
            node_embeddings = model.encode_nodes(batch["bold"].to(device))
            adjacency = batch["adj"].to(device)
            pair_features, labels, _, _ = model.labeled_pair_features(
                node_embeddings, adjacency
            )
            batch_sums, batch_counts = model.prototype_sums(pair_features, labels)
            prototype_sums = (
                batch_sums if prototype_sums is None else prototype_sums + batch_sums
            )
            prototype_counts += batch_counts

    if prototype_sums is None or torch.any(prototype_counts == 0):
        raise ValueError(
            "The training split must contain both positive and negative directed edges "
            "to construct binary prototypes"
        )
    prototypes = model.prototypes_from_sums(prototype_sums, prototype_counts)
    return prototypes, prototype_counts


def _epoch(
    model: ProtoNetEdgeModel,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    prototypes: torch.Tensor | None = None,
    prototype_counts: torch.Tensor | None = None,
) -> tuple[float, dict]:
    training = optimizer is not None
    if training and (prototypes is not None or prototype_counts is not None):
        raise ValueError("Training uses leave-one-edge-out batch prototypes")
    if not training and (prototypes is None or prototype_counts is None):
        raise ValueError("Evaluation requires prototypes built from training scenes")

    model.train(training)
    total_loss = 0.0
    total_weight = 0
    skipped_batches = 0
    scene_probabilities: dict[str, list[np.ndarray]] = defaultdict(list)
    scene_targets: dict[str, np.ndarray] = {}
    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for batch in loader:
            bold = batch["bold"].to(device)
            adjacency = batch["adj"].to(device)
            if training:
                _, auxiliary = model.forward_episode(bold, adjacency, return_aux=True)
                valid = auxiliary["valid_proto_mask"]
                if not valid.any():
                    skipped_batches += 1
                    continue
                labels = auxiliary["labels"]
                loss = F.cross_entropy(
                    auxiliary["class_logits"][valid], labels[valid]
                )
                loss_weight = int(valid.sum())
            else:
                logits = model.forward_with_prototypes(
                    bold, prototypes, prototype_counts
                )
                loss = masked_bce_loss(logits, adjacency)
                loss_weight = bold.shape[0] * bold.shape[-1] * (bold.shape[-1] - 1)
                probabilities = logits.sigmoid().cpu().numpy()
                targets = adjacency.cpu().numpy()
                for index, scene in enumerate(batch["scene"]):
                    scene_probabilities[scene].append(probabilities[index])
                    scene_targets[scene] = targets[index]

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            total_loss += float(loss.detach()) * loss_weight
            total_weight += loss_weight

    if training and total_weight == 0:
        raise RuntimeError("No training batch contained support for both edge classes")
    average_loss = total_loss / max(total_weight, 1)
    metrics = {
        "prototype_cross_entropy": average_loss if training else None,
        "validation_bce": average_loss if not training else None,
        "skipped_training_batches": skipped_batches if training else None,
    }
    if not training:
        scene_scores = [
            directed_metrics(scene_targets[scene], np.mean(predictions, axis=0))
            for scene, predictions in sorted(scene_probabilities.items())
        ]
        for name in ("directed_f1", "auprc", "auroc", "shd"):
            metrics[name] = float(np.nanmean([score[name] for score in scene_scores]))
    return average_loss, metrics


def aggregate_predictions(
    model: ProtoNetEdgeModel,
    scenes: list[str],
    prototypes: torch.Tensor,
    prototype_counts: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    loader = make_dataloader(
        "test",
        batch_size=args.batch_size,
        seed=args.seed,
        balanced=False,
        scenes=scenes,
    )
    predictions: dict[str, list[np.ndarray]] = defaultdict(list)
    targets = {}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits = model.forward_with_prototypes(
                batch["bold"].to(args.device), prototypes, prototype_counts
            )
            probabilities = logits.sigmoid().cpu().numpy()
            for index, scene in enumerate(batch["scene"]):
                predictions[scene].append(probabilities[index])
                targets[scene] = batch["adj"][index].numpy()
    return {
        scene: (zero_diagonal(np.mean(predictions[scene], axis=0)), targets[scene])
        for scene in scenes
    }


def train_fold(args: argparse.Namespace, split: dict[str, list[str]], fold_dir: Path) -> dict:
    seed_everything(args.seed)
    device = resolve_device(args.device)
    args.device = device
    fold_dir.mkdir(parents=True, exist_ok=True)
    train_loader = make_dataloader(
        "train",
        batch_size=args.batch_size,
        seed=args.seed,
        permute_rois=True,
        balanced=True,
        scenes=split["train"],
    )
    val_loader = make_dataloader(
        "val",
        batch_size=args.batch_size,
        seed=args.seed,
        permute_rois=False,
        balanced=False,
        scenes=split["val"],
    )
    model = ProtoNetEdgeModel(
        hidden_dim=args.hidden_dim,
        attention_heads=args.attention_heads,
        dropout=args.dropout,
        prototype_temperature=args.prototype_temperature,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"ProtoNet parameter_count={parameter_count} "
        f"(prototypes are non-parametric training-set statistics)",
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-3,
    )
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    checkpoint_path = fold_dir / "ProtoNet_best.pt"
    history = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        train_loss, train_metrics = _epoch(model, train_loader, device, optimizer)
        prototypes, prototype_counts = build_training_prototypes(
            model, split["train"], args, device
        )
        val_loss, val_metrics = _epoch(
            model,
            val_loader,
            device,
            prototypes=prototypes,
            prototype_counts=prototype_counts,
        )
        history.append({
            "epoch": epoch,
            "train_prototype_cross_entropy": train_loss,
            "train_skipped_batches": train_metrics["skipped_training_batches"],
            "validation_bce": val_loss,
            **{f"val_{name}": value for name, value in val_metrics.items()},
        })
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"epoch={epoch:03d}/{args.epochs} train_proto_ce={train_loss:.6f} "
                f"val_bce={val_loss:.6f} val_auprc={val_metrics['auprc']:.6f}",
                flush=True,
            )

        if val_loss < best_loss - args.min_delta:
            best_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save({
                "model_state": model.state_dict(),
                "model_config": model.config(),
                "epoch": epoch,
                "val_loss": val_loss,
                "seed": args.seed,
                "fold": args.fold,
            }, checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    if best_epoch == 0:
        raise RuntimeError("Training did not produce a finite validation checkpoint")
    save_json(history, fold_dir / "training_history.json")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    prototypes, prototype_counts = build_training_prototypes(
        model, split["train"], args, device
    )
    return {
        "model": model,
        "prototypes": prototypes,
        "prototype_counts": prototype_counts,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "epochs_ran": len(history),
        "parameter_count": parameter_count,
        "checkpoint": str(checkpoint_path),
        "elapsed_seconds": time.time() - started,
    }


def evaluate_fold(
    model: ProtoNetEdgeModel,
    prototypes: torch.Tensor,
    prototype_counts: torch.Tensor,
    args: argparse.Namespace,
    split: dict[str, list[str]],
    fold_dir: Path,
    repeat: int,
) -> list[dict]:
    validation_data = aggregate_predictions(
        model, split["val"], prototypes, prototype_counts, args
    )
    test_data = aggregate_predictions(
        model, split["test"], prototypes, prototype_counts, args
    )
    np.savez_compressed(
        fold_dir / "ec_continuous.npz",
        **{
            f"validation__{scene}": zero_diagonal(values[0])
            for scene, values in validation_data.items()
        },
        **{
            f"test__{scene}": zero_diagonal(values[0])
            for scene, values in test_data.items()
        },
    )
    rows = []
    for partition, data in (("validation", validation_data), ("test", test_data)):
        for item in evaluate_method(data, args.ratio):
            row = {
                "repeat": repeat,
                "seed": args.seed,
                "fold": args.fold,
                "partition": partition,
                "model": MODEL_NAME,
                **item,
            }
            rows.append(row)
            if partition == "test":
                print(
                    f"seed={args.seed} fold={args.fold} scene={item['scene']} "
                    f"AUROC={item['auroc']:.6f} AUPRC={item['auprc']:.6f} "
                    f"F1={item['directed_f1']:.6f} SHD={item['shd']}",
                    flush=True,
                )
    save_json(rows, fold_dir / "results.json")
    return rows


def experiment_name(args: argparse.Namespace) -> str:
    return f"cv_train_{MODEL_NAME}_binary_edge_prototypes_r{len(args.seeds)}_temp{args.prototype_temperature:g}"


def config(args: argparse.Namespace, families: dict[int, list[str]]) -> dict:
    return {
        "protocol": "MemoryEC simulation nine-fold cross-network rotation",
        "experiment_question": (
            "whether simple train-derived class prototypes provide effective "
            "cross-network knowledge transfer compared with adaptive relation-aware memory"
        ),
        "model": MODEL_NAME,
        "seeds": args.seeds,
        "training": {
            "hidden_dim": args.hidden_dim,
            "attention_heads": args.attention_heads,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": 1e-3,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
            "min_delta": args.min_delta,
            "gradient_clip_norm": 5.0,
            "optimizer": "AdamW",
            "objective": "binary prototypical cross-entropy on leave-one-edge-out training batches",
        },
        "prototype": {
            "architecture": (
                "SharedTCN -> SpatialAttention -> OrderedPairConcatenation -> "
                "PrototypeMatching -> ECMatrix"
            ),
            "classes": ["no_edge", "edge"],
            "embedding": "concat(source_node_embedding, target_node_embedding) for every directed off-diagonal edge",
            "construction": "arithmetic mean per edge class",
            "distance": "negative squared Euclidean distance divided by temperature",
            "matching": "two-class softmax; edge probability is the positive-class probability",
            "training_support": "leave-one-directed-edge-out prototypes within each training batch",
            "validation_test_support": "all labeled directed edges from the fold training scenes only",
            "validation_test_refit_each_epoch": True,
            "temperature": args.prototype_temperature,
            "excluded_memoryec_modules": [
                "DirectedPairQuery",
                "LearnableTemporalInteraction",
                "AdaptiveKeyValueMemory",
                "RelationHeads",
            ],
        },
        "checkpoint_selection": "minimum validation off-diagonal BCE; early stopping on same metric",
        "threshold_selection": {"method": "per-scene ratio", "ratio": args.ratio},
        "splits": {str(fold): fold_split(fold, families) for fold in range(1, 10)},
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, 10))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 2024])
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--attention-heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--ratio", type=float, default=0.7)
    parser.add_argument("--prototype-temperature", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.hidden_dim < 1 or args.attention_heads < 1:
        parser.error("hidden-dim and attention-heads must be positive")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size, and patience must be positive")
    if args.prototype_temperature <= 0:
        parser.error("prototype-temperature must be positive")
    if not 0.0 < args.ratio < 1.0:
        parser.error("ratio must be between 0 and 1")
    return args


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    device = resolve_device(args.device)
    families = family_scenes()
    missing = [family for family in range(1, 10) if not families.get(family)]
    if missing:
        raise FileNotFoundError(f"Missing simulation families: {missing} in {PROCESSED_DIR}")
    directory = args.output or OUTPUTS / experiment_name(args)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing experiment: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    save_json({**config(args, families), "device": str(device)}, directory / "config.json")
    folds = [args.fold] if args.fold else list(range(1, 10))
    all_rows = []

    for repeat, seed in enumerate(args.seeds, start=1):
        for fold in folds:
            split = fold_split(fold, families)
            train_scenes = set(split["train"])
            val_scenes = set(split["val"])
            test_scenes = set(split["test"])
            if train_scenes & val_scenes or train_scenes & test_scenes or val_scenes & test_scenes:
                raise AssertionError(f"Fold {fold} has scene leakage")
            fold_dir = directory / f"repeat_{repeat:02d}" / f"fold_{fold:02d}" / MODEL_NAME
            if fold_dir.exists() and any(fold_dir.iterdir()):
                raise FileExistsError(f"Refusing to overwrite fold results: {fold_dir}")
            fold_dir.mkdir(parents=True, exist_ok=True)
            args.seed = seed
            args.fold = fold
            args.device = device
            print(
                f"\nModel={MODEL_NAME} repeat={repeat}/{len(args.seeds)} "
                f"fold={fold} seed={seed} device={device}",
                flush=True,
            )
            print("Split: " + ", ".join(
                f"{part}={sorted({base_network(scene) for scene in scenes})}"
                for part, scenes in split.items()
            ), flush=True)
            training = train_fold(args, split, fold_dir)
            model = training.pop("model")
            prototypes = training.pop("prototypes")
            prototype_counts = training.pop("prototype_counts")
            metrics = evaluate_fold(
                model, prototypes, prototype_counts, args, split, fold_dir, repeat
            )
            test_rows = [row for row in metrics if row["partition"] == "test"]
            all_rows.extend(test_rows)
            save_json({
                "seed": seed,
                "repeat": repeat,
                "fold": fold,
                "data_split": split,
                "best_epoch": training["best_epoch"],
                "best_validation_loss": training["best_validation_loss"],
                "epochs_ran": training["epochs_ran"],
                "parameter_count": training["parameter_count"],
                "prototype_counts": prototype_counts.cpu().tolist(),
                "training_scenes": split["train"],
                "validation_scenes": split["val"],
                "test_scenes": split["test"],
                "checkpoint": training["checkpoint"],
                "elapsed_seconds": training["elapsed_seconds"],
                "test_metrics": test_rows,
                "validation_metrics": [row for row in metrics if row["partition"] == "validation"],
                "test_used_for_prototype_construction_or_model_selection": False,
            }, fold_dir / "run.json")
    write_csv(all_rows, directory / "all_scene_metrics.csv")


if __name__ == "__main__":
    main()
