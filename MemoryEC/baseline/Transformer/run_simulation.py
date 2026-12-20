"""Train the Transformer relation baseline on MemoryEC simulation folds."""

from __future__ import annotations

import argparse
import csv
import json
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

from MemoryEC.baseline.Transformer.model import TransformerRelationModel
from MemoryEC.data.simulation.loader import (
    PROCESSED_DIR,
    base_network,
    make_dataloader,
)
from MemoryEC.main_Sim import aggregate_predictions, evaluate_method, family_scenes, fold_split
from MemoryEC.train import resolve_device
from MemoryEC.utils import (
    directed_metrics,
    masked_bce_loss,
    save_json,
    set_seed,
    zero_diagonal,
)


OUTPUTS = HERE / "outputs" / "simulation"
MODEL_NAME = "Transformer"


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


def _epoch(
    model: TransformerRelationModel,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, dict]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_edges = 0
    total_relation_loss = 0.0
    total_relation_pairs = 0
    scene_probabilities: dict[str, list[np.ndarray]] = defaultdict(list)
    scene_targets: dict[str, np.ndarray] = {}

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            bold = batch["bold"].to(device)
            adjacency = batch["adj"].to(device)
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
            loss = relation_loss + edge_loss if training else edge_loss

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            edge_count = bold.shape[0] * nodes * (nodes - 1)
            total_loss += float(loss.detach()) * edge_count
            total_edges += edge_count
            pair_count = bold.shape[0] * source.numel()
            total_relation_loss += float(relation_loss.detach()) * pair_count
            total_relation_pairs += pair_count

            if not training:
                probabilities = logits.sigmoid().cpu().numpy()
                targets = adjacency.cpu().numpy()
                for index, scene in enumerate(batch["scene"]):
                    scene_probabilities[scene].append(probabilities[index])
                    scene_targets[scene] = targets[index]

    metrics = {
        "relation_loss": total_relation_loss / max(total_relation_pairs, 1),
        "edge_bce": total_loss / max(total_edges, 1) if not training else None,
    }
    if training:
        metrics["objective_loss"] = total_loss / max(total_edges, 1)
    else:
        scene_scores = [
            directed_metrics(scene_targets[scene], np.mean(predictions, axis=0))
            for scene, predictions in sorted(scene_probabilities.items())
        ]
        for name in ("directed_f1", "auprc", "auroc", "shd"):
            metrics[name] = float(np.nanmean([score[name] for score in scene_scores]))
    return total_loss / max(total_edges, 1), metrics


def train_fold(args: argparse.Namespace, split: dict[str, list[str]], fold_dir: Path) -> dict:
    seed_everything(args.seed)
    device = resolve_device(args.device)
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
    model = TransformerRelationModel(
        hidden_dim=args.hidden_dim,
        attention_heads=args.attention_heads,
        dropout=args.dropout,
        transformer_dim=args.transformer_dim,
        feedforward_dim=args.feedforward_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-3,
    )
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    checkpoint_path = fold_dir / "Transformer_best.pt"
    history = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        train_loss, train_metrics = _epoch(
            model, train_loader, device, optimizer
        )
        val_loss, val_metrics = _epoch(model, val_loader, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"val_{name}": value for name, value in val_metrics.items()},
        })
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"epoch={epoch:03d}/{args.epochs} train_loss={train_loss:.6f} "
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
    return {
        "model": model,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "epochs_ran": len(history),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "model_config": model.config(),
        "checkpoint": str(checkpoint_path),
        "elapsed_seconds": time.time() - started,
        "history": history,
    }


def evaluate_fold(
    model: TransformerRelationModel,
    args: argparse.Namespace,
    split: dict[str, list[str]],
    fold_dir: Path,
    repeat: int,
) -> list[dict]:
    validation_data = aggregate_predictions(model, split["val"], args)
    test_data = aggregate_predictions(model, split["test"], args)
    matrices = {
        **{f"validation__{scene}": zero_diagonal(pair[0]) for scene, pair in validation_data.items()},
        **{f"test__{scene}": zero_diagonal(pair[0]) for scene, pair in test_data.items()},
    }
    np.savez_compressed(fold_dir / "ec_continuous.npz", **matrices)

    rows = []
    for partition, predictions in (("validation", validation_data), ("test", test_data)):
        for item in evaluate_method(predictions, args.ratio):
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
    return f"cv_train_{MODEL_NAME}_ordered_pair_r{len(args.seeds)}"


def _config(args: argparse.Namespace, families: dict[int, list[str]]) -> dict:
    resolved_transformer_dim = args.transformer_dim
    if resolved_transformer_dim is None:
        proposed_dim = max(args.attention_heads, args.hidden_dim // 2)
        resolved_transformer_dim = proposed_dim - proposed_dim % args.attention_heads
    resolved_feedforward_dim = args.feedforward_dim or 2 * resolved_transformer_dim
    return {
        "protocol": "MemoryEC simulation nine-fold cross-network rotation",
        "experiment_question": (
            "whether standard self-attention over ordered directed node pairs can learn "
            "cross-network generalizable effective connectivity"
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
            "objective": "four-state relation NLL derived from directional MLP logits + off-diagonal binary cross-entropy; validation uses off-diagonal BCE only",
        },
        "transformer": {
            "architecture": (
                "SharedTCN -> SpatialAttention -> OrderedPairConcatenation -> "
                "TransformerBlock -> SharedMLPDecoder -> ECMatrix"
            ),
            "input": "ordered concatenation of source and target node embeddings",
            "attention": "standard multi-head self-attention over directed off-diagonal pair tokens",
            "feedforward": "two-layer GELU FFN",
            "model_dim": resolved_transformer_dim,
            "feedforward_dim": resolved_feedforward_dim,
            "residuals": True,
            "layer_norm": True,
            "decoder": "shared two-layer MLP producing one logit per ordered pair",
            "relation_objective": "four-state joint log-probabilities derived deterministically from each unordered pair's two directed logits; no learned relation head",
            "diagonal_pair_tokens": "excluded from transformer sequence and output matrix diagonal is zero",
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
    parser.add_argument("--transformer-dim", type=int)
    parser.add_argument("--feedforward-dim", type=int)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--ratio", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.hidden_dim < 1 or args.attention_heads < 1:
        parser.error("hidden-dim and attention-heads must be positive")
    if args.transformer_dim is not None and args.transformer_dim < 1:
        parser.error("transformer-dim must be positive")
    if args.feedforward_dim is not None and args.feedforward_dim < 1:
        parser.error("feedforward-dim must be positive")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size, and patience must be positive")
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
    config = _config(args, families)
    config["device"] = str(device)
    save_json(config, directory / "config.json")
    folds = [args.fold] if args.fold else list(range(1, 10))
    all_rows = []

    for repeat, seed in enumerate(args.seeds, start=1):
        for fold in folds:
            split = fold_split(fold, families)
            fold_dir = directory / f"repeat_{repeat:02d}" / f"fold_{fold:02d}" / MODEL_NAME
            if fold_dir.exists() and any(fold_dir.iterdir()):
                raise FileExistsError(f"Refusing to overwrite fold results: {fold_dir}")
            fold_dir.mkdir(parents=True, exist_ok=True)
            args.seed = seed
            args.fold = fold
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
            args.device = str(device)
            metrics = evaluate_fold(model, args, split, fold_dir, repeat)
            all_rows.extend(row for row in metrics if row["partition"] == "test")
            run = {
                "seed": seed,
                "repeat": repeat,
                "fold": fold,
                "data_split": split,
                "best_epoch": training["best_epoch"],
                "best_validation_loss": training["best_validation_loss"],
                "epochs_ran": training["epochs_ran"],
                "parameter_count": training["parameter_count"],
                "model_config": training["model_config"],
                "checkpoint": training["checkpoint"],
                "elapsed_seconds": training["elapsed_seconds"],
                "test_metrics": [row for row in metrics if row["partition"] == "test"],
                "validation_metrics": [row for row in metrics if row["partition"] == "validation"],
                "test_used_for_model_selection": False,
            }
            save_json(run, fold_dir / "run.json")

    write_csv(all_rows, directory / "all_scene_metrics.csv")


if __name__ == "__main__":
    main()
