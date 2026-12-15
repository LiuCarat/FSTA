"""Shared, configuration-verified simulation pretraining for MemoryEC."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from MemoryEC.data.simulation.loader import (
    PROCESSED_DIR,
    SPLITS_PATH,
    load_splits,
    make_dataloader,
)
from MemoryEC.model.memory_ec import MemoryEC
from MemoryEC.train import run_epoch
from MemoryEC.utils import save_json, set_seed
from MemoryEC.utils.augmentation import build_temporal_smoothing


ROOT = Path(__file__).resolve().parent
CACHE_ROOT = ROOT / "outputs" / "pretrained"
MODEL_NAME = "MemoryEC"
TRAINING_ARGUMENT_KEYS = (
    "hidden_dim", "memory_slots", "attention_heads", "dropout",
    "learning_rate", "batch_size", "epochs", "lambda_memory",
    "max_lag", "interaction_dim", "interaction_lags",
    "checkpoint_selection", "patience", "min_delta",
    "use_temporal_smoothing", "smoothing_prob", "smoothing_min", "smoothing_max",
)
FIXED_TRAINING = {
    "weight_decay": 1e-3,
    "memory_temperature": 1.0,
    "query_mode": "hybrid",
    "memory_variant": "adaptive",
    "decoder_mode": "relation_heads",
    "use_edge_loss": True,
    "selection_metric": "training_total_loss",
    "balanced_batches": False,
    "permute_rois": True,
}


def add_pretraining_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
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
    parser.add_argument("--max-lag", type=int, default=5)
    parser.add_argument("--interaction-dim", type=int, default=16)
    parser.add_argument("--interaction-lags", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--use-temporal-smoothing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--smoothing-prob", type=float, default=0.4)
    parser.add_argument("--smoothing-min", type=float, default=0.15)
    parser.add_argument("--smoothing-max", type=float, default=0.35)
    return parser


def all_simulation_scenes() -> list[str]:
    splits = load_splits(SPLITS_PATH)
    return [scene for split in ("train", "val", "test") for scene in splits[split]["scenes"]]


def _data_fingerprint(scenes: list[str]) -> str:
    digest = hashlib.sha256()
    for path in (SPLITS_PATH, *(PROCESSED_DIR / f"{scene}.npz" for scene in scenes)):
        digest.update(path.name.encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def training_config(args, scenes: list[str]) -> dict:
    options = {key: getattr(args, key) for key in TRAINING_ARGUMENT_KEYS}
    options["interaction_lags"] = list(options["interaction_lags"])
    return {
        "training": {**options, **FIXED_TRAINING},
        "scenes": list(scenes),
        "simulation_data_sha256": _data_fingerprint(scenes),
    }


def configuration_id(config: dict) -> str:
    return hashlib.sha256(_canonical(config).encode()).hexdigest()[:16]


def _model_config(args) -> dict:
    return {
        "model_type": MODEL_NAME,
        "hidden_dim": args.hidden_dim,
        "memory_slots": args.memory_slots,
        "memory_temperature": 1.0,
        "attention_heads": args.attention_heads,
        "dropout": args.dropout,
        "query_mode": "hybrid",
        "memory_variant": "adaptive",
        "max_lag": args.max_lag,
        "interaction_dim": args.interaction_dim,
        "interaction_lags": list(args.interaction_lags),
        "decoder_mode": "relation_heads",
    }


def _checkpoint_matches(path: Path, config: dict, model_config: dict, seed: int) -> bool:
    if not path.is_file():
        return False
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        return (
            checkpoint.get("pretraining_config") == config
            and checkpoint.get("model_config") == model_config
            and checkpoint.get("seed") == seed
            and checkpoint.get("model_state") is not None
        )
    except (OSError, RuntimeError, EOFError, ValueError, TypeError):
        return False


def train_or_reuse(args, seed: int, scenes: list[str] | None = None) -> Path:
    scenes = scenes or all_simulation_scenes()
    config = training_config(args, scenes)
    target = (
        CACHE_ROOT / configuration_id(config) / f"seed_{seed}"
        / f"{MODEL_NAME}_{args.checkpoint_selection}.pt"
    )
    model_config = _model_config(args)
    if _checkpoint_matches(target, config, model_config, seed):
        print(f"Reusing simulation checkpoint: {target}\n", flush=True)
        return target

    device = torch.device(args.device)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_json(config, target.parent.parent / "training_config.json")
    set_seed(seed)
    loader = make_dataloader(
        "train", batch_size=args.batch_size, seed=seed,
        permute_rois=True, balanced=False, scenes=scenes,
    )
    model = MemoryEC(
        **model_config,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    smoothing = build_temporal_smoothing(args, seed, device)
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    print(
        f"Training simulation checkpoint: seed={seed}; scenes={len(scenes)}; "
        f"checkpoint={args.checkpoint_selection}; config={configuration_id(config)}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        if hasattr(loader.batch_sampler, "set_epoch"):
            loader.batch_sampler.set_epoch(epoch)
        train_loss, metrics = run_epoch(
            model, loader, device, optimizer, args.lambda_memory, True, smoothing,
        )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"seed={seed} epoch={epoch:03d} train_loss={train_loss:.4f} "
                f"loss_edge={metrics['loss_edge']:.4f}", flush=True,
            )
        save_checkpoint = epoch == args.epochs
        if args.checkpoint_selection == "best":
            if train_loss < best_loss - args.min_delta:
                best_loss = train_loss
                best_epoch = epoch
                stale_epochs = 0
                save_checkpoint = True
            else:
                save_checkpoint = False
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(
                        f"seed={seed} early_stop epoch={epoch:03d} "
                        f"best_epoch={best_epoch:03d} best_loss={best_loss:.4f}",
                        flush=True,
                    )
                    break
        if save_checkpoint:
            temporary = target.with_suffix(".tmp")
            torch.save({
                "model_state": model.state_dict(),
                "model_config": model.config(),
                "epoch": epoch,
                "seed": seed,
                "pretraining_config": config,
            }, temporary)
            temporary.replace(target)
    return target
