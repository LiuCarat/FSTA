"""Train the ProtoNet baseline on all simulations, then infer frozen EC on MTLnet."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from MemoryEC.baseline.ProtoNet.model import ProtoNetEdgeModel
from MemoryEC.baseline.ProtoNet.run_simulation import _epoch, build_training_prototypes
from MemoryEC.data.real.loader import load_mtlnet
from MemoryEC.data.simulation.loader import make_dataloader
from MemoryEC.pretrain import all_simulation_scenes
from MemoryEC.train import resolve_device
from MemoryEC.utils import adaptive_threshold, directed_metrics, save_json, set_seed, zero_diagonal


OUTPUTS = HERE / "outputs" / "mtlnet"
MODEL_NAME = "ProtoNet"


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_name(f"{path.name}.writing")
    torch.save(payload, temporary)
    temporary.replace(path)


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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


def training_signature(args: argparse.Namespace) -> dict:
    return {
        "hidden_dim": args.hidden_dim,
        "attention_heads": args.attention_heads,
        "dropout": args.dropout,
        "prototype_temperature": args.prototype_temperature,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
    }


def model_from_args(args: argparse.Namespace, device: torch.device) -> ProtoNetEdgeModel:
    return ProtoNetEdgeModel(
        hidden_dim=args.hidden_dim,
        attention_heads=args.attention_heads,
        dropout=args.dropout,
        prototype_temperature=args.prototype_temperature,
    ).to(device)


def infer_side(
    model: ProtoNetEdgeModel,
    prototypes: torch.Tensor,
    prototype_counts: torch.Tensor,
    side: str,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    data = load_mtlnet(side)
    bold = data["bold"].astype(np.float32)
    if np.any(data["lengths"] != bold.shape[1]):
        raise ValueError(f"ProtoNet MTLnet runner requires equal full lengths for {side}")
    subject_probabilities = np.zeros(
        (len(bold), bold.shape[-1], bold.shape[-1]), dtype=np.float32
    )
    model.eval()
    model.requires_grad_(False)
    with torch.no_grad():
        for start in range(0, len(bold), batch_size):
            stop = min(start + batch_size, len(bold))
            batch = torch.from_numpy(bold[start:stop]).to(device)
            logits = model.forward_with_prototypes(batch, prototypes, prototype_counts)
            subject_probabilities[start:stop] = logits.sigmoid().cpu().numpy()
    subject_probabilities = zero_diagonal(subject_probabilities)
    return subject_probabilities, zero_diagonal(subject_probabilities.mean(axis=0)), data


def edge_rows(
    binary: np.ndarray,
    reference: np.ndarray,
    probability: np.ndarray,
    roi_names: np.ndarray,
) -> list[dict]:
    rows = []
    for source, target in zip(*np.where((binary != 0) | (reference != 0))):
        predicted = bool(binary[source, target])
        expected = bool(reference[source, target])
        rows.append({
            "source_roi": str(roi_names[source]),
            "target_roi": str(roi_names[target]),
            "status": "matched" if predicted and expected else "extra" if predicted else "missed",
            "probability": float(probability[source, target]),
        })
    return rows


def run_seed(
    seed: int,
    args: argparse.Namespace,
    scenes: list[str],
    output_dir: Path,
    device: torch.device,
) -> list[dict]:
    seed_dir = output_dir / f"seed_{seed}"
    run_path = seed_dir / "run.json"
    matrix_path = seed_dir / "ec_continuous.npz"
    if args.resume and run_path.is_file() and matrix_path.is_file():
        print(f"seed={seed} already complete; skipping", flush=True)
        return json.loads(run_path.read_text(encoding="utf-8"))["mtlnet_metrics"]
    seed_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = model_from_args(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    loader = make_dataloader(
        "train",
        batch_size=args.batch_size,
        seed=seed,
        permute_rois=True,
        balanced=False,
        scenes=scenes,
    )
    best_path = seed_dir / ".best_model.tmp.pt"
    latest_path = seed_dir / ".latest_state.tmp.pt"
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    history = []
    signature = training_signature(args)
    if args.resume and latest_path.is_file():
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if state.get("signature") != signature:
            raise ValueError(f"Resume settings differ for seed {seed}")
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        best_loss = float(state["best_loss"])
        best_epoch = int(state["best_epoch"])
        stale_epochs = int(state["stale_epochs"])
        start_epoch = int(state["completed_epoch"]) + 1
        history = state["history"]
        restore_rng_state(state["rng_state"])
        if stale_epochs >= args.patience:
            start_epoch = args.epochs + 1
        print(
            f"seed={seed} resuming epoch={start_epoch} best_epoch={best_epoch} "
            f"best_train_loss={best_loss:.6f}",
            flush=True,
        )

    started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        if hasattr(loader.batch_sampler, "set_epoch"):
            loader.batch_sampler.set_epoch(epoch)
        train_loss, train_metrics = _epoch(model, loader, device, optimizer)
        history.append({
            "epoch": epoch,
            "train_prototype_cross_entropy": train_loss,
            "skipped_training_batches": train_metrics["skipped_training_batches"],
        })
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"seed={seed} epoch={epoch:03d}/{args.epochs} "
                f"train_proto_ce={train_loss:.6f}",
                flush=True,
            )
        should_stop = False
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
            }, best_path)
        else:
            stale_epochs += 1
            should_stop = stale_epochs >= args.patience
        atomic_torch_save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "completed_epoch": epoch,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "history": history,
            "rng_state": capture_rng_state(),
            "signature": signature,
        }, latest_path)
        if should_stop:
            print(
                f"seed={seed} early_stop epoch={epoch} best_epoch={best_epoch} "
                f"best_train_loss={best_loss:.6f}",
                flush=True,
            )
            break

    if not best_path.is_file():
        raise RuntimeError(f"No ProtoNet checkpoint was produced for seed {seed}")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    prototype_args = argparse.Namespace(**vars(args))
    prototype_args.seed = seed
    prototype_args.device = device
    prototypes, prototype_counts = build_training_prototypes(
        model, scenes, prototype_args, device
    )
    matrices = {}
    metrics_rows = []
    hemisphere_info = {}
    for side in ("left", "right"):
        subject_probability, group_probability, data = infer_side(
            model,
            prototypes,
            prototype_counts,
            side,
            args.batch_size,
            device,
        )
        matrices[f"{side}_group"] = group_probability.astype(np.float32, copy=False)
        if args.save_subject_matrices:
            matrices[f"{side}_subjects"] = subject_probability.astype(np.float32, copy=False)
        threshold = adaptive_threshold(group_probability, args.ratio)
        metrics = directed_metrics(data["adj"], group_probability, threshold)
        row = {"seed": seed, "side": side, "subjects": len(subject_probability), **metrics}
        metrics_rows.append(row)
        binary = (group_probability >= threshold).astype(np.uint8)
        np.fill_diagonal(binary, 0)
        write_csv(
            edge_rows(binary, data["adj"], group_probability, data["roi_names"]),
            seed_dir / f"{side}_edges.csv",
        )
        hemisphere_info[side] = {
            "subjects": int(len(subject_probability)),
            "nodes": int(group_probability.shape[0]),
            "subject_ids": data["subject_ids"].astype(int).tolist(),
            "roi_names": data["roi_names"].astype(str).tolist(),
            "threshold": threshold,
            **metrics,
        }
        print(
            f"seed={seed} side={side} AUROC={metrics['auroc']:.6f} "
            f"AUPRC={metrics['auprc']:.6f}",
            flush=True,
        )
    np.savez_compressed(matrix_path, **matrices)
    save_json({
        "seed": seed,
        "model": MODEL_NAME,
        "training_protocol": "one shared encoder trained on all MemoryEC simulation scenes, then frozen for MTLnet",
        "training_scenes": scenes,
        "checkpoint_selection": "minimum simulation training prototype cross-entropy; MTLnet labels are never used",
        "prototype_construction": "positive and negative arithmetic means from all labeled simulation training edges after checkpoint selection",
        "prototype_counts": prototype_counts.detach().cpu().tolist(),
        "best_epoch": best_epoch,
        "best_training_loss": best_loss,
        "epochs_ran": len(history),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "model_config": model.config(),
        "training_signature": signature,
        "mtlnet_metrics": metrics_rows,
        "hemispheres": hemisphere_info,
        "continuous_outputs": True,
        "save_subject_matrices": args.save_subject_matrices,
        "elapsed_seconds": time.time() - started,
    }, run_path)
    if args.save_checkpoint:
        retained = seed_dir / "best_model.pt"
        checkpoint["prototypes"] = prototypes.detach().cpu()
        checkpoint["prototype_counts"] = prototype_counts.detach().cpu()
        atomic_torch_save(checkpoint, retained)
        best_path.unlink(missing_ok=True)
    else:
        best_path.unlink(missing_ok=True)
    latest_path.unlink(missing_ok=True)
    return metrics_rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 2024])
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--attention-heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--prototype-temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--ratio", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=OUTPUTS)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--save-subject-matrices", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.hidden_dim < 1 or args.attention_heads < 1:
        parser.error("hidden-dim and attention-heads must be positive")
    if args.prototype_temperature <= 0:
        parser.error("prototype-temperature must be positive")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size, and patience must be positive")
    if not 0.0 < args.ratio < 1.0:
        parser.error("ratio must be between 0 and 1")
    return args


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    device = resolve_device(args.device)
    scenes = all_simulation_scenes()
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    expected_config = {
        "model": MODEL_NAME,
        "seeds": args.seeds,
        "training_scenes": scenes,
        "training": training_signature(args),
        "weight_decay": 1e-3,
        "optimizer": "AdamW",
        "training_objective": "leave-one-directed-edge-out binary prototypical cross-entropy",
        "checkpoint_selection": "minimum simulation training prototype cross-entropy",
        "prototype_source": "all simulation labels after checkpoint selection",
        "mtlnet_used_for_training_or_selection": False,
        "ratio": args.ratio,
        "save_checkpoint": args.save_checkpoint,
        "save_subject_matrices": args.save_subject_matrices,
        "device": str(device),
    }
    if config_path.exists():
        if not args.resume:
            raise FileExistsError(f"Refusing to overwrite {config_path}; pass --resume to continue")
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        comparable = {key: saved[key] for key in expected_config if key not in {"device", "save_checkpoint"}}
        expected = {key: value for key, value in expected_config.items() if key not in {"device", "save_checkpoint"}}
        if comparable != expected:
            raise ValueError("Resume configuration differs from the existing ProtoNet MTLnet run")
    else:
        save_json(expected_config, config_path)
    all_rows = []
    for seed in args.seeds:
        all_rows.extend(run_seed(seed, args, scenes, args.output, device))
    write_csv(all_rows, args.output / "all_metrics.csv")


if __name__ == "__main__":
    main()
