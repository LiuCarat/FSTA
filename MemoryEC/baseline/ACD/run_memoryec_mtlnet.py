"""Train ACD on simulations, then infer frozen EC on MTLnet."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for path in (ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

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
from MemoryEC.data.real.loader import load_mtlnet
from MemoryEC.data.simulation.loader import PROCESSED_DIR
from MemoryEC.utils import adaptive_threshold, zero_diagonal
from model.MLPDecoder import MLPDecoder
from model.MLPEncoder import MLPEncoder


OUTPUT_DIR = HERE / "outputs" / "mtlnet_skip_first_true"
TIMEPOINTS = 420


def mtlnet_resume_signature(args: argparse.Namespace) -> dict:
    return {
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
    }


class SimulationDataset:
    def __init__(self, scenes: list[str], timepoints: int, val_fraction: float, seed: int):
        rng = np.random.default_rng(seed)
        train_samples = []
        val_samples = []
        self.validation_subjects = {}
        for scene in scenes:
            with np.load(PROCESSED_DIR / f"{scene}.npz", allow_pickle=False) as archive:
                bold = archive["bold"].astype(np.float32)
                adj = archive["adj"].astype(np.uint8)
            if bold.shape[1] < timepoints:
                raise ValueError(f"{scene} has only {bold.shape[1]} timepoints; expected at least {timepoints}")
            order = rng.permutation(len(bold))
            val_count = max(1, round(len(bold) * val_fraction))
            val_indices = set(order[:val_count].tolist())
            self.validation_subjects[scene] = sorted(val_indices)
            for subject_index, values in enumerate(bold):
                values = values[:timepoints]
                mean = values.mean(axis=0, keepdims=True)
                std = values.std(axis=0, keepdims=True).clip(min=1e-6)
                sample = {
                    "bold": ((values - mean) / std).T[..., None].astype(np.float32),
                    "adj": adj,
                    "scene": scene,
                    "subject": subject_index,
                    "nodes": adj.shape[0],
                }
                (val_samples if subject_index in val_indices else train_samples).append(sample)
        self.train = SampleSubset(train_samples, timepoints)
        self.val = SampleSubset(val_samples, timepoints)


class SampleSubset:
    def __init__(self, samples: list[dict], timepoints: int):
        self.samples = samples
        self.timesteps = timepoints
        self.by_nodes = defaultdict(list)
        for index, sample in enumerate(samples):
            self.by_nodes[sample["nodes"]].append(index)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def mtlnet_probabilities(encoder, side: str, batch_size: int, device: torch.device):
    data = load_mtlnet(side)
    bold = data["bold"].astype(np.float32)
    if bold.shape[1] != TIMEPOINTS:
        raise ValueError(f"MTLnet {side} expected {TIMEPOINTS} timepoints, got {bold.shape[1]}")
    matrices = np.zeros((len(bold), bold.shape[-1], bold.shape[-1]), dtype=np.float32)
    rel_rec, rel_send = relation_matrices(bold.shape[-1], device)
    encoder.eval()
    with torch.no_grad():
        for start in range(0, len(bold), batch_size):
            values = bold[start : start + batch_size]
            mean = values.mean(axis=1, keepdims=True)
            std = values.std(axis=1, keepdims=True).clip(min=1e-6)
            batch = torch.from_numpy(((values - mean) / std).transpose(0, 2, 1)[..., None]).to(device)
            edge_prob = torch.softmax(encoder(batch, rel_rec, rel_send), dim=-1)[..., 1].cpu().numpy()
            receiver, sender = np.where(~np.eye(bold.shape[-1], dtype=bool))
            for local_index, probabilities in enumerate(edge_prob):
                matrices[start + local_index, sender, receiver] = probabilities
    matrices = zero_diagonal(matrices)
    return matrices, zero_diagonal(matrices.mean(axis=0)), data


def write_edges(binary: np.ndarray, reference: np.ndarray, probability: np.ndarray, roi_names, path: Path):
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
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source_roi", "target_roi", "status", "probability"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_seed(seed: int, args: argparse.Namespace, run_dir: Path):
    seed_dir = run_dir / f"seed_{seed}"
    run_path = seed_dir / "run.json"
    checkpoint = run_dir / f"seed_{seed}_best.pt"
    latest_checkpoint = run_dir / f".seed_{seed}_latest_state.tmp.pt"
    if args.resume and run_path.is_file():
        latest_checkpoint.unlink(missing_ok=True)
        print(f"seed={seed} already complete; skipping", flush=True)
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(args.gpu_id)
    device = torch.device(f"cuda:{args.gpu_id}")
    families = find_families()
    scenes = [scene for family in sorted(families) for scene in families[family]]
    datasets = SimulationDataset(scenes, TIMEPOINTS, args.validation_fraction, seed)
    model_args = build_args(TIMEPOINTS, device, args.prediction_steps, args.variance)
    encoder = MLPEncoder(
        model_args, TIMEPOINTS, args.hidden_dim, model_args.edge_types,
        do_prob=0.0, factor=True,
    ).to(device)
    decoder = MLPDecoder(
        model_args, 1, model_args.edge_types, args.hidden_dim, args.hidden_dim,
        args.hidden_dim, do_prob=0.0, skip_first=model_args.skip_first,
    ).to(device)
    optimizer = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay, gamma=args.gamma)
    best_val = float("inf")
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    signature = mtlnet_resume_signature(args)
    if args.resume and latest_checkpoint.is_file():
        state = torch.load(latest_checkpoint, map_location="cpu", weights_only=False)
        if state.get("signature") != signature:
            raise ValueError(
                f"Resume settings differ from saved seed {seed} state. "
                "Use the original training arguments or a new output directory."
            )
        encoder.load_state_dict(state["encoder"])
        decoder.load_state_dict(state["decoder"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["completed_epoch"]) + 1
        best_val = float(state["best_val"])
        best_epoch = int(state["best_epoch"])
        stale_epochs = int(state["stale_epochs"])
        restore_rng_state(state["rng_state"])
        if checkpoint.is_file():
            saved_best = torch.load(checkpoint, map_location=device, weights_only=False)
            if int(saved_best.get("epoch", -1)) > best_epoch:
                best_epoch = int(saved_best["epoch"])
                best_val = float(saved_best["val_loss"])
                stale_epochs = max(0, start_epoch - 1 - best_epoch)
        if args.early_stopping and stale_epochs >= args.patience:
            start_epoch = args.epochs + 1
        print(
            f"seed={seed} resuming at epoch={start_epoch} "
            f"best_epoch={best_epoch} best_val_loss={best_val:.6f}",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs + 1):
        encoder.train()
        decoder.train()
        for _, indices in make_batches(datasets.train, args.batch_size, True, seed + epoch):
            bold, relations, _, _, _ = collate(datasets.train, indices, device, True)
            model_args.num_atoms = bold.shape[1]
            rel_rec, rel_send = relation_matrices(bold.shape[1], device)
            optimizer.zero_grad(set_to_none=True)
            losses, _, _, _ = forward_pass_and_eval(
                model_args, encoder, decoder, bold, relations, rel_rec, rel_send, hard=False,
            )
            losses["loss"].backward()
            optimizer.step()
        scheduler.step()

        encoder.eval()
        decoder.eval()
        val_losses = []
        with torch.no_grad():
            for _, indices in make_batches(datasets.val, args.batch_size, False, seed):
                bold, relations, _, _, _ = collate(datasets.val, indices, device)
                model_args.num_atoms = bold.shape[1]
                rel_rec, rel_send = relation_matrices(bold.shape[1], device)
                losses, _, _, _ = forward_pass_and_eval(
                    model_args, encoder, decoder, bold, relations, rel_rec, rel_send,
                    hard=True, testing=True,
                )
                val_losses.append(float(losses["loss"].item()))
        val_loss = float(np.mean(val_losses))
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"seed={seed} epoch={epoch:03d}/{args.epochs} ACD_val_loss={val_loss:.6f}", flush=True)
        should_stop = False
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            stale_epochs = 0
            atomic_torch_save({
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "epoch": epoch,
                "val_loss": best_val,
            }, checkpoint)
        else:
            stale_epochs += 1
            if args.early_stopping and stale_epochs >= args.patience:
                should_stop = True
        atomic_torch_save({
            "encoder": encoder.state_dict(),
            "decoder": decoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "completed_epoch": epoch,
            "best_val": best_val,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "rng_state": capture_rng_state(),
            "signature": signature,
        }, latest_checkpoint)
        if should_stop:
            print(f"seed={seed} early_stop epoch={epoch} best_epoch={best_epoch} best_val_loss={best_val:.6f}", flush=True)
            break

    selected = torch.load(checkpoint, map_location=device, weights_only=False)
    encoder.load_state_dict(selected["encoder"])
    encoder.eval()
    encoder.requires_grad_(False)
    seed_dir.mkdir(exist_ok=True)
    hemisphere_results = {}
    for side in ("left", "right"):
        subject_prob, group_prob, data = mtlnet_probabilities(encoder, side, args.batch_size, device)
        threshold = adaptive_threshold(group_prob, args.ratio)
        binary = (group_prob >= threshold).astype(np.uint8)
        np.fill_diagonal(binary, 0)
        rows = write_edges(binary, data["adj"], group_prob, data["roi_names"], seed_dir / f"{side}_edges.csv")
        counts = {status: sum(row["status"] == status for row in rows) for status in ("matched", "extra", "missed")}
        hemisphere_results[side] = {"threshold": threshold, **counts}
        print(f"seed={seed} {side}: subjects={len(subject_prob)} threshold={threshold:.6f} matched={counts['matched']} extra={counts['extra']} missed={counts['missed']}", flush=True)
    (seed_dir / "run.json").write_text(json.dumps({
        "seed": seed,
        "checkpoint": str(checkpoint.resolve()),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "validation_loss": "original ACD objective: Gaussian NLL + latent KL",
        "training_scenes": scenes,
        "validation_subjects_by_scene": datasets.validation_subjects,
        "simulation_timepoints_used": TIMEPOINTS,
        "mtlnet_timepoints": TIMEPOINTS,
        "ratio": args.ratio,
        "hemispheres": hemisphere_results,
        "test_metrics_used_for_selection": False,
    }, indent=2), encoding="utf-8")
    latest_checkpoint.unlink(missing_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--early-stopping", action="store_true")
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--prediction-steps", type=int, default=10)
    parser.add_argument("--variance", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--lr-decay", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--ratio", type=float, default=0.7)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--resume", action="store_true", help="Resume interrupted seeds from the latest epoch state and skip completed seeds.")
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("ACD MTLnet baseline requires CUDA; CPU execution is disabled.")
    if not 0 <= args.gpu_id < torch.cuda.device_count():
        raise ValueError(f"Invalid --gpu-id {args.gpu_id}; available CUDA devices: {torch.cuda.device_count()}")
    if not 1 <= args.epochs <= 500:
        raise ValueError("--epochs must be between 1 and 500")
    if args.patience < 1:
        raise ValueError("--patience must be at least 1")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")
    run_dir = args.output
    if args.resume:
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_index = 2
        while run_dir.exists():
            run_dir = args.output.with_name(f"{args.output.name}_run{run_index:02d}")
            run_index += 1
        run_dir.mkdir(parents=True)
    config_path = run_dir / "config.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    for seed in args.seeds:
        run_seed(seed, args, run_dir)
    print(f"Results: {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
