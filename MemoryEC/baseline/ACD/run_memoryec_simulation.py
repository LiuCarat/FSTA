"""Train ACD on MemoryEC simulations with the identical nine-fold protocol."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import Dataset


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for path in (REPO_ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from MemoryEC.data.simulation.loader import PROCESSED_DIR, base_network
from MemoryEC.main_Sim import fold_split as memoryec_fold_split
from model.MLPDecoder import MLPDecoder
from model.MLPEncoder import MLPEncoder
from utils.forward_pass_and_eval import forward_pass_and_eval

if not hasattr(np, "float"):
    np.float = float


OUTPUT_DIR = HERE / "outputs" / "simulation_skip_first_true"


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_name(f"{path.name}.writing")
    torch.save(payload, temporary)
    temporary.replace(path)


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


def simulation_resume_signature(args: argparse.Namespace) -> dict:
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
        "smoke_test": args.smoke_test,
        "edge_types": 2,
        "skip_first": True,
    }


class SubjectDataset(Dataset):
    def __init__(self, scenes: list[str], samples_per_scene: int | None = None) -> None:
        self.samples: list[dict] = []
        for scene in scenes:
            path = PROCESSED_DIR / f"{scene}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing preprocessed MemoryEC scene: {path}")
            with np.load(path, allow_pickle=False) as archive:
                bold = archive["bold"].astype(np.float32)
                adj = archive["adj"].astype(np.uint8)
            if bold.ndim != 3 or adj.shape != (bold.shape[-1], bold.shape[-1]):
                raise ValueError(f"Unexpected bold/adj shapes for {scene}: {bold.shape}, {adj.shape}")
            if not np.isfinite(bold).all():
                raise ValueError(f"Non-finite BOLD values in {scene}")
            subject_count = len(bold) if samples_per_scene is None else min(len(bold), samples_per_scene)
            for subject_index, subject_bold in enumerate(bold[:subject_count]):
                mean = subject_bold.mean(axis=0, keepdims=True)
                std = subject_bold.std(axis=0, keepdims=True).clip(min=1e-6)
                normalized = (subject_bold - mean) / std
                self.samples.append({
                    "bold": normalized.T[..., None].astype(np.float32),
                    "adj": adj,
                    "scene": scene,
                    "subject": subject_index,
                    "nodes": adj.shape[0],
                })
        lengths = {sample["bold"].shape[1] for sample in self.samples}
        if len(lengths) != 1:
            raise ValueError(f"ACD MLP requires a common full-sequence length; got {sorted(lengths)}")
        self.timesteps = lengths.pop()
        self.by_nodes: dict[int, list[int]] = defaultdict(list)
        for index, sample in enumerate(self.samples):
            self.by_nodes[sample["nodes"]].append(index)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return self.samples[index]


def fold_split(fold: int, families: dict[int, list[str]]) -> dict[str, list[str]]:
    return memoryec_fold_split(fold, families)


def find_families() -> dict[int, list[str]]:
    families: dict[int, list[str]] = {family: [] for family in range(1, 10)}
    for path in sorted(PROCESSED_DIR.glob("Network*.npz")):
        family = base_network(path.stem)
        if family not in families:
            raise ValueError(f"Unexpected network family {family}: {path.name}")
        families[family].append(path.stem)
    missing = [family for family, scenes in families.items() if not scenes]
    if missing:
        raise FileNotFoundError(f"Missing processed families {missing} in {PROCESSED_DIR}")
    return families


def validate_splits(split: dict[str, list[str]]) -> None:
    sets = {name: set(scenes) for name, scenes in split.items()}
    if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
        raise AssertionError("Scene leakage between train/validation/test")
    if not all(sets.values()):
        raise AssertionError(f"Empty split: {split}")


def make_batches(
    dataset: SubjectDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> list[tuple[int, list[int]]]:
    rng = random.Random(seed)
    batches = []
    for nodes, indices in sorted(dataset.by_nodes.items()):
        indices = indices.copy()
        if shuffle:
            rng.shuffle(indices)
        batches.extend((nodes, indices[start : start + batch_size]) for start in range(0, len(indices), batch_size))
    if shuffle:
        rng.shuffle(batches)
    flattened = [index for _, batch in batches for index in batch]
    if sorted(flattened) != list(range(len(dataset))):
        raise AssertionError("Batch construction omitted or duplicated dataset samples")
    return batches


def collate(
    dataset: SubjectDataset,
    indices: list[int],
    device: torch.device,
    permute_rois: bool = False,
):
    samples = [dataset[index] for index in indices]
    nodes = samples[0]["nodes"]
    if any(sample["nodes"] != nodes for sample in samples):
        raise AssertionError("A batch contains mixed node counts")
    bold = torch.from_numpy(np.stack([sample["bold"] for sample in samples])).to(device)
    adjacency = np.stack([sample["adj"] for sample in samples])
    if permute_rois:
        permutations = [torch.randperm(nodes).numpy() for _ in samples]
        for batch_index, permutation in enumerate(permutations):
            bold[batch_index] = bold[batch_index, permutation]
            adjacency[batch_index] = adjacency[batch_index][permutation][:, permutation]
    receiver, sender = np.where(~np.eye(nodes, dtype=bool))
    labels = adjacency[:, sender, receiver].astype(np.int64)
    relations = torch.from_numpy(labels).to(device)
    return bold, relations, receiver, sender, samples


def build_args(
    timesteps: int,
    device: torch.device,
    prediction_steps: int,
    variance: float,
) -> argparse.Namespace:
    return argparse.Namespace(
        args=None,
        num_atoms=1,
        dims=1,
        timesteps=timesteps,
        encoder_hidden=256,
        decoder_hidden=256,
        edge_types=2,
        encoder_dropout=0.0,
        decoder_dropout=0.0,
        factor=True,
        skip_first=True,
        use_encoder=True,
        global_temp=False,
        unobserved=0,
        model_unobserved=0,
        shuffle_unobserved=False,
        test_time_adapt=False,
        num_tta_steps=0,
        prior=1.0,
        device=device,
        cuda=device.type == "cuda",
        hard=False,
        temp=0.5,
        decoder="mlp",
        prediction_steps=prediction_steps,
        var=variance,
        teacher_forcing=0.0,
    )


def relation_matrices(nodes: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    receiver, sender = np.where(~np.eye(nodes, dtype=bool))
    rel_rec = torch.as_tensor(np.eye(nodes, dtype=np.float32)[receiver], device=device)
    rel_send = torch.as_tensor(np.eye(nodes, dtype=np.float32)[sender], device=device)
    return rel_rec, rel_send


def score_model(encoder, dataset: SubjectDataset, batch_size: int, device: torch.device, seed: int):
    encoder.eval()
    subject_scores: dict[tuple[str, int], np.ndarray] = {}
    with torch.no_grad():
        for nodes, indices in make_batches(dataset, batch_size, False, seed):
            bold, _, receiver, sender, samples = collate(dataset, indices, device)
            rel_rec, rel_send = relation_matrices(nodes, device)
            logits = encoder(bold, rel_rec, rel_send)
            edge_probability = torch.softmax(logits, dim=-1)[..., 1].cpu().numpy()
            for index, sample in enumerate(samples):
                matrix = np.zeros((nodes, nodes), dtype=np.float32)
                matrix[sender, receiver] = edge_probability[index]
                subject_scores[(sample["scene"], sample["subject"])] = matrix
    return subject_scores


def validation_edge_bce(encoder, dataset: SubjectDataset, batch_size: int, device: torch.device, seed: int) -> float:
    encoder.eval()
    total_loss = 0.0
    total_edges = 0
    with torch.no_grad():
        for nodes, indices in make_batches(dataset, batch_size, False, seed):
            bold, relations, _, _, _ = collate(dataset, indices, device)
            rel_rec, rel_send = relation_matrices(nodes, device)
            edge_logits = encoder(bold, rel_rec, rel_send)
            binary_logits = edge_logits[..., 1] - edge_logits[..., 0]
            total_loss += float(F.binary_cross_entropy_with_logits(
                binary_logits, relations.float(), reduction="sum"
            ).item())
            total_edges += relations.numel()
    return total_loss / total_edges


def raw_metrics(target: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    mask = ~np.eye(target.shape[0], dtype=bool)
    labels = target[mask].astype(np.uint8)
    scores = probability[mask].astype(np.float64)
    return {
        "auroc": float(roc_auc_score(labels, scores)) if np.unique(labels).size > 1 else float("nan"),
        "auprc": float(average_precision_score(labels, scores)),
    }


def completed_fold_rows(run_path: Path, matrix_path: Path) -> list[dict]:
    completed = json.loads(run_path.read_text(encoding="utf-8"))
    rows = completed.get("test_scene_metrics")
    if rows is not None:
        return rows
    rows = []
    with np.load(matrix_path, allow_pickle=False) as matrices:
        for scene in completed["data_split"]["test"]:
            key = f"test__{scene}"
            if key not in matrices:
                raise RuntimeError(f"Completed fold matrix archive lacks {key}: {matrix_path}")
            with np.load(PROCESSED_DIR / f"{scene}.npz", allow_pickle=False) as archive:
                target = archive["adj"]
            probability = matrices[key]
            scene_info = completed["scene_information"]["test"][scene]
            rows.append({
                "nodes": int(probability.shape[0]),
                "subjects": int(scene_info["subjects"]),
                **raw_metrics(target, probability),
                "scene": scene,
                "network": base_network(scene),
                "fold": int(completed["fold"]),
                "seed": int(completed["seed"]),
            })
    completed["test_scene_metrics"] = rows
    run_path.write_text(json.dumps(completed, indent=2), encoding="utf-8")
    return rows


def aggregate_scene_predictions(
    dataset: SubjectDataset,
    scores: dict,
    split_name: str,
    include_subjects: bool,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    sample_lookup = {(sample["scene"], sample["subject"]): sample for sample in dataset.samples}
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    targets = {}
    for key, matrix in sorted(scores.items()):
        scene, _ = key
        grouped[scene].append(matrix)
        targets[scene] = sample_lookup[key]["adj"]
    matrices = {}
    rows = []
    for scene in sorted(grouped):
        mean_probability = np.mean(grouped[scene], axis=0, dtype=np.float64).astype(np.float32)
        np.fill_diagonal(mean_probability, 0.0)
        matrices[f"{split_name}__{scene}"] = mean_probability
        if include_subjects:
            subject_matrices = np.stack(grouped[scene]).astype(np.float32, copy=False)
            diagonal = np.arange(subject_matrices.shape[-1])
            subject_matrices[:, diagonal, diagonal] = 0.0
            matrices[f"{split_name}_subjects__{scene}"] = subject_matrices
        if split_name == "test":
            rows.append({
                "nodes": int(mean_probability.shape[0]),
                "subjects": len(grouped[scene]),
                **raw_metrics(targets[scene], mean_probability),
                "scene": scene,
                "network": base_network(scene),
            })
    return matrices, rows


def run_fold(fold: int, split: dict[str, list[str]], args: argparse.Namespace, seed_dir: Path) -> list[dict]:
    fold_dir = seed_dir / f"fold_{fold:02d}"
    run_path = fold_dir / "run.json"
    matrix_path = fold_dir / "ec_continuous.npz"
    checkpoint = seed_dir / f".fold_{fold:02d}_best_model.tmp.pt"
    latest_checkpoint = seed_dir / f".fold_{fold:02d}_latest_state.tmp.pt"
    if args.resume and run_path.is_file() and matrix_path.is_file():
        rows = completed_fold_rows(run_path, matrix_path)
        retained_checkpoint = fold_dir / "best_model.pt"
        if args.save_checkpoint and checkpoint.is_file() and not retained_checkpoint.exists():
            checkpoint.replace(retained_checkpoint)
        latest_checkpoint.unlink(missing_ok=True)
        if not args.save_checkpoint:
            checkpoint.unlink(missing_ok=True)
        print(f"seed={args.seed} fold={fold} already complete; skipping", flush=True)
        return rows

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    validate_splits(split)
    sample_limit = 1 if args.smoke_test else None
    datasets = {name: SubjectDataset(scenes, sample_limit) for name, scenes in split.items()}
    train_data, val_data, test_data = (datasets[name] for name in ("train", "val", "test"))
    lengths = {dataset.timesteps for dataset in datasets.values()}
    if len(lengths) != 1:
        raise ValueError(f"Fold {fold} has inconsistent full-sequence lengths: {lengths}")
    timesteps = lengths.pop()
    device = torch.device(f"cuda:{args.gpu_id}")
    torch.cuda.set_device(device)
    model_args = build_args(timesteps, device, args.prediction_steps, args.variance)
    encoder = MLPEncoder(
        model_args, timesteps, args.hidden_dim, model_args.edge_types,
        do_prob=0.0, factor=True,
    ).to(device)
    decoder = MLPDecoder(
        model_args, 1, model_args.edge_types, args.hidden_dim, args.hidden_dim,
        args.hidden_dim, do_prob=0.0, skip_first=model_args.skip_first,
    ).to(device)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay, gamma=args.gamma)
    fold_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    trained_node_counts = set()
    start_epoch = 0
    signature = simulation_resume_signature(args)
    if args.resume and latest_checkpoint.is_file():
        state = torch.load(latest_checkpoint, map_location="cpu", weights_only=False)
        if state.get("signature") != signature:
            raise ValueError(
                f"Resume settings differ from saved fold {fold} state. "
                "Use the original training arguments or a new output directory."
            )
        encoder.load_state_dict(state["encoder"])
        decoder.load_state_dict(state["decoder"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["completed_epoch"])
        best_val = float(state["best_val"])
        best_epoch = int(state["best_epoch"])
        epochs_without_improvement = int(state["epochs_without_improvement"])
        trained_node_counts = set(state["trained_node_counts"])
        restore_rng_state(state["rng_state"])
        if checkpoint.is_file():
            saved_best = torch.load(checkpoint, map_location=device, weights_only=False)
            if int(saved_best.get("epoch", -1)) > best_epoch:
                best_epoch = int(saved_best["epoch"])
                best_val = float(saved_best["val_loss"])
                epochs_without_improvement = max(0, start_epoch - best_epoch)
        if args.early_stopping and epochs_without_improvement >= args.patience:
            start_epoch = args.epochs
        print(
            f"seed={args.seed} fold={fold} resuming at epoch={start_epoch + 1} "
            f"best_epoch={best_epoch} best_val_loss={best_val:.6f}",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs):
        encoder.train()
        decoder.train()
        for _, indices in make_batches(train_data, args.batch_size, True, args.seed + epoch):
            bold, relations, receiver, sender, _ = collate(train_data, indices, device, permute_rois=True)
            nodes = bold.shape[1]
            trained_node_counts.add(nodes)
            model_args.num_atoms = nodes
            rel_rec, rel_send = relation_matrices(nodes, device)
            optimizer.zero_grad(set_to_none=True)
            losses, _, _, _ = forward_pass_and_eval(
                model_args, encoder, decoder, bold, relations, rel_rec, rel_send,
                hard=False,
            )
            losses["loss"].backward()
            optimizer.step()
        scheduler.step()

        encoder.eval()
        decoder.eval()
        val_losses = []
        with torch.no_grad():
            for _, indices in make_batches(val_data, args.batch_size, False, args.seed):
                bold, relations, _, _, _ = collate(val_data, indices, device)
                nodes = bold.shape[1]
                model_args.num_atoms = nodes
                rel_rec, rel_send = relation_matrices(nodes, device)
                losses, _, _, _ = forward_pass_and_eval(
                    model_args, encoder, decoder, bold, relations, rel_rec, rel_send,
                    hard=True, testing=True,
                )
                val_losses.append(float(losses["loss"].item()))
        val_loss = float(np.mean(val_losses))
        if (epoch + 1) % 100 == 0:
            print(f"fold={fold} epoch={epoch + 1}/{args.epochs} val_loss={val_loss:.6f}", flush=True)
        should_stop = False
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            atomic_torch_save({
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "epoch": best_epoch,
                "val_loss": best_val,
            }, checkpoint)
        else:
            epochs_without_improvement += 1
            if args.early_stopping and epochs_without_improvement >= args.patience:
                should_stop = True
        atomic_torch_save({
            "encoder": encoder.state_dict(),
            "decoder": decoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "completed_epoch": epoch + 1,
            "best_val": best_val,
            "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "trained_node_counts": sorted(trained_node_counts),
            "rng_state": capture_rng_state(),
            "signature": signature,
        }, latest_checkpoint)
        if should_stop:
            print(
                f"fold={fold} early_stop epoch={epoch + 1} "
                f"best_epoch={best_epoch} best_val_loss={best_val:.6f} "
                f"patience={args.patience}",
                flush=True,
            )
            break

    best = torch.load(checkpoint, map_location=device, weights_only=False)
    encoder.load_state_dict(best["encoder"])
    val_bce_at_best = validation_edge_bce(
        encoder, val_data, args.batch_size, device, args.seed
    )
    val_scores = score_model(encoder, val_data, args.batch_size, device, args.seed)
    test_scores = score_model(encoder, test_data, args.batch_size, device, args.seed)
    test_node_counts = {matrix.shape[0] for matrix in test_scores.values()}
    if args.smoke_test:
        if len(trained_node_counts) < 2:
            raise AssertionError(f"Smoke test did not train across multiple node counts: {trained_node_counts}")
        if not test_node_counts:
            raise AssertionError("Smoke test produced no test predictions")
    val_matrices, _ = aggregate_scene_predictions(
        val_data, val_scores, "validation", args.save_subject_probabilities
    )
    test_matrices, rows = aggregate_scene_predictions(
        test_data, test_scores, "test", args.save_subject_probabilities
    )
    for row in rows:
        row["fold"] = fold
        row["seed"] = args.seed
        print(
            f"seed={args.seed} fold={fold} scene={row['scene']} "
            f"AUROC={row['auroc']:.6f} AUPRC={row['auprc']:.6f}",
            flush=True,
        )
    np.savez_compressed(fold_dir / "ec_continuous.npz", **val_matrices, **test_matrices)
    scene_information = {}
    for name, dataset, scenes in (
        ("train", train_data, split["train"]),
        ("validation", val_data, split["val"]),
        ("test", test_data, split["test"]),
    ):
        scene_information[name] = {}
        for scene in scenes:
            samples = [sample for sample in dataset.samples if sample["scene"] == scene]
            scene_information[name][scene] = {
                "subjects": len(samples),
                "nodes": int(samples[0]["nodes"]) if samples else None,
            }
    with (fold_dir / "run.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "seed": args.seed,
            "fold": fold,
            "data_split": split,
            "scene_information": scene_information,
            "roi_counts": {name: sorted(dataset.by_nodes) for name, dataset in datasets.items()},
            "full_sequence_length": timesteps,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val,
            "validation_loss_definition": "ACD Gaussian NLL + latent KL; minimized for checkpoint selection",
            "validation_bce_at_best_epoch": val_bce_at_best,
            "validation_bce_definition": "MemoryEC masked directed-edge BCE on raw logits; reported only, does not select checkpoint",
            "early_stopping": args.early_stopping,
            "patience": args.patience if args.early_stopping else None,
            "training_parameters": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "hidden_dim": args.hidden_dim,
                "learning_rate": args.learning_rate,
                "lr_decay": args.lr_decay,
                "gamma": args.gamma,
                "prediction_steps": args.prediction_steps,
                "decoder_variance": args.variance,
                "optimizer": "Adam",
            },
            "shared_encoder_decoder": True,
            "trained_node_counts": sorted(trained_node_counts),
            "test_node_counts": sorted(test_node_counts),
            "test_scene_metrics": rows,
            "thresholding": False,
        }, handle, indent=2)
    if args.save_checkpoint:
        shutil.move(str(checkpoint), str(fold_dir / "best_model.pt"))
    else:
        checkpoint.unlink(missing_ok=True)
    latest_checkpoint.unlink(missing_ok=True)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, 10), help="Run one fold; default runs all nine rotations.")
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA device index. A CUDA GPU is required.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=500, help="Maximum training epochs (1-500).")
    parser.add_argument("--early-stopping", action="store_true", help="Stop when ACD validation loss has not improved for the patience window.")
    parser.add_argument("--patience", type=int, default=50, help="Validation epochs without improvement before stopping.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--prediction-steps", type=int, default=10)
    parser.add_argument("--variance", type=float, default=0.5, help="Gaussian decoder variance; 0.5 matches the scale of standardized MemoryEC BOLD sequences.")
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--lr-decay", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--save-checkpoint", action="store_true", help="Retain the selected best model in each fold directory.")
    parser.add_argument("--save-subject-probabilities", action="store_true", help="Include per-scene subject matrices as 3D arrays in each fold NPZ.")
    parser.add_argument("--smoke-test", action="store_true", help="Run one tiny epoch and validate shared-model multi-node batches and split isolation.")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted folds from the latest epoch state and skip completed folds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("ACD simulation experiments require a CUDA-enabled GPU; CUDA is unavailable.")
    if args.gpu_id < 0 or args.gpu_id >= torch.cuda.device_count():
        raise ValueError(f"Invalid --gpu-id {args.gpu_id}; available CUDA devices: {torch.cuda.device_count()}.")
    if not 1 <= args.epochs <= 500:
        raise ValueError("--epochs must be between 1 and 500.")
    if args.patience < 1:
        raise ValueError("--patience must be at least 1.")
    if args.smoke_test:
        args.fold = args.fold or 4
        args.epochs = 1
        args.batch_size = 2
    families = find_families()
    folds = [args.fold] if args.fold else list(range(1, 10))
    seed_dir = args.output / f"seed_{args.seed}"
    if seed_dir.exists() and any(seed_dir.iterdir()) and not args.resume:
        raise FileExistsError(
            f"Refusing to overwrite existing seed results: {seed_dir}. "
            "Pass --resume to continue or choose a new --output directory."
        )
    seed_dir.mkdir(parents=True, exist_ok=True)
    families_by_scene = {scene: base_network(scene) for scenes in families.values() for scene in scenes}
    config = {
        "protocol": "MemoryEC simulation nine-fold network-family rotation",
        "seed": args.seed,
        "folds": folds,
        "training_parameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "learning_rate": args.learning_rate,
            "lr_decay": args.lr_decay,
            "gamma": args.gamma,
            "prediction_steps": args.prediction_steps,
            "decoder_variance": args.variance,
            "edge_types": 2,
            "skip_first": True,
            "device": f"cuda:{args.gpu_id}",
            "early_stopping": args.early_stopping,
            "patience": args.patience if args.early_stopping else None,
            "save_checkpoint": args.save_checkpoint,
            "save_subject_probabilities": args.save_subject_probabilities,
        },
        "checkpoint_selection": "minimum ACD validation objective (Gaussian NLL + latent KL); test metrics are never used",
        "resume": "--resume restores the latest completed epoch, optimizer, scheduler, early-stopping state, and RNG state",
        "validation_comparison": "MemoryEC-equivalent directed-edge BCE is also recorded at the selected ACD checkpoint, without affecting selection",
        "evaluation": {
            "aggregation": "mean subject-level probability matrices per scene",
            "probability": "softmax over ACD edge logits; type 0 is the skipped no-edge type and positive class index 1 is P(edge)",
            "edge_direction": "source -> target; rel_send selects source and rel_rec selects target",
            "metrics": ["AUROC", "AUPRC"],
            "diagonal": "excluded from metrics and set to zero in saved matrices",
            "thresholding": False,
        },
        "scene_network_family": families_by_scene,
        "splits": {str(fold): fold_split(fold, families) for fold in range(1, 10)},
    }
    config_path = seed_dir / "config.json"
    if not config_path.exists():
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
    all_rows = []
    for fold in folds:
        split = fold_split(fold, families)
        validate_splits(split)
        print(
            f"fold={fold}: train_families={sorted({base_network(s) for s in split['train']})}; "
            f"val_families={sorted({base_network(s) for s in split['val']})}; test_family={fold}",
            flush=True,
        )
        all_rows.extend(run_fold(fold, split, args, seed_dir))
    if all_rows:
        metrics_path = seed_dir / "all_scene_metrics.csv"
        merged_rows = {}
        if args.resume and metrics_path.is_file():
            with metrics_path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    merged_rows[(int(row["seed"]), int(row["fold"]), row["scene"])] = row
        for row in all_rows:
            merged_rows[(int(row["seed"]), int(row["fold"]), row["scene"])] = row
        ordered_rows = [merged_rows[key] for key in sorted(merged_rows)]
        with metrics_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ordered_rows[0]))
            writer.writeheader()
            writer.writerows(ordered_rows)
    if args.smoke_test:
        print("SMOKE TEST PASSED: one encoder/decoder trained and inferred multiple node counts; split isolation verified.", flush=True)


if __name__ == "__main__":
    main()
