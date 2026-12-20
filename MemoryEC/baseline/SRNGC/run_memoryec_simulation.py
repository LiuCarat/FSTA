"""Within-network F-SRNGC experiments on MemoryEC processed simulations."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[2]
MEMORYEC_ROOT = BASE_DIR.parents[1]
PROCESSED_DIR = MEMORYEC_ROOT / "data" / "simulation" / "processed"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs" / "simulation"

sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(REPO_ROOT))

from model.imp_measure import Shapley_Value
from model.models import ResidualMLP
from model.penalty import Shapley_Penalty
from MemoryEC.utils.general import normalize_per_roi, set_seed, zero_diagonal


SEEDS = (42, 1234, 2024)
# A compact, fixed subset of the official simulation search space. Selection is
# exclusively by validation one-step prediction MSE; no graph labels are used.
PARAMETER_CANDIDATES = (
    {"lr": 5e-4, "hidden_dim": 50, "layers": 2, "dropout": 0.1,
     "ind_lambda": 1e-4, "int_lambda": 1e-4, "weight_decay": 1e-5},
    {"lr": 1e-3, "hidden_dim": 50, "layers": 2, "dropout": 0.1,
     "ind_lambda": 1e-3, "int_lambda": 1e-3, "weight_decay": 1e-5},
    {"lr": 1e-3, "hidden_dim": 100, "layers": 2, "dropout": 0.1,
     "ind_lambda": 1e-3, "int_lambda": 1e-3, "weight_decay": 1e-5},
    {"lr": 5e-4, "hidden_dim": 50, "layers": 3, "dropout": 0.2,
     "ind_lambda": 1e-2, "int_lambda": 1e-2, "weight_decay": 1e-5},
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", help="Scene names; default: all processed scenes")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--importance-batch-size", type=int, default=256)
    parser.add_argument("--parameter-limit", type=int, default=len(PARAMETER_CANDIDATES),
                        help="Limit candidates for smoke tests; full runs use all candidates")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def available_scenes() -> list[str]:
    return sorted(path.stem for path in PROCESSED_DIR.glob("Network*.npz"))


def load_bold(scene: str) -> np.ndarray:
    path = PROCESSED_DIR / f"{scene}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        bold = np.asarray(data["bold"], dtype=np.float32)
    if bold.ndim != 3:
        raise ValueError(f"Expected {scene} BOLD [subjects,time,nodes], got {bold.shape}")
    if not np.isfinite(bold).all():
        raise ValueError(f"Non-finite BOLD values in {scene}")
    return bold


def load_adjacency_for_evaluation(scene: str, nodes: int) -> np.ndarray:
    with np.load(PROCESSED_DIR / f"{scene}.npz", allow_pickle=False) as data:
        adjacency = np.asarray(data["adj"], dtype=np.uint8)
    if adjacency.shape != (nodes, nodes):
        raise ValueError(f"Unexpected adjacency shape for {scene}: {adjacency.shape}")
    return adjacency


def make_subject_split(subjects: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.random.default_rng(seed).permutation(subjects)
    train_count = int(0.7 * subjects)
    return np.sort(order[:train_count]), np.sort(order[train_count:])


def lagged_samples(series: torch.Tensor, lag: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert independent [subjects,time,nodes] sequences without concatenation."""
    subject_count, time_count, nodes = series.shape
    if time_count <= lag:
        raise ValueError(f"Time length {time_count} must exceed lag {lag}")
    windows = torch.stack(
        [series[:, start:start + lag, :] for start in range(time_count - lag)], dim=1
    )
    inputs = windows.reshape(subject_count * (time_count - lag), lag * nodes).contiguous()
    outputs = series[:, lag:, :].reshape(subject_count * (time_count - lag), nodes).contiguous()
    return inputs, outputs


def prepare_split(bold: np.ndarray, train_ids: np.ndarray, val_ids: np.ndarray, lag: int):
    normalized = normalize_per_roi(torch.from_numpy(bold))
    train_x, train_y = lagged_samples(normalized[train_ids], lag)
    val_x, val_y = lagged_samples(normalized[val_ids], lag)
    return TensorDataset(train_x, train_y), TensorDataset(val_x, val_y), normalized


def build_model(nodes: int, lag: int, params: dict, device: torch.device) -> ResidualMLP:
    return ResidualMLP(
        input_dim=nodes * lag,
        output_dim=nodes,
        layers=params["layers"],
        hidden_dim=params["hidden_dim"],
        dropout=params["dropout"],
    ).to(device)


def fit_candidate(
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    nodes: int,
    lag: int,
    params: dict,
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
    label: str,
) -> tuple[ResidualMLP, dict]:
    set_seed(seed)
    model = build_model(nodes, lag, params, device)
    penalty = Shapley_Penalty(
        num_proj=1, approx=True, individual_effect_only=False, device=device
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    started = time.time()

    print(f"    {label}: start candidate {params}", flush=True)
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device).detach().requires_grad_(True)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x_batch)
            prediction_loss = torch.nn.functional.mse_loss(prediction, y_batch)
            individual, interaction = penalty(model, x_batch)
            loss = prediction_loss + params["ind_lambda"] * individual + params["int_lambda"] * interaction
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss = 0.0
        total_count = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                batch_loss = torch.nn.functional.mse_loss(model(x_batch), y_batch)
                total_loss += float(batch_loss) * x_batch.shape[0]
                total_count += x_batch.shape[0]
        val_loss = total_loss / total_count
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % args.log_every == 0:
            print(
                f"    {label}: epoch={epoch}/{args.max_epochs} val_mse={val_loss:.7g} "
                f"best={best_loss:.7g}@{best_epoch}", flush=True
            )
        if stale_epochs >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("No finite validation checkpoint was produced")
    model.load_state_dict(best_state)
    details = {
        "best_epoch": best_epoch,
        "best_val_prediction_mse": best_loss,
        "epochs_run": epoch,
        "training_seconds": time.time() - started,
        "parameters": params,
    }
    print(
        f"    {label}: candidate done best_epoch={best_epoch} "
        f"val_mse={best_loss:.7g} elapsed={details['training_seconds']:.1f}s", flush=True
    )
    return model, details


def full_data_info_shap(
    model: ResidualMLP,
    normalized_bold: torch.Tensor,
    lag: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Run official Info-Shap on all subjects, matching its lag-wise max rule."""
    all_x, _ = lagged_samples(normalized_bold, lag)
    loader = DataLoader(TensorDataset(all_x, torch.zeros(len(all_x))), batch_size=batch_size)
    importance = Shapley_Value(individual_effect_only=False, device=device)
    model.eval()
    total = None
    count = 0
    for x_batch, _ in loader:
        x_batch = x_batch.to(device).detach().requires_grad_(True)
        prediction = model(x_batch)
        batch_importance = importance.cal_shapley_value(prediction, x_batch).detach().cpu()
        weighted = batch_importance * x_batch.shape[0]
        total = weighted if total is None else total + weighted
        count += x_batch.shape[0]
    if total is None:
        raise RuntimeError("No full-scene lagged samples available for Info-Shap")

    target_source_lagflat = (total / count).numpy()
    nodes = normalized_bold.shape[-1]
    if target_source_lagflat.shape != (nodes, nodes * lag):
        raise ValueError(f"Unexpected native Info-Shap shape: {target_source_lagflat.shape}")
    # This mirrors SRNGC utils.cls_performance.cls_metrics: reshape [target,lag,source], max over lag.
    target_lag_source = target_source_lagflat.reshape(nodes, lag, nodes)
    graph_target_source = target_lag_source.max(axis=1)
    # Convert official graph[target,source] to MemoryEC adj[source,target].
    return zero_diagonal(graph_target_source.T)


def evaluate_scene(adjacency_source_target: np.ndarray, score_source_target: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    mask = ~np.eye(adjacency_source_target.shape[0], dtype=bool)
    labels = adjacency_source_target[mask].astype(np.uint8)
    scores = score_source_target[mask].astype(np.float64)
    return {
        "auroc": float(roc_auc_score(labels, scores)) if np.unique(labels).size > 1 else float("nan"),
        "auprc": float(average_precision_score(labels, scores)),
    }


def write_json(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, allow_nan=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def network_name(scene: str) -> str:
    match = re.match(r"(Network\d+)", scene)
    return match.group(1) if match else scene


def run_scene(scene: str, seed: int, args: argparse.Namespace, device: torch.device) -> dict:
    started = time.time()
    bold = load_bold(scene)
    train_ids, val_ids = make_subject_split(bold.shape[0], seed)
    train_dataset, val_dataset, normalized = prepare_split(bold, train_ids, val_ids, args.lag)
    candidates = PARAMETER_CANDIDATES[:args.parameter_limit]
    if not candidates:
        raise ValueError("--parameter-limit must be at least 1")
    scene_dir = args.output_dir / f"seed_{seed}" / scene
    scene_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[{scene} seed={seed}] subjects={bold.shape[0]} train={len(train_ids)} "
        f"val={len(val_ids)} time={bold.shape[1]} nodes={bold.shape[2]} lag={args.lag} "
        f"device={device}", flush=True
    )
    best_model = None
    best_details = None
    candidate_results = []
    for index, params in enumerate(candidates, start=1):
        model, details = fit_candidate(
            train_dataset, val_dataset, bold.shape[2], args.lag, params,
            args, seed, device, f"{scene} seed={seed} config={index}/{len(candidates)}",
        )
        candidate_results.append(details)
        if best_details is None or details["best_val_prediction_mse"] < best_details["best_val_prediction_mse"]:
            best_model = model
            best_details = {**details, "selected_candidate": index}

    score = full_data_info_shap(
        best_model, normalized, args.lag, args.importance_batch_size, device
    )
    adjacency = load_adjacency_for_evaluation(scene, bold.shape[-1])
    metrics = evaluate_scene(adjacency, score)
    np.savez_compressed(scene_dir / "ec_continuous.npz", **{scene: score.astype(np.float64)})
    result = {
        "scene": scene,
        "network": network_name(scene),
        "seed": seed,
        "subjects": int(bold.shape[0]),
        "train_subjects": train_ids.tolist(),
        "validation_subjects": val_ids.tolist(),
        "timepoints": int(bold.shape[1]),
        "nodes": int(bold.shape[2]),
        "lag": args.lag,
        "model": "ResidualMLP",
        "penalty": "F-SRNGC / Fast_Shap (one random projection)",
        "best_epoch": best_details["best_epoch"],
        "best_validation_prediction_mse": best_details["best_val_prediction_mse"],
        "selected_candidate": best_details["selected_candidate"],
        "selected_parameters": best_details["parameters"],
        "candidate_validation_losses": [item["best_val_prediction_mse"] for item in candidate_results],
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "full_scene_info_shap_samples": int(bold.shape[0] * (bold.shape[1] - args.lag)),
        "score_direction": "adj[source,target]; derived by transposing official graph[target,source]",
        "lag_aggregation": "native SRNGC evaluation rule: max over lag after [target,lag,source] reshape",
        "threshold": None,
        "runtime_seconds": time.time() - started,
        **metrics,
    }
    write_json(scene_dir / "run.json", result)
    print(
        f"[{scene} seed={seed}] AUROC={metrics['auroc']:.4f} "
        f"AUPRC={metrics['auprc']:.4f} best_epoch={best_details['best_epoch']} "
        f"val_mse={best_details['best_val_prediction_mse']:.7g} "
        f"runtime={result['runtime_seconds']:.1f}s", flush=True
    )
    del best_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    args = parse_args()
    if args.max_epochs < 1 or args.patience < 1:
        raise ValueError("max-epochs and patience must be positive")
    if args.parameter_limit < 1 or args.parameter_limit > len(PARAMETER_CANDIDATES):
        raise ValueError(f"parameter-limit must be in 1..{len(PARAMETER_CANDIDATES)}")
    device = resolve_device(args.device)
    scenes = args.scenes or available_scenes()
    unknown = sorted(set(scenes) - set(available_scenes()))
    if unknown:
        raise ValueError(f"Unknown processed scenes: {unknown}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for seed in args.seeds:
        seed_dir = args.output_dir / f"seed_{seed}"
        config = {
            "seed": seed,
            "protocol": "within-network per-scene; subjects split 42/18 by seed",
            "seeds": list(args.seeds),
            "scenes": scenes,
            "model": "official SRNGC ResidualMLP",
            "penalty": "F-SRNGC Fast_Shap, one Rademacher random projection",
            "lag": args.lag,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "optimizer": "Adam",
            "batch_size": args.batch_size,
            "importance_batch_size": args.importance_batch_size,
            "parameter_candidates": list(PARAMETER_CANDIDATES[:args.parameter_limit]),
            "selection_metric": "validation one-step prediction MSE only",
            "input_normalization": "MemoryEC per-subject, per-ROI temporal z-score",
            "full_scene_info_shap": True,
            "edge_direction": "saved continuous matrix adj[source,target]",
            "lag_aggregation": "native SRNGC max over lag; no second aggregation",
            "thresholding": None,
            "device": str(device),
        }
        write_json(seed_dir / "config.json", config)
        for scene in scenes:
            all_rows.append(run_scene(scene, seed, args, device))
        seed_rows = [row for row in all_rows if row["seed"] == seed]
        write_csv(seed_dir / "all_scene_metrics.csv", seed_rows)
        macro_rows = []
        for network in sorted({row["network"] for row in seed_rows}):
            subset = [row for row in seed_rows if row["network"] == network]
            macro_rows.append({
                "network": network,
                "seed": seed,
                "scene_count": len(subset),
                "auroc_macro": float(np.nanmean([row["auroc"] for row in subset])),
                "auprc_macro": float(np.nanmean([row["auprc"] for row in subset])),
            })
        write_csv(seed_dir / "network_macro_metrics.csv", macro_rows)


if __name__ == "__main__":
    main()
