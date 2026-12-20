"""Within-network F-SRNGC structure recovery on the MemoryEC MTLnet dataset."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[2]
for path in (REPO_ROOT, BASE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from MemoryEC.data.real.loader import load_mtlnet
from run_memoryec_simulation import (
    PARAMETER_CANDIDATES,
    fit_candidate,
    full_data_info_shap,
    make_subject_split,
    prepare_split,
    resolve_device,
)


SEEDS = (42, 1234, 2024)
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs" / "mtlnet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sides", nargs="+", choices=("left", "right"), default=["left", "right"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--importance-batch-size", type=int, default=256)
    parser.add_argument("--parameter-limit", type=int, default=len(PARAMETER_CANDIDATES))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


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


def evaluate(reference: np.ndarray, score: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    mask = ~np.eye(reference.shape[0], dtype=bool)
    labels = reference[mask].astype(np.uint8)
    values = score[mask].astype(np.float64)
    return {
        "auroc": float(roc_auc_score(labels, values)) if np.unique(labels).size > 1 else float("nan"),
        "auprc": float(average_precision_score(labels, values)),
    }


def load_side(side: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    data = load_mtlnet(side)
    bold = np.asarray(data["bold"], dtype=np.float32)
    lengths = np.asarray(data["lengths"], dtype=np.int64)
    if bold.ndim != 3 or bold.shape[-1] != 7:
        raise ValueError(f"Expected MTLnet {side} BOLD [subjects,time,7], got {bold.shape}")
    if lengths.shape != (len(bold),) or np.any(lengths != bold.shape[1]):
        raise ValueError(f"MTLnet {side} requires equal full sequence lengths, got {lengths.tolist()}")
    if data["adj"].shape != (bold.shape[-1], bold.shape[-1]):
        raise ValueError(f"MTLnet {side} adjacency does not match BOLD nodes")
    if not np.isfinite(bold).all():
        raise ValueError(f"MTLnet {side} BOLD contains non-finite values")
    return bold, data


def run_side(
    side: str,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    side_dir = args.output_dir / f"seed_{seed}" / side
    run_path = side_dir / "run.json"
    matrix_path = side_dir / "ec_continuous.npz"
    if args.resume and run_path.is_file() and matrix_path.is_file():
        print(f"[{side} seed={seed}] already complete; skipping", flush=True)
        return json.loads(run_path.read_text(encoding="utf-8"))

    started = time.time()
    bold, data = load_side(side)
    train_ids, val_ids = make_subject_split(len(bold), seed)
    train_dataset, val_dataset, normalized = prepare_split(
        bold, train_ids, val_ids, args.lag
    )
    candidates = PARAMETER_CANDIDATES[:args.parameter_limit]
    print(
        f"[{side} seed={seed}] subjects={len(bold)} train={len(train_ids)} "
        f"val={len(val_ids)} time={bold.shape[1]} nodes={bold.shape[2]} "
        f"lag={args.lag} device={device}",
        flush=True,
    )

    best_model = None
    best_details = None
    candidate_results = []
    for index, params in enumerate(candidates, start=1):
        model, details = fit_candidate(
            train_dataset,
            val_dataset,
            bold.shape[2],
            args.lag,
            params,
            args,
            seed,
            device,
            f"MTLnet_{side} seed={seed} config={index}/{len(candidates)}",
        )
        candidate_results.append(details)
        if (
            best_details is None
            or details["best_val_prediction_mse"]
            < best_details["best_val_prediction_mse"]
        ):
            best_model = model
            best_details = {**details, "selected_candidate": index}

    score = full_data_info_shap(
        best_model,
        normalized,
        args.lag,
        args.importance_batch_size,
        device,
    ).astype(np.float64, copy=False)
    if score.shape != (7, 7) or not np.isfinite(score).all():
        raise ValueError(f"Unexpected MTLnet {side} score matrix: {score.shape}")
    if not np.allclose(np.diag(score), 0.0):
        raise ValueError(f"MTLnet {side} score diagonal is not zero")
    metrics = evaluate(np.asarray(data["adj"], dtype=np.uint8), score)

    side_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(matrix_path, **{side: score})
    if args.save_checkpoint:
        torch.save({
            "model_state": best_model.state_dict(),
            "model": "ResidualMLP",
            "nodes": int(bold.shape[2]),
            "lag": args.lag,
            "selected_parameters": best_details["parameters"],
            "seed": seed,
            "side": side,
        }, side_dir / "best_model.pt")

    result = {
        "dataset": "MTLnet",
        "side": side,
        "seed": seed,
        "experiment_type": "within-network group structure recovery, not independent-subject testing",
        "subjects": int(len(bold)),
        "train_subject_indices": train_ids.tolist(),
        "validation_subject_indices": val_ids.tolist(),
        "train_subject_ids": data["subject_ids"][train_ids].astype(int).tolist(),
        "validation_subject_ids": data["subject_ids"][val_ids].astype(int).tolist(),
        "subject_ids": data["subject_ids"].astype(int).tolist(),
        "roi_names": data["roi_names"].astype(str).tolist(),
        "timepoints": int(bold.shape[1]),
        "nodes": int(bold.shape[2]),
        "lag": args.lag,
        "model": "official SRNGC ResidualMLP",
        "penalty": "F-SRNGC / Fast_Shap (one Rademacher random projection)",
        "best_epoch": best_details["best_epoch"],
        "best_validation_prediction_mse": best_details["best_val_prediction_mse"],
        "selected_candidate": best_details["selected_candidate"],
        "selected_parameters": best_details["parameters"],
        "candidate_validation_losses": [
            item["best_val_prediction_mse"] for item in candidate_results
        ],
        "selection_metric": "validation one-step prediction MSE only",
        "reference_graph_used_for_training_or_selection": False,
        "full_data_info_shap_samples": int(len(bold) * (bold.shape[1] - args.lag)),
        "score_direction": "matrix[source,target], converted from official graph[target,source]",
        "lag_aggregation": "native SRNGC max over lag after [target,lag,source] reshape",
        "aggregation": "empirical Info-Shap over all subjects after validation-only model selection",
        "threshold": None,
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "runtime_seconds": time.time() - started,
    }
    write_json(run_path, result)
    print(
        f"[{side} seed={seed}] AUROC={metrics['auroc']:.4f} "
        f"AUPRC={metrics['auprc']:.4f} best_epoch={best_details['best_epoch']} "
        f"val_mse={best_details['best_val_prediction_mse']:.7g} "
        f"runtime={result['runtime_seconds']:.1f}s",
        flush=True,
    )
    del best_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def config(args: argparse.Namespace, device: torch.device) -> dict:
    return {
        "dataset": "MTLnet",
        "protocol": "within-network; left and right hemispheres trained independently",
        "seeds": list(args.seeds),
        "sides": list(args.sides),
        "subject_split": "70/30 by seed; 23 subjects become 16 train and 7 validation",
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
        "full_data_info_shap": True,
        "edge_direction": "saved continuous matrix[source,target]",
        "lag_aggregation": "native SRNGC max over lag; no second aggregation",
        "reference_graph_used_for_training_or_selection": False,
        "thresholding": None,
        "save_checkpoint": args.save_checkpoint,
        "device": str(device),
    }


def main() -> None:
    args = parse_args()
    if args.lag < 1 or args.max_epochs < 1 or args.patience < 1:
        raise ValueError("lag, max-epochs, and patience must be positive")
    if args.parameter_limit < 1 or args.parameter_limit > len(PARAMETER_CANDIDATES):
        raise ValueError(f"parameter-limit must be in 1..{len(PARAMETER_CANDIDATES)}")
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    expected_config = config(args, device)
    if config_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"Refusing to overwrite existing experiment: {args.output_dir}; "
                "pass --resume to continue"
            )
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        comparable_keys = set(expected_config) - {"device", "save_checkpoint"}
        if ({key: saved[key] for key in comparable_keys}
                != {key: expected_config[key] for key in comparable_keys}):
            raise ValueError("Resume arguments differ from the existing MTLnet config")
    else:
        write_json(config_path, expected_config)

    rows = []
    for seed in args.seeds:
        for side in args.sides:
            rows.append(run_side(side, seed, args, device))
        seed_rows = [row for row in rows if row["seed"] == seed]
        write_csv(args.output_dir / f"seed_{seed}" / "all_hemisphere_metrics.csv", seed_rows)
    write_csv(args.output_dir / "all_metrics.csv", rows)


if __name__ == "__main__":
    main()
