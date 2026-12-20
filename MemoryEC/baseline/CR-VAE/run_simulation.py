"""Run target-specific CR-VAE experiments on MemoryEC simulation scenes."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


CRVAE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CRVAE_DIR.parents[2]
MEMORYEC_ROOT = CRVAE_DIR.parents[1]
PROCESSED_DIR = MEMORYEC_ROOT / "data" / "simulation" / "processed"
DEFAULT_OUTPUT_DIR = CRVAE_DIR / "outputs" / "simulation"
DEFAULT_SEEDS = (1234, 42, 2024)

sys.path.insert(0, str(CRVAE_DIR))
sys.path.insert(0, str(REPO_ROOT))

from models.cgru_error import CRVAE, train_phase1
from MemoryEC.utils.general import adaptive_threshold, directed_metrics, zero_diagonal


METRICS = (
    "precision", "recall", "directed_f1", "accuracy", "shd", "auprc", "auroc",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def load_scene(scene: str) -> tuple[np.ndarray, np.ndarray]:
    path = PROCESSED_DIR / f"{scene}.npz"
    with np.load(path, allow_pickle=False) as archive:
        bold = np.asarray(archive["bold"], dtype=np.float32)
        adjacency = np.asarray(archive["adj"], dtype=np.uint8)
    if bold.ndim != 3 or adjacency.shape != (bold.shape[-1], bold.shape[-1]):
        raise ValueError(f"Unexpected data shapes for {scene}: {bold.shape}, {adjacency.shape}")
    return bold, adjacency


def normalize_per_subject_roi(bold: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    mean = bold.mean(axis=1, keepdims=True)
    standard_deviation = bold.std(axis=1, keepdims=True).clip(min=epsilon)
    return (bold - mean) / standard_deviation


def evaluate(score: np.ndarray, target: np.ndarray, ratio: float) -> tuple[float, np.ndarray, dict]:
    score = zero_diagonal(score)
    threshold = adaptive_threshold(score, ratio)
    off_diagonal = score[~np.eye(score.shape[0], dtype=bool)]
    if np.min(off_diagonal) == np.max(off_diagonal):
        threshold = float(np.nextafter(np.max(off_diagonal), np.inf))
    binary = (score >= threshold).astype(np.uint8)
    np.fill_diagonal(binary, 0)
    metrics = directed_metrics(target, score, threshold)
    mask = ~np.eye(target.shape[0], dtype=bool)
    labels = target[mask].astype(bool)
    predictions = binary[mask].astype(bool)
    metrics.update({
        "tp": int(np.count_nonzero(predictions & labels)),
        "fp": int(np.count_nonzero(predictions & ~labels)),
        "fn": int(np.count_nonzero(~predictions & labels)),
        "predicted_edges": int(predictions.sum()),
        "true_edges": int(labels.sum()),
    })
    return threshold, binary, metrics


def save_continuous_matrix(score: np.ndarray, roi_names: list[str], output_dir: Path) -> None:
    """Save the learned off-diagonal EC weights in machine- and human-readable formats."""
    np.save(output_dir / "ec_continuous.npy", score)
    with (output_dir / "ec_continuous.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_roi\\target_roi", *roi_names])
        for roi_name, row in zip(roi_names, score):
            writer.writerow([roi_name, *[float(value) for value in row]])


def train_one_run(
    bold: np.ndarray,
    target: np.ndarray,
    seed: int,
    device: torch.device,
    args: argparse.Namespace,
    output_dir: Path,
    roi_names: list[str] | None = None,
) -> dict:
    set_seed(seed)
    series = normalize_per_subject_roi(bold)
    series_tensor = torch.from_numpy(series).to(device)
    num_series = series.shape[-1]
    connection = np.ones((num_series, num_series), dtype=np.float32)
    model = CRVAE(num_series, connection, args.hidden).to(device)
    history = train_phase1(
        model,
        series_tensor,
        context=args.context,
        lr=args.learning_rate,
        max_iter=args.max_iter,
        lam=args.lambda_sparse,
        lam_ridge=args.lambda_ridge,
        check_every=args.check_every,
        batch_size=args.batch_size,
        verbose=args.verbose,
    )

    score = model.GC(threshold=False).detach().cpu().numpy().T.astype(np.float64)
    score = zero_diagonal(score)
    if roi_names is None:
        roi_names = [f"ROI_{index}" for index in range(num_series)]
    output_dir.mkdir(parents=True, exist_ok=True)
    save_continuous_matrix(score, roi_names, output_dir)
    threshold, binary, metrics = evaluate(score, target, args.ratio)

    np.save(output_dir / "ec_score.npy", score)
    np.save(output_dir / "ec_binary.npy", binary)
    torch.save({
        "model_state": model.state_dict(),
        "num_series": num_series,
        "hidden": args.hidden,
        "seed": seed,
    }, output_dir / "checkpoint.pt")
    result = {
        "seed": seed,
        "threshold": threshold,
        "final_train_loss": history[-1] if history else float("nan"),
        **metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=True) + "\n", encoding="utf-8"
    )
    return result


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(scene: str, bold: np.ndarray, rows: list[dict]) -> dict:
    summary = {
        "scene": scene,
        "subjects": int(bold.shape[0]),
        "timepoints": int(bold.shape[1]),
        "rois": int(bold.shape[2]),
        "seeds": [row["seed"] for row in rows],
    }
    for metric in (*METRICS, "threshold", "predicted_edges", "true_edges"):
        values = np.asarray([row[metric] for row in rows], dtype=float)
        summary[f"{metric}_mean"] = float(np.nanmean(values))
        summary[f"{metric}_std"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", action="append", help="Scene name; repeat to select multiple")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--context", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=5e-2)
    parser.add_argument("--lambda-sparse", type=float, default=0.1)
    parser.add_argument("--lambda-ridge", type=float, default=0.0)
    parser.add_argument(
        "--ratio", type=float, default=0.3,
        help="Fixed post-processing ratio used only for legacy binary metrics; not tuned.",
    )
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args()
    if args.context < 11:
        parser.error("--context must be at least 11")
    return args


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    scenes = args.scene or [path.stem for path in sorted(PROCESSED_DIR.glob("Network*.npz"))]
    if not scenes:
        raise FileNotFoundError(f"No simulation scenes found under {PROCESSED_DIR}")

    config = vars(args).copy()
    config["output_dir"] = str(args.output_dir)
    config["device"] = str(device)
    config["seeds"] = list(args.seeds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8"
    )

    all_rows = []
    for scene in scenes:
        bold, target = load_scene(scene)
        scene_dir = args.output_dir / scene
        run_rows = []
        print(
            f"{scene}: subjects={bold.shape[0]}, timepoints={bold.shape[1]}, "
            f"rois={bold.shape[2]}, device={device}", flush=True,
        )
        for seed in args.seeds:
            print(f"  seed={seed}", flush=True)
            row = train_one_run(
                bold, target, seed, device, args, scene_dir / f"seed_{seed}"
            )
            run_rows.append(row)
            all_rows.append({"scene": scene, **row})
            print(
                f"    F1={row['directed_f1']:.4f} AUPRC={row['auprc']:.4f} "
                f"SHD={row['shd']}", flush=True,
            )

        write_csv(run_rows, scene_dir / "runs.csv")
        summary = summarize(scene, bold, run_rows)
        (scene_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=True) + "\n", encoding="utf-8"
        )

    write_csv(all_rows, args.output_dir / "all_runs.csv")
    print(f"Results saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
