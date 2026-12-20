"""Fit one target-specific CR-VAE per MTLnet hemisphere."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch


CRVAE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CRVAE_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT))

from MemoryEC.data.real.loader import load_mtlnet
from run_simulation import normalize_per_subject_roi, resolve_device, train_one_run


SEED = 42
RATIO = 0.5
METRICS = (
    "precision", "recall", "directed_f1", "accuracy", "shd", "auprc", "auroc",
)
DEFAULT_OUTPUT_DIR = CRVAE_DIR / "outputs" / "mtlnet" / f"seed_{SEED}"


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def edge_rows(
    binary: np.ndarray,
    reference: np.ndarray,
    probabilities: np.ndarray,
    roi_names: np.ndarray,
) -> list[dict]:
    rows = []
    for source, target in zip(*np.where((binary != 0) | (reference != 0))):
        predicted = bool(binary[source, target])
        expected = bool(reference[source, target])
        status = "matched" if predicted and expected else "extra" if predicted else "missed"
        rows.append({
            "source_roi": str(roi_names[source]),
            "target_roi": str(roi_names[target]),
            "status": status,
            "probability": float(probabilities[source, target]),
        })
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("left", "right", "both"), default="both")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--context", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--check-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=5e-2)
    parser.add_argument("--lambda-sparse", type=float, default=0.01)
    parser.add_argument("--lambda-ridge", type=float, default=0.0)
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args()
    if args.context < 11:
        parser.error("--context must be at least 11")
    return args


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    sides = ("left", "right") if args.side == "both" else (args.side,)
    args.ratio = RATIO
    args.seed = SEED
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "dataset": "MTLnet",
        "seed": SEED,
        "ratio": RATIO,
        "device": str(device),
        "target_specific": "one independently trained model per hemisphere",
        "training": {
            "context": args.context,
            "hidden": args.hidden,
            "max_iter": args.max_iter,
            "check_every": args.check_every,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "lambda_sparse": args.lambda_sparse,
            "lambda_ridge": args.lambda_ridge,
        },
    }
    (output_dir / "config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )

    side_summaries = []
    for side in sides:
        data = load_mtlnet(side)
        bold = np.asarray(data["bold"], dtype=np.float32)
        target = np.asarray(data["adj"], dtype=np.uint8)
        roi_names = data["roi_names"]
        subject_ids = data["subject_ids"]
        if bold.ndim != 3 or bold.shape[-1] != len(roi_names):
            raise ValueError(f"Unexpected {side} MTLnet shape: {bold.shape}")

        print(
            f"{side}: subjects={len(subject_ids)}, timepoints={bold.shape[1]}, "
            f"rois={bold.shape[2]}, seed={SEED}, ratio={RATIO}, device={device}",
            flush=True,
        )
        side_dir = output_dir / side
        result = train_one_run(
            bold,
            target,
            SEED,
            device,
            args,
            side_dir,
            roi_names=np.asarray(roi_names).astype(str).tolist(),
        )
        scores = np.load(side_dir / "ec_score.npy")
        binary = np.load(side_dir / "ec_binary.npy")
        off_diagonal = scores[~np.eye(scores.shape[0], dtype=bool)]
        rows = edge_rows(binary, target, scores, roi_names)
        counts = {status: sum(row["status"] == status for row in rows)
                  for status in ("matched", "extra", "missed")}
        result.update({
            "side": side,
            "subjects": int(len(subject_ids)),
            "subject_ids": np.asarray(subject_ids).tolist(),
            "timepoints": int(bold.shape[1]),
            "roi_names": np.asarray(roi_names).astype(str).tolist(),
            "matched": counts["matched"],
            "extra": counts["extra"],
            "missed": counts["missed"],
        })
        (side_dir / "metrics.json").write_text(
            json.dumps(result, indent=2, allow_nan=True) + "\n", encoding="utf-8"
        )
        write_csv(rows, side_dir / "edges.csv")
        side_summaries.append(result)
        print(
            f"  edge_weight_min={float(off_diagonal.min()):.8g} "
            f"edge_weight_max={float(off_diagonal.max()):.8g} "
            f"nonzero_edges={int(np.count_nonzero(off_diagonal))} | "
            f"TP={result['tp']} FP={result['fp']} FN={result['fn']} | "
            f"matched={counts['matched']} extra={counts['extra']} missed={counts['missed']} | "
            f"Precision={result['precision']:.4f} Recall={result['recall']:.4f} "
            f"F1={result['directed_f1']:.4f} Accuracy={result['accuracy']:.4f} "
            f"SHD={result['shd']}",
            flush=True,
        )

    write_csv(side_summaries, output_dir / "hemisphere_metrics.csv")
    (output_dir / "summary.json").write_text(
        json.dumps({"config": run_config, "hemispheres": side_summaries},
                   indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(f"Results saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
