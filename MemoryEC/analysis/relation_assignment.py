from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


RELATIONS = ("Null", "Directed", "Reciprocal")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path(
            "MemoryEC/outputs/simulation/"
            "cv_train_MemoryEC_hybrid_r3_relation_heads_lag5_i16_lags1-2-3"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("MemoryEC/analysis/results/relation_assignment"),
    )
    return parser.parse_args()


def normalized_entropy(weights: np.ndarray) -> np.ndarray:
    safe = np.clip(weights, np.finfo(np.float64).tiny, 1.0)
    return -(safe * np.log(safe)).sum(axis=1) / math.log(3.0)


def save_preview(weights: np.ndarray, seed: int, fold: int, path: Path) -> None:
    slots = np.arange(1, weights.shape[0] + 1)
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    bottom = np.zeros(weights.shape[0])
    for relation_index, relation_name in enumerate(RELATIONS):
        values = weights[:, relation_index]
        ax.bar(slots, values, bottom=bottom, width=0.82, label=relation_name)
        bottom += values

    ax.set_xlim(0.35, weights.shape[0] + 0.65)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(slots)
    ax.set_xlabel("Memory Slot")
    ax.set_ylabel("Assignment Weight")
    ax.set_title(f"Relation Assignment — Seed {seed}, Fold {fold}")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    experiment_dir = args.experiment_dir.resolve()
    output_dir = args.output_dir.resolve()
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((experiment_dir / "config.json").read_text(encoding="utf-8"))
    configured_seeds = list(config["seeds"])
    checkpoints = sorted(experiment_dir.glob("repeat_*/fold_*/MemoryEC/MemoryEC_best.pt"))
    if len(checkpoints) != 27:
        raise RuntimeError(f"Expected 27 best checkpoints, found {len(checkpoints)}")

    assignment_rows = []
    summary_rows = []

    for checkpoint_path in checkpoints:
        repeat = int(checkpoint_path.parents[2].name.split("_")[1])
        fold = int(checkpoint_path.parents[1].name.split("_")[1])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        seed = int(checkpoint.get("seed", configured_seeds[repeat - 1]))

        logits = checkpoint["model_state"]["memory.relation_assignment"].detach().float()
        weights = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)

        if weights.shape != (16, 3):
            raise RuntimeError(f"Unexpected assignment shape {weights.shape}: {checkpoint_path}")
        if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-6):
            raise RuntimeError(f"Assignment weights do not sum to one: {checkpoint_path}")

        relative_checkpoint = checkpoint_path.relative_to(experiment_dir).as_posix()
        for slot_id, slot_weights in enumerate(weights, start=1):
            assignment_rows.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "checkpoint": relative_checkpoint,
                    "slot_id": slot_id,
                    "null_weight": float(slot_weights[0]),
                    "directed_weight": float(slot_weights[1]),
                    "reciprocal_weight": float(slot_weights[2]),
                }
            )

        entropy = normalized_entropy(weights)
        p10 = float(np.percentile(entropy, 10))
        p90 = float(np.percentile(entropy, 90))
        summary_rows.append(
            {
                "seed": seed,
                "fold": fold,
                "checkpoint": relative_checkpoint,
                "entropy_mean": float(entropy.mean()),
                "entropy_std": float(entropy.std(ddof=0)),
                "entropy_p10": p10,
                "entropy_p90": p90,
                "entropy_p90_minus_p10": p90 - p10,
            }
        )

        save_preview(weights, seed, fold, preview_dir / f"seed_{seed}_fold_{fold:02d}.png")

    relation_csv = output_dir / "relation_assignment.csv"
    with relation_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(assignment_rows[0].keys()))
        writer.writeheader()
        writer.writerows(assignment_rows)

    overall_median = float(np.median([row["entropy_mean"] for row in summary_rows]))
    for row in summary_rows:
        row["distance_to_overall_median"] = abs(row["entropy_mean"] - overall_median)

    summary_rows.sort(key=lambda row: row["entropy_p90_minus_p10"], reverse=True)
    for rank, row in enumerate(summary_rows, start=1):
        row["spread_rank"] = rank

    summary_csv = output_dir / "checkpoint_summary.csv"
    fields = [
        "seed",
        "fold",
        "checkpoint",
        "entropy_mean",
        "entropy_std",
        "entropy_p10",
        "entropy_p90",
        "entropy_p90_minus_p10",
        "distance_to_overall_median",
        "spread_rank",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    typical = min(summary_rows, key=lambda row: row["distance_to_overall_median"])
    report = {
        "checkpoint_count": len(checkpoints),
        "assignment_rows": len(assignment_rows),
        "seeds": sorted({row["seed"] for row in summary_rows}),
        "folds": sorted({row["fold"] for row in summary_rows}),
        "overall_median_entropy_mean": overall_median,
        "top_spread_candidates": summary_rows[:5],
        "typical_checkpoint": typical,
    }
    report_path = output_dir / "selection_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"relation_assignment_csv={relation_csv}")
    print(f"checkpoint_summary_csv={summary_csv}")
    print(f"preview_dir={preview_dir}")


if __name__ == "__main__":
    main()
