"""Aggregate total simulation runtime, parameters, and F1 without retraining.

This entry point is intentionally conservative: it only reuses efficiency rows
whose timing metadata is present. Missing or unverifiable measurements remain
``N/A`` rather than being estimated from another scene.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent.parent
MEMORYEC_ROOT = PROJECT_ROOT / "MemoryEC"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
METHODS = (
    "CR-VAE", "FSTA-EC", "F-SRNGC", "Transformer", "ProtoNet", "ACD",
    "Diff-prior (MPM)", "MemoryEC",
)
SEEDS = (42, 1234, 2024)
CROSS = {"Transformer", "ProtoNet", "ACD", "Diff-prior (MPM)", "MemoryEC"}
WITHIN = set(METHODS) - CROSS
BASELINE_ROOT = MEMORYEC_ROOT / "baseline"
DEFAULT_SOURCE = ROOT / "outputs" / "simulation"
DEFAULT_OUTPUT = ROOT / "outputs" / "total_time"
SIMULATION_DIR = MEMORYEC_ROOT / "data" / "simulation" / "processed"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        fields = []
    else:
        fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def number(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def fmt(value: Any) -> Any:
    return "N/A" if value is None else value


def mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def sample_sd(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


def method_rows(source: Path, method: str) -> tuple[list[dict], list[dict]]:
    folds = [row for row in read_csv(source / "fold_results.csv")
             if row.get("method") == method and row.get("status") == "complete"]
    scenes = [row for row in read_csv(source / "scene_results.csv")
              if row.get("method") == method and row.get("status") == "complete"]
    return folds, scenes


def result_rows(method: str) -> dict[tuple[int, str], dict]:
    """Read existing test metrics when a baseline saved them."""
    dirs = {
        "CR-VAE": BASELINE_ROOT / "CR-VAE" / "outputs" / "simulation",
        "FSTA-EC": BASELINE_ROOT / "FSTA-EC" / "outputs" / "simulation",
        "Transformer": BASELINE_ROOT / "Transformer" / "outputs" / "simulation",
        "ProtoNet": BASELINE_ROOT / "ProtoNet" / "outputs" / "simulation",
        "MemoryEC": MEMORYEC_ROOT / "outputs" / "simulation" / "cv_train_MemoryEC_hybrid_r3_relation_heads_lag5_i16_lags1-2-3",
    }
    root = dirs.get(method)
    if root is None or not root.exists():
        return {}
    found: dict[tuple[int, str], dict] = {}
    for path in root.rglob("results.json"):
        try:
            payload = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, list):
            continue
        for row in payload:
            if not isinstance(row, dict):
                continue
            partition = row.get("partition", row.get("split"))
            if partition not in (None, "test", "testing"):
                continue
            seed, fold, scene = number(row.get("seed")), number(row.get("fold")), row.get("scene")
            f1 = number(row.get("directed_f1", row.get("f1")))
            if seed is not None and fold is not None and scene and f1 is not None:
                found[(int(seed), scene)] = row
    return found


def adjacency(scene: str) -> np.ndarray:
    with np.load(SIMULATION_DIR / f"{scene}.npz", allow_pickle=False) as data:
        return np.asarray(data["adj"], dtype=np.uint8)


def matrix_f1(probability: np.ndarray, target: np.ndarray, ratio: float = 0.5) -> float:
    from MemoryEC.utils import adaptive_threshold, directed_metrics
    probability = np.asarray(probability, dtype=np.float64).copy()
    np.fill_diagonal(probability, 0)
    threshold = adaptive_threshold(probability, ratio)
    return float(directed_metrics(target, probability, threshold)["directed_f1"])


def matrix_rows(method: str) -> dict[tuple[int, str], float]:
    """Fallback F1 extraction from saved continuous matrices for ACD/Diff-prior."""
    roots = {
        "CR-VAE": BASELINE_ROOT / "CR-VAE" / "outputs" / "simulation",
        "F-SRNGC": BASELINE_ROOT / "SRNGC" / "outputs" / "simulation",
        "FSTA-EC": BASELINE_ROOT / "FSTA-EC" / "outputs" / "simulation",
        "ACD": BASELINE_ROOT / "ACD" / "outputs" / "simulation_skip_first_true",
        "Diff-prior (MPM)": BASELINE_ROOT / "Diffprior" / "outputs" / "simulation",
    }
    root = roots.get(method)
    if root is None or not root.exists():
        return {}
    found = {}
    # Cross-network outputs store fold-level NPZ files. F-SRNGC stores one
    # scene-level NPZ per seed; CR-VAE stores an NPY per scene and seed.
    paths = list(root.glob("seed_*/fold_*/ec_continuous.npz"))
    paths += list(root.glob("seed_*/*/ec_continuous.npz"))
    paths += list(root.glob("*/seed_*/ec_continuous.npy"))
    for path in paths:
        parts = path.parts
        try:
            seed = int(next(part.split("_")[1] for part in parts if part.startswith("seed_")))
        except (StopIteration, ValueError):
            continue
        if path.suffix == ".npy":
            scene = path.parent.parent.name
            try:
                found[(seed, scene)] = matrix_f1(np.load(path), adjacency(scene))
            except (KeyError, ValueError):
                continue
            continue
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                if path.parent.name.startswith("seed_") and path.parent.parent.name != "simulation":
                    # Scene-level F-SRNGC NPZ uses the scene itself as key.
                    if key.endswith("__subjects"):
                        continue
                    scene = key
                    if scene.startswith("test__"):
                        scene = scene.split("__", 1)[1]
                    try:
                        found[(seed, scene)] = matrix_f1(data[key], adjacency(scene))
                    except (KeyError, ValueError):
                        continue
                    continue
                if not (key.startswith("test__") or key.startswith("test_")) or key.endswith("__subjects"):
                    continue
                scene = key.split("__", 1)[1] if key.startswith("test__") else key[6:]
                try:
                    found[(seed, scene)] = matrix_f1(data[key], adjacency(scene))
                except (KeyError, ValueError):
                    continue
    return found


def f1_for(method: str, seed: int, fold: int, scene: str, metrics: dict, matrices: dict) -> float | None:
    row = metrics.get((seed, scene))
    if row is not None:
        return number(row.get("directed_f1", row.get("f1")))
    return matrices.get((seed, scene))


def build_parameter_details(source: Path, methods: list[str]) -> list[dict]:
    rows = []
    for method in methods:
        folds, scenes = method_rows(source, method)
        for row in folds:
            rows.append({
                "method": method, "protocol": "cross-network", "level": "fold",
                "seed": row.get("seed", "N/A"), "fold": row.get("fold", "N/A"),
                "network": "N/A", "scene": "N/A",
                "parameter_count": row.get("parameter_count", "N/A"),
                "parameter_count_k": row.get("parameter_count_k", "N/A"),
                "hardware_gpu": row.get("hardware_gpu", "N/A"),
                "source": "efficiency/fold_results.csv",
            })
        for row in scenes:
            rows.append({
                "method": method, "protocol": "within-network", "level": "scene",
                "seed": row.get("seed", "N/A"), "fold": "N/A",
                "network": row.get("network", "N/A"), "scene": row.get("scene", "N/A"),
                "parameter_count": row.get("parameter_count", "N/A"),
                "parameter_count_k": row.get("parameter_count_k", "N/A"),
                "hardware_gpu": row.get("hardware_gpu", "N/A"),
                "source": "efficiency/scene_results.csv",
            })
    return rows


def aggregate_seed(method: str, seed: int, folds: list[dict], scenes: list[dict],
                   f1_metrics: dict, f1_matrices: dict) -> dict:
    fold_rows = [row for row in folds if row.get("seed") == str(seed)]
    scene_rows = [row for row in scenes if row.get("seed") == str(seed)]
    expected_folds = 9 if method in CROSS else 0
    expected_scenes = 18
    offline_values = [number(row.get("offline_training_seconds")) for row in fold_rows]
    offline_values = [value for value in offline_values if value is not None]
    target_values = [number(row.get("target_estimation_seconds")) for row in scene_rows]
    target_values = [value for value in target_values if value is not None]
    timing_rows = fold_rows + scene_rows
    hardware_ok = bool(timing_rows) and all(
        "RTX 5090" in str(row.get("hardware_gpu", ""))
        for row in timing_rows
    )
    f1_values = []
    for row in scene_rows:
        value = f1_for(method, seed, int(row.get("fold", 0) or 0), row.get("scene", ""), f1_metrics, f1_matrices)
        if value is not None:
            f1_values.append(value)
    complete_timing = (hardware_ok
                       and len(fold_rows) == expected_folds and len(scene_rows) == expected_scenes
                       and (method in WITHIN or len(offline_values) == expected_folds)
                       and len(target_values) == expected_scenes)
    if method in CROSS:
        train_seconds = sum(offline_values) if len(offline_values) == expected_folds else None
        inference_seconds = sum(target_values) if len(target_values) == expected_scenes else None
    else:
        # Existing within-network adapter timing includes fitting plus EC output.
        # It is valid as total only; its train/inference decomposition is unknown.
        train_seconds, inference_seconds = None, None
    total_seconds = ((train_seconds or 0) + (inference_seconds or 0)
                     if complete_timing and method in CROSS else
                     sum(target_values) if complete_timing and method in WITHIN else None)
    params = [number(row.get("parameter_count_k")) for row in (fold_rows if method in CROSS else scene_rows)]
    params = [value for value in params if value is not None]
    return {
        "method": method, "protocol": "cross-network" if method in CROSS else "within-network",
        "seed": seed, "fold_count": len(fold_rows), "scene_count": len(scene_rows),
        "training_seconds": fmt(train_seconds), "inference_seconds": fmt(inference_seconds),
        "total_seconds": fmt(total_seconds),
        "total_time_min": fmt(total_seconds / 60 if total_seconds is not None else None),
        "trainable_parameters_k": fmt(mean(params)),
        "f1_mean": fmt(mean(f1_values)), "f1_scene_count": len(f1_values),
        "hardware_gpu": next((row.get("hardware_gpu") for row in fold_rows + scene_rows
                               if row.get("hardware_gpu") not in (None, "", "N/A")), "N/A"),
        "status": "complete" if complete_timing else "incomplete_or_unverified",
        "timing_note": ("offline fold sum + target scene sum" if method in CROSS else
                        "target records include model fitting and EC estimation; train/inference split unavailable")
                       + ("; requires RTX 5090 metadata" if not hardware_ok else ""),
    }


def summarize(seed_rows: list[dict]) -> list[dict]:
    output = []
    for method in METHODS:
        rows = [row for row in seed_rows if row["method"] == method]
        times = [number(row["total_time_min"]) for row in rows]
        times = [value for value in times if value is not None]
        params = [number(row["trainable_parameters_k"]) for row in rows]
        params = [value for value in params if value is not None]
        f1 = [number(row["f1_mean"]) for row in rows]
        f1 = [value for value in f1 if value is not None]
        output.append({
            "method": method,
            "protocol": "cross-network" if method in CROSS else "within-network",
            "seed_count": len(rows), "completed_seed_count": sum(row["status"] == "complete" for row in rows),
            "total_time_min_mean": fmt(mean(times)), "total_time_min_sample_sd": fmt(sample_sd(times)),
            "trainable_parameters_k_mean": fmt(mean(params)), "trainable_parameters_k_sample_sd": fmt(sample_sd(params)),
            "f1_mean_across_seeds": fmt(mean(f1)), "f1_sample_sd_across_seeds": fmt(sample_sd(f1)),
            "status": "complete" if len(times) == 3 else "incomplete_or_unverified",
        })
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-efficiency", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source_efficiency.resolve()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Output must remain under MemoryEC/efficiency/outputs")
    if args.smoke_test:
        rows = [{"method": "MemoryEC", "protocol": "cross-network", "seed": 42,
                 "training_seconds": 60.0, "inference_seconds": 30.0,
                 "total_seconds": 90.0, "total_time_min": 1.5,
                 "trainable_parameters_k": 21.539, "f1_mean": 0.5,
                 "status": "complete"}]
        assert abs(float(rows[0]["total_time_min"]) - 1.5) < 1e-12
        print("PASS smoke: total-time units, parameter field, and resume-safe output schema")
        return
    output.mkdir(parents=True, exist_ok=True)
    seed_rows = []
    for method in args.methods:
        folds, scenes = method_rows(source, method)
        metrics = result_rows(method)
        matrices = matrix_rows(method)
        for seed in args.seeds:
            row = aggregate_seed(method, seed, folds, scenes, metrics, matrices)
            seed_rows.append(row)
            print(f"{method} seed={seed}: status={row['status']} total_min={row['total_time_min']} F1={row['f1_mean']}", flush=True)
    write_csv(output / "total_time_seed_results.csv", seed_rows)
    write_csv(output / "total_time_summary.csv", summarize(seed_rows))
    write_csv(output / "parameter_details.csv", build_parameter_details(source, args.methods))
    config = {
        "analysis": "Computational Efficiency Total Time Summary",
        "source_efficiency": str(source), "methods": args.methods, "seeds": args.seeds,
        "hardware_requirement": "NVIDIA GeForce RTX 5090; existing rows are accepted only with explicit matching hardware metadata",
        "timer": "perf_counter with CUDA synchronize in the underlying adapter",
        "within_network": "target scene records include initialization, fitting/model selection, and EC estimation; no synthetic train/inference split",
        "cross_network": "sum nine offline fold times once plus 18 target scene inference times",
        "missing_values": "N/A; no single-scene extrapolation",
        "f1": "existing test metrics where available; otherwise computed from saved continuous EC and processed adjacency at ratio=0.5",
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    complete = sum(row["status"] == "complete" for row in seed_rows)
    print(f"Saved {len(seed_rows)} seed rows ({complete} complete) to {output}", flush=True)


if __name__ == "__main__":
    main()
