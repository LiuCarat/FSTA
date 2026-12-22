"""Frozen-checkpoint threshold-ratio sensitivity analysis for MemoryEC."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
MEMORYEC_ROOT = HERE.parent
PROJECT_ROOT = MEMORYEC_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MemoryEC import main_Sim
from MemoryEC.data.simulation.loader import base_network
from MemoryEC.train import resolve_device
from MemoryEC.utils import adaptive_threshold, configure_determinism, directed_metrics, save_json


RATIOS = tuple(round(value / 10, 1) for value in range(1, 10))
METRICS = ("precision", "recall", "f1", "accuracy", "shd", "fp", "fn")
DEFAULT_EXPERIMENT = (
    MEMORYEC_ROOT / "outputs" / "simulation"
    / "cv_train_MemoryEC_hybrid_r3_relation_heads_lag5_i16_lags1-2-3"
)
DEFAULT_OUTPUT = MEMORYEC_ROOT / "outputs" / "sensitivity" / "threshold_ratio"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def original_result_path(experiment: Path, repeat: int, fold: int) -> Path:
    return experiment / f"repeat_{repeat:02d}" / f"fold_{fold:02d}" / "MemoryEC" / "results.json"


def checkpoint_path(experiment: Path, repeat: int, fold: int) -> Path:
    return experiment / f"repeat_{repeat:02d}" / f"fold_{fold:02d}" / "MemoryEC" / "MemoryEC_best.pt"


def validate_source(experiment: Path) -> tuple[dict, list[dict]]:
    config_path = experiment / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = read_json(config_path)
    seeds = [int(seed) for seed in config.get("seeds", [])]
    if seeds != [2024, 42, 1234]:
        raise ValueError(f"Expected main-experiment seeds [2024, 42, 1234], got {seeds}")
    if float(config.get("threshold_selection", {}).get("ratio", -1)) != 0.5:
        raise ValueError("Source experiment is not the ratio=0.5 main experiment")

    originals = []
    missing = []
    for repeat, seed in enumerate(seeds, start=1):
        for fold in range(1, 10):
            checkpoint = checkpoint_path(experiment, repeat, fold)
            result = original_result_path(experiment, repeat, fold)
            if not checkpoint.is_file():
                missing.append(str(checkpoint))
            if not result.is_file():
                missing.append(str(result))
                continue
            rows = read_json(result)
            expected_scenes = config["splits"][str(fold)]["test"]
            if len(rows) != len(expected_scenes):
                raise ValueError(
                    f"Expected {len(expected_scenes)} original rows in {result}, got {len(rows)}"
                )
            by_scene = {row["scene"]: row for row in rows}
            if set(by_scene) != set(expected_scenes):
                raise ValueError(f"Original test scenes disagree with config: {result}")
            for scene in expected_scenes:
                row = by_scene[scene]
                if int(row["seed"]) != seed or int(row["fold"]) != fold:
                    raise ValueError(f"Original row identity mismatch: {result} scene={scene}")
                originals.append(row)
    if missing:
        raise FileNotFoundError("Missing source artifacts:\n" + "\n".join(missing))
    checkpoint_count = sum(
        checkpoint_path(experiment, repeat, fold).is_file()
        for repeat in range(1, 4) for fold in range(1, 10)
    )
    if checkpoint_count != 27 or len(originals) != 54:
        raise ValueError(
            f"Expected 27 checkpoints and 54 original scene rows; got {checkpoint_count}, {len(originals)}"
        )
    return config, originals


def prediction_key(seed: int, fold: int, scene: str, kind: str) -> str:
    return f"seed_{seed}__fold_{fold:02d}__{scene}__{kind}"


def infer_all(
    experiment: Path,
    output: Path,
    config: dict,
    device: torch.device,
    batch_size: int,
    resume: bool,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    cache_path = output / "continuous_predictions.npz"
    metadata_path = output / "prediction_metadata.json"
    expected_metadata = []
    for repeat, seed in enumerate(config["seeds"], start=1):
        for fold in range(1, 10):
            checkpoint = checkpoint_path(experiment, repeat, fold)
            checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            for scene in config["splits"][str(fold)]["test"]:
                expected_metadata.append({
                    "repeat": repeat,
                    "seed": int(seed),
                    "fold": fold,
                    "scene": scene,
                    "network": base_network(scene),
                    "checkpoint": str(checkpoint.resolve()),
                    "checkpoint_epoch": int(checkpoint_payload["epoch"]),
                    "probability_key": prediction_key(seed, fold, scene, "probability"),
                    "target_key": prediction_key(seed, fold, scene, "target"),
                })

    if resume and cache_path.is_file() and metadata_path.is_file():
        metadata = read_json(metadata_path)
        if metadata != expected_metadata:
            raise ValueError(f"Prediction cache metadata differs: {metadata_path}")
        with np.load(cache_path, allow_pickle=False) as cached:
            arrays = {key: np.asarray(cached[key]) for key in cached.files}
        expected_keys = {
            key for row in metadata for key in (row["probability_key"], row["target_key"])
        }
        if set(arrays) != expected_keys:
            raise ValueError(f"Incomplete prediction cache: {cache_path}")
        print(f"Reusing 54 cached scene predictions from {cache_path}", flush=True)
        return arrays, metadata

    arrays: dict[str, np.ndarray] = {}
    for repeat, seed in enumerate(config["seeds"], start=1):
        for fold in range(1, 10):
            checkpoint = checkpoint_path(experiment, repeat, fold)
            model, checkpoint_payload = main_Sim.load_model(checkpoint, str(device))
            options = argparse.Namespace(
                seed=int(seed), batch_size=batch_size, device=device,
            )
            scenes = config["splits"][str(fold)]["test"]
            print(
                f"Inference repeat={repeat}/3 seed={seed} fold={fold}/9 scenes={','.join(scenes)} ",
                f"checkpoint_epoch={checkpoint_payload['epoch']}",
                flush=True,
            )
            predictions = main_Sim.aggregate_predictions(model, scenes, options)
            for scene, (probability, target) in predictions.items():
                arrays[prediction_key(seed, fold, scene, "probability")] = probability.astype(np.float32)
                arrays[prediction_key(seed, fold, scene, "target")] = target.astype(np.uint8)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **arrays)
    save_json(expected_metadata, metadata_path)
    return arrays, expected_metadata


def evaluate_ratios(arrays: dict[str, np.ndarray], metadata: list[dict]) -> list[dict]:
    rows = []
    for item in metadata:
        probability = arrays[item["probability_key"]]
        target = arrays[item["target_key"]]
        mask = ~np.eye(target.shape[0], dtype=bool)
        labels = target[mask].astype(bool)
        for ratio in RATIOS:
            threshold = adaptive_threshold(probability, ratio)
            prediction = probability[mask] >= threshold
            metrics = directed_metrics(target, probability, threshold)
            rows.append({
                "ratio": ratio,
                "repeat": item["repeat"],
                "seed": item["seed"],
                "fold": item["fold"],
                "network": item["network"],
                "scene": item["scene"],
                "nodes": int(target.shape[0]),
                "checkpoint": item["checkpoint"],
                "checkpoint_epoch": item["checkpoint_epoch"],
                "threshold": threshold,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["directed_f1"],
                "directed_f1": metrics["directed_f1"],
                "accuracy": metrics["accuracy"],
                "shd": metrics["shd"],
                "fp": int((prediction & ~labels).sum()),
                "fn": int((~prediction & labels).sum()),
                "tp": int((prediction & labels).sum()),
                "tn": int((~prediction & ~labels).sum()),
                "predicted_edges": int(prediction.sum()),
                "true_edges": int(labels.sum()),
            })
    if len(rows) != 486:
        raise ValueError(f"Expected 486 scene-ratio rows, got {len(rows)}")
    return rows


def metric_summary(rows: list[dict], identity: dict) -> dict:
    result = {**identity, "record_count": len(rows)}
    for metric in METRICS:
        values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
        result[f"{metric}_mean"] = float(values.mean())
        result[f"{metric}_sd"] = float(values.std(ddof=1)) if values.size > 1 else float("nan")
        if metric in {"shd", "fp", "fn"}:
            result[f"{metric}_sum"] = int(values.sum())
    return result


def summarize(scene_rows: list[dict]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    network_seed_rows = []
    seed_rows = []
    network_rows = []
    overall_rows = []
    seeds = sorted({int(row["seed"]) for row in scene_rows})
    for ratio in RATIOS:
        ratio_rows = [row for row in scene_rows if float(row["ratio"]) == ratio]
        for seed in seeds:
            seed_group = [row for row in ratio_rows if int(row["seed"]) == seed]
            if len(seed_group) != 18:
                raise ValueError(f"Expected 18 scenes for ratio={ratio}, seed={seed}; got {len(seed_group)}")
            seed_rows.append(metric_summary(seed_group, {"ratio": ratio, "seed": seed}))
            for network in range(1, 10):
                group = [row for row in seed_group if int(row["network"]) == network]
                network_seed_rows.append(metric_summary(
                    group, {"ratio": ratio, "seed": seed, "network": network}
                ))
        for network in range(1, 10):
            group = [row for row in ratio_rows if int(row["network"]) == network]
            network_rows.append(metric_summary(group, {"ratio": ratio, "network": network}))

        per_seed = [row for row in seed_rows if float(row["ratio"]) == ratio]
        overall = {
            "ratio": ratio,
            "seed_count": len(per_seed),
            "scene_count_per_seed": 18,
            "aggregation": "mean and sample SD across seed-level 18-scene macro means",
        }
        for metric in METRICS:
            values = np.asarray([float(row[f"{metric}_mean"]) for row in per_seed])
            overall[f"{metric}_mean"] = float(values.mean())
            overall[f"{metric}_sd"] = float(values.std(ddof=1))
            if metric in {"shd", "fp", "fn"}:
                sums = np.asarray([float(row[f"{metric}_sum"]) for row in per_seed])
                overall[f"{metric}_sum_mean"] = float(sums.mean())
                overall[f"{metric}_sum_sd"] = float(sums.std(ddof=1))
        overall_rows.append(overall)
    return network_seed_rows, seed_rows, network_rows, overall_rows


def verify_default(scene_rows: list[dict], originals: list[dict], tolerance: float) -> list[dict]:
    original_by_key = {
        (int(row["seed"]), int(row["fold"]), row["scene"]): row for row in originals
    }
    checks = []
    failures = []
    for row in scene_rows:
        if float(row["ratio"]) != 0.5:
            continue
        key = int(row["seed"]), int(row["fold"]), row["scene"]
        original = original_by_key[key]
        differences = {
            "threshold_abs_diff": abs(float(row["threshold"]) - float(original["threshold"])),
            "precision_abs_diff": abs(float(row["precision"]) - float(original["precision"])),
            "recall_abs_diff": abs(float(row["recall"]) - float(original["recall"])),
            "f1_abs_diff": abs(float(row["f1"]) - float(original["directed_f1"])),
            "accuracy_abs_diff": abs(float(row["accuracy"]) - float(original["accuracy"])),
            "shd_abs_diff": abs(float(row["shd"]) - float(original["shd"])),
            "fp_abs_diff": abs(float(row["fp"]) - float(original["fp"])),
            "fn_abs_diff": abs(float(row["fn"]) - float(original["fn"])),
        }
        passed = all(value <= tolerance for value in differences.values())
        check = {
            "seed": key[0], "fold": key[1], "scene": key[2],
            "passed": passed, **differences,
        }
        checks.append(check)
        if not passed:
            failures.append(check)
    if len(checks) != 54:
        raise ValueError(f"Expected 54 ratio=0.5 consistency checks, got {len(checks)}")
    if failures:
        worst = max(max(value for key, value in row.items() if key.endswith("_diff")) for row in failures)
        raise AssertionError(
            f"ratio=0.5 differs from the main experiment for {len(failures)}/54 scenes; "
            f"worst absolute difference={worst:.8g}. See ratio_0.5_consistency.csv"
        )
    return checks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true", help="Reuse the complete continuous prediction cache")
    parser.add_argument("--consistency-tolerance", type=float, default=1e-6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = args.experiment_dir.resolve()
    output = args.output_dir.resolve()
    if not output.is_relative_to(MEMORYEC_ROOT):
        raise ValueError("Output must remain under MemoryEC")
    if output == experiment or experiment.is_relative_to(output):
        raise ValueError("Sensitivity output must be independent from the source experiment")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    configure_determinism()
    device = resolve_device(args.device)
    config, originals = validate_source(experiment)
    output.mkdir(parents=True, exist_ok=True)
    analysis_config = {
        "analysis": "Threshold Ratio Sensitivity Analysis",
        "source_experiment": str(experiment),
        "source_checkpoint_count": 27,
        "source_seeds": config["seeds"],
        "folds": list(range(1, 10)),
        "ratios": list(RATIOS),
        "model_frozen": True,
        "retraining": False,
        "inference": "each seed-scene pair inferred once; ratios evaluated from cached scene-level continuous EC",
        "threshold": "MemoryEC.utils.adaptive_threshold on off-diagonal scene probability matrix",
        "direction": "EC[source,target]",
        "diagonal": "excluded from threshold metrics; cached probability diagonal is zero",
        "batch_size": args.batch_size,
        "device": str(device),
        "consistency_tolerance": args.consistency_tolerance,
        "expected_scene_records": 486,
        "source_training_config": config["training"],
        "source_splits": config["splits"],
    }
    config_path = output / "config.json"
    if config_path.is_file() and read_json(config_path) != analysis_config:
        raise ValueError(f"Existing sensitivity configuration differs: {config_path}")
    save_json(analysis_config, config_path)

    arrays, metadata = infer_all(
        experiment, output, config, device, args.batch_size, args.resume,
    )
    scene_rows = evaluate_ratios(arrays, metadata)
    consistency_path = output / "ratio_0.5_consistency.csv"
    try:
        consistency = verify_default(scene_rows, originals, args.consistency_tolerance)
    except AssertionError:
        partial = []
        original_by_key = {
            (int(row["seed"]), int(row["fold"]), row["scene"]): row for row in originals
        }
        for row in scene_rows:
            if float(row["ratio"]) != 0.5:
                continue
            original = original_by_key[(int(row["seed"]), int(row["fold"]), row["scene"])]
            partial.append({
                "seed": row["seed"], "fold": row["fold"], "scene": row["scene"],
                "passed": False,
                "threshold_abs_diff": abs(float(row["threshold"]) - float(original["threshold"])),
                "precision_abs_diff": abs(float(row["precision"]) - float(original["precision"])),
                "recall_abs_diff": abs(float(row["recall"]) - float(original["recall"])),
                "f1_abs_diff": abs(float(row["f1"]) - float(original["directed_f1"])),
                "accuracy_abs_diff": abs(float(row["accuracy"]) - float(original["accuracy"])),
                "shd_abs_diff": abs(float(row["shd"]) - float(original["shd"])),
                "fp_abs_diff": abs(float(row["fp"]) - float(original["fp"])),
                "fn_abs_diff": abs(float(row["fn"]) - float(original["fn"])),
            })
        write_csv(consistency_path, partial)
        raise
    write_csv(consistency_path, consistency)

    network_seed_rows, seed_rows, network_rows, overall_rows = summarize(scene_rows)
    write_csv(output / "scene_results.csv", scene_rows)
    write_csv(output / "network_seed_results.csv", network_seed_rows)
    write_csv(output / "seed_results.csv", seed_rows)
    write_csv(output / "network_results.csv", network_rows)
    write_csv(output / "overall_summary.csv", overall_rows)
    print(
        f"PASS ratio=0.5: all {len(consistency)} scene predictions match the original main experiment ",
        f"within tolerance {args.consistency_tolerance:g}",
        flush=True,
    )
    print(f"Saved {len(scene_rows)} scene-level records to {output}", flush=True)


if __name__ == "__main__":
    main()
