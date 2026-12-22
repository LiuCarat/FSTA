"""Memory-loss-weight sensitivity using the unchanged main_Sim training path."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MemoryEC import main_Sim
from MemoryEC.train import resolve_device, run_epoch
from MemoryEC.model.memory_ec import MemoryEC


WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.5)
SEEDS = (2024, 42, 1234)
EXISTING_DEFAULT = PROJECT_ROOT / "MemoryEC" / "outputs" / "simulation" / (
    "cv_train_MemoryEC_hybrid_r3_relation_heads_lag5_i16_lags1-2-3"
)
OUTPUT_DEFAULT = Path(__file__).resolve().parent / "outputs" / "sensitivity" / "lambda_memory"
SCORE_METRICS = ("precision", "recall", "f1", "accuracy", "auprc", "auroc")
COUNT_METRICS = ("shd", "fp", "fn")
METRICS = SCORE_METRICS + COUNT_METRICS


def weight_name(weight: float) -> str:
    return f"lambda_{weight:g}"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def get_main_args(device: str) -> argparse.Namespace:
    return main_Sim.parse_args(["--seeds", *map(str, SEEDS), "--device", device])


def protocol(args: argparse.Namespace, weight: float) -> dict:
    configured = argparse.Namespace(**{**vars(args), "lambda_memory": weight})
    return main_Sim.protocol(configured, main_Sim.family_scenes())


def fold_paths(root: Path, repeat: int, fold: int) -> tuple[Path, Path]:
    model_dir = root / f"repeat_{repeat:02d}" / f"fold_{fold:02d}" / "MemoryEC"
    return model_dir, model_dir / "results.json"


def attach_timing(rows: list[dict], train_summary: dict, checkpoint: Path,
                  weight: float, provenance: str) -> list[dict]:
    elapsed = float(train_summary["elapsed_seconds"])
    epochs = int(train_summary["epochs_ran"])
    output = []
    for raw in rows:
        row = dict(raw)
        row.update({
            "f1": float(raw.get("directed_f1", raw.get("f1"))),
            "lambda_memory": weight,
            "training_time_seconds": elapsed,
            "average_epoch_time_seconds": elapsed / epochs if epochs else float("nan"),
            "inference_time_seconds": float(raw.get("target_inference_seconds", 0.0)),
            "epochs_ran": epochs,
            "checkpoint_path": str(checkpoint.resolve()),
            "result_provenance": provenance,
        })
        output.append(row)
    return output


def validate_default_source(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    config_path = EXISTING_DEFAULT / "config.json"
    scene_path = EXISTING_DEFAULT / "scene_results.csv"
    if not config_path.is_file() or not scene_path.is_file():
        raise FileNotFoundError(f"Existing lambda_memory=0.1 run is incomplete: {EXISTING_DEFAULT}")
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    expected = protocol(args, 0.1)
    if saved != expected:
        raise ValueError("Existing lambda_memory=0.1 run does not exactly match current main_Sim protocol")
    records = read_csv(scene_path)
    if len(records) != len(SEEDS) * 18:
        raise ValueError(f"Expected {len(SEEDS)*18} default scene rows, found {len(records)}")
    by_seed: dict[int, list[dict]] = {seed: [] for seed in SEEDS}
    for row in records:
        by_seed[int(row["seed"])].append(row)
    repeat_by_seed = {seed: repeat for repeat, seed in enumerate(SEEDS, 1)}
    all_scenes = {scene for scenes in main_Sim.family_scenes().values() for scene in scenes}
    output = []
    checked_folds: set[tuple[int, int]] = set()
    for seed, seed_rows in by_seed.items():
        if len(seed_rows) != 18 or {row["scene"] for row in seed_rows} != all_scenes:
            raise ValueError(f"Default run does not contain complete scene coverage for seed {seed}")
        for raw in seed_rows:
            row = dict(raw)
            repeat, fold = int(row["repeat"]), int(row["fold"])
            if repeat != repeat_by_seed[seed]:
                raise ValueError(f"Default seed/repeat mapping mismatch: {row}")
            if row["scene"] not in saved["splits"][str(fold)]["test"]:
                raise ValueError(f"Default scene/fold mapping mismatch: {row}")
            model_dir, result_path = fold_paths(EXISTING_DEFAULT, repeat, fold)
            checkpoint = model_dir / "MemoryEC_best.pt"
            summary_path = model_dir / "MemoryEC_train_summary.json"
            if not all(path.is_file() for path in (checkpoint, summary_path, result_path)):
                raise FileNotFoundError(f"Incomplete lambda=.1 fold at {model_dir}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("validation_checkpoint_criterion") != "validation BCE":
                raise ValueError(f"Unexpected checkpoint criterion in {summary_path}")
            if (repeat, fold) not in checked_folds:
                checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
                training = checkpoint_data.get("training_arguments", {})
                if training.get("lambda_memory") != 0.1 or training.get("memory_slots") != 16:
                    raise ValueError(f"Default checkpoint has unexpected loss weight/model capacity: {checkpoint}")
                if checkpoint_data.get("selection_metric") != "val_loss":
                    raise ValueError(f"Default checkpoint was not selected by validation BCE: {checkpoint}")
                checked_folds.add((repeat, fold))
            row["f1"] = float(row["directed_f1"])
            for metric in SCORE_METRICS:
                row[metric] = float(row[metric])
            for metric in COUNT_METRICS:
                row[metric] = float(row[metric])
            output.extend(attach_timing([row], summary, checkpoint, 0.1,
                                        "reused_existing_main_experiment"))
    return saved, output


def verify_completed_fold(model_dir: Path, result_path: Path, split: dict,
                          seed: int, fold: int, weight: float) -> tuple[list[dict], dict] | None:
    summary_path = model_dir / "MemoryEC_train_summary.json"
    checkpoint_path = model_dir / "MemoryEC_best.pt"
    if not (result_path.is_file() and summary_path.is_file() and checkpoint_path.is_file()):
        return None
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    training = checkpoint.get("training_arguments", {})
    expected = {
        "seed": seed, "fold": fold, "memory_slots": 16,
        "lambda_memory": weight, "hidden_dim": 32, "attention_heads": 2,
        "dropout": 0.2, "learning_rate": 0.001, "batch_size": 32,
        "epochs": 250, "patience": 15, "min_delta": 1e-5,
        "max_lag": 5, "interaction_dim": 16, "interaction_lags": [1, 2, 3],
    }
    if any(training.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Completed checkpoint configuration mismatch: {checkpoint_path}")
    if checkpoint.get("selection_metric") != "val_loss":
        raise ValueError(f"Checkpoint was not selected by validation BCE: {checkpoint_path}")
    model_config = checkpoint.get("model_config", {})
    expected_model = {
        "model_type": "MemoryEC", "memory_slots": 16, "hidden_dim": 32,
        "attention_heads": 2, "query_mode": "hybrid", "memory_variant": "adaptive",
        "decoder_mode": "relation_heads", "max_lag": 5, "interaction_dim": 16,
        "interaction_lags": [1, 2, 3],
    }
    if any(model_config.get(key) != value for key, value in expected_model.items()):
        raise ValueError(f"Completed checkpoint model structure mismatch: {checkpoint_path}")
    rows = json.loads(result_path.read_text(encoding="utf-8"))
    if {row["scene"] for row in rows} != set(split["test"]):
        raise ValueError(f"Completed fold has incomplete test scenes: {result_path}")
    return rows, json.loads(summary_path.read_text(encoding="utf-8"))


def run_weight(args: argparse.Namespace, weight: float, root: Path, device: str) -> list[dict]:
    args.lambda_memory = weight
    expected = protocol(args, weight)
    directory = root / weight_name(weight)
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"Existing config mismatch; choose another output directory: {config_path}")
    else:
        main_Sim.save_json(expected, config_path)
    rows = []
    for repeat, seed in enumerate(SEEDS, 1):
        for fold in range(1, 10):
            split = expected["splits"][str(fold)]
            model_dir, result_path = fold_paths(directory, repeat, fold)
            completed = verify_completed_fold(model_dir, result_path, split, seed, fold, weight)
            if completed is None:
                options = vars(args).copy()
                options.update(seed=seed, repeat=repeat, fold=fold, device=device,
                               output_dir=model_dir, split_scenes=split, model_type="MemoryEC")
                print(f"Train lambda_memory={weight:g}, seed={seed}, fold={fold}", flush=True)
                fold_records = main_Sim.run_model(argparse.Namespace(**options), split, model_dir)
                summary_path = model_dir / "MemoryEC_train_summary.json"
                if not summary_path.is_file():
                    raise FileNotFoundError(f"Training summary not produced: {summary_path}")
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            else:
                fold_records, summary = completed
                print(f"Resume: skip completed lambda={weight:g}, seed={seed}, fold={fold}", flush=True)
            rows.extend(attach_timing(fold_records, summary, model_dir / "MemoryEC_best.pt",
                                      weight, "trained_or_resumed"))
    return rows


def mean_sd_rows(group: list[dict], fields: tuple[str, ...], prefix: dict) -> dict:
    row = dict(prefix)
    for field in fields:
        values = np.asarray([float(item[field]) for item in group], dtype=np.float64)
        row[f"{field}_mean"] = float(values.mean())
        row[f"{field}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return row


def aggregate_rows(rows: list[dict]) -> dict[str, list[dict]]:
    metric_fields = METRICS + ("training_time_seconds", "average_epoch_time_seconds",
                               "inference_time_seconds", "epochs_ran")
    scene_summary = []
    for weight in WEIGHTS:
        scenes = sorted({row["scene"] for row in rows if float(row["lambda_memory"]) == weight})
        for scene in scenes:
            group = [row for row in rows if float(row["lambda_memory"]) == weight and row["scene"] == scene]
            scene_summary.append(mean_sd_rows(group, metric_fields,
                {"lambda_memory": weight, "scene": scene, "network": int(group[0]["network"]), "seed_count": len(group)}))

    network_seed = []
    for weight in WEIGHTS:
        for seed in SEEDS:
            for network in range(1, 10):
                group = [row for row in rows if float(row["lambda_memory"]) == weight
                         and int(row["seed"]) == seed and int(row["network"]) == network]
                if not group:
                    raise ValueError(f"Missing network aggregate lambda={weight}, seed={seed}, network={network}")
                unique_folds = {(int(item["fold"]), float(item["training_time_seconds"]),
                                 float(item["average_epoch_time_seconds"]), int(item["epochs_ran"])) for item in group}
                if len(unique_folds) != 1:
                    raise ValueError("A network family must correspond to one fold per seed")
                _, train_time, avg_epoch, epochs = next(iter(unique_folds))
                aggregate = {"lambda_memory": weight, "seed": seed, "network": network,
                             "scene_count": len(group), "training_time_seconds": train_time,
                             "average_epoch_time_seconds": avg_epoch, "epochs_ran": epochs,
                             "inference_time_seconds": sum(float(item["inference_time_seconds"]) for item in group)}
                for metric in SCORE_METRICS:
                    values = np.asarray([float(item[metric]) for item in group], dtype=float)
                    aggregate[metric] = float(values.mean())
                    aggregate[f"{metric}_sd_across_scenes"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                for metric in COUNT_METRICS:
                    values = np.asarray([float(item[metric]) for item in group], dtype=float)
                    aggregate[metric] = float(values.sum())
                    aggregate[f"{metric}_sd_across_scenes"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                aggregate["inference_time_per_scene_seconds"] = aggregate["inference_time_seconds"] / len(group)
                network_seed.append(aggregate)
    network_summary = []
    for weight in WEIGHTS:
        for network in range(1, 10):
            group = [row for row in network_seed if row["lambda_memory"] == weight and row["network"] == network]
            fields = METRICS + ("training_time_seconds", "average_epoch_time_seconds",
                                "inference_time_seconds", "inference_time_per_scene_seconds", "epochs_ran")
            network_summary.append(mean_sd_rows(group, fields,
                {"lambda_memory": weight, "network": network, "seed_count": len(group)}))

    seed_summary = []
    for weight in WEIGHTS:
        for seed in SEEDS:
            group = [row for row in rows if float(row["lambda_memory"]) == weight and int(row["seed"]) == seed]
            folds = {int(row["fold"]): (float(row["training_time_seconds"]), int(row["epochs_ran"])) for row in group}
            if len(group) != 18 or len(folds) != 9:
                raise ValueError(f"Incomplete seed summary lambda={weight}, seed={seed}")
            fold_times = np.asarray([value[0] for value in folds.values()], dtype=float)
            fold_epochs = np.asarray([value[1] for value in folds.values()], dtype=float)
            scene_inference = np.asarray([float(row["inference_time_seconds"]) for row in group], dtype=float)
            item = {"lambda_memory": weight, "seed": seed, "scene_count": len(group),
                    "training_time_seconds": sum(value[0] for value in folds.values()),
                    "epochs_total": sum(value[1] for value in folds.values()),
                    "epochs_mean_per_fold": float(np.mean([value[1] for value in folds.values()])),
                    "epochs_sd_per_fold": float(np.std(fold_epochs, ddof=1)),
                    "training_time_mean_per_fold_seconds": float(fold_times.mean()),
                    "training_time_sd_per_fold_seconds": float(fold_times.std(ddof=1)),
                    "average_epoch_time_seconds": sum(value[0] for value in folds.values()) /
                                                    sum(value[1] for value in folds.values()),
                    "inference_time_seconds": float(scene_inference.sum()),
                    "inference_time_mean_per_scene_seconds": float(scene_inference.mean()),
                    "inference_time_sd_per_scene_seconds": float(scene_inference.std(ddof=1))}
            for metric in SCORE_METRICS:
                values = np.asarray([float(row[metric]) for row in group], dtype=float)
                item[metric] = float(values.mean())
                item[f"{metric}_mean_across_scenes"] = float(values.mean())
                item[f"{metric}_sd_across_scenes"] = float(values.std(ddof=1))
            for metric in COUNT_METRICS:
                values = np.asarray([float(row[metric]) for row in group], dtype=float)
                item[metric] = float(values.sum())
                item[f"{metric}_sum_across_scenes"] = float(values.sum())
                item[f"{metric}_sd_across_scenes"] = float(values.std(ddof=1))
            seed_summary.append(item)
    overall_summary = []
    for weight in WEIGHTS:
        group = [row for row in seed_summary if row["lambda_memory"] == weight]
        fields = METRICS + ("training_time_seconds", "training_time_mean_per_fold_seconds",
                            "training_time_sd_per_fold_seconds", "average_epoch_time_seconds",
                            "inference_time_seconds", "inference_time_mean_per_scene_seconds",
                            "inference_time_sd_per_scene_seconds", "epochs_total",
                            "epochs_mean_per_fold", "epochs_sd_per_fold")
        overall_summary.append(mean_sd_rows(group, fields,
            {"lambda_memory": weight, "seed_count": len(group), "scene_count_per_seed": 18,
             "aggregation": "macro over scene scores; time summed over nine folds per seed"}))
    return {"scene_summary.csv": scene_summary, "network_results.csv": network_seed,
            "network_summary.csv": network_summary, "seed_results.csv": seed_summary,
            "overall_summary.csv": overall_summary}


def check_lambda_zero_semantics() -> None:
    torch.manual_seed(42)
    model = MemoryEC(hidden_dim=32, memory_slots=16, attention_heads=2, dropout=0.2,
                     max_lag=5, interaction_dim=16, interaction_lags=[1, 2, 3],
                     query_mode="hybrid", memory_variant="adaptive", decoder_mode="relation_heads")
    if model.memory is None or model.gate is None or model.memory_mode != "pair":
        raise AssertionError("lambda_memory=0 must retain the complete adaptive memory model")
    batch = {"bold": torch.randn(2, 49, 6), "adj": torch.randint(0, 2, (2, 6, 6)).float(),
             "scene": ["smoke_a", "smoke_b"]}
    for index in range(6):
        batch["adj"][:, index, index] = 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    _, losses = run_epoch(model, [batch], torch.device("cpu"), optimizer,
                          lambda_memory=0.0, use_edge_loss=True)
    if min(losses["relation_loss"], losses["memory_loss"], losses["loss_edge"]) <= 0:
        raise AssertionError("Memory branch and both supervised losses must remain active at lambda=0")
    expected = losses["relation_loss"] + losses["loss_edge"]
    if abs(losses["objective_loss"] - expected) > 1e-4:
        raise AssertionError("lambda=0 objective must omit only the auxiliary memory-loss contribution")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--smoke-test", action="store_true",
                        help="check lambda=.1 reuse and aggregation without training other weights")
    cli = parser.parse_args()
    args = get_main_args(cli.device)
    args.ratio = 0.5
    device = str(resolve_device(cli.device))
    root = cli.output_dir.resolve()
    if not root.is_relative_to(Path(__file__).resolve().parent):
        parser.error("Output directory must remain under MemoryEC/sensitive")
    default_config, default_rows = validate_default_source(args)
    if cli.smoke_test:
        check_lambda_zero_semantics()
        test_rows = []
        for weight in WEIGHTS:
            for row in default_rows:
                copied = dict(row)
                copied["lambda_memory"] = weight
                test_rows.append(copied)
        summaries = aggregate_rows(test_rows)
        assert len(default_rows) == 54
        assert {name: len(value) for name, value in summaries.items()} == {
            "scene_summary.csv": 90, "network_results.csv": 135,
            "network_summary.csv": 45, "seed_results.csv": 15,
            "overall_summary.csv": 5,
        }
        assert all("f1_mean" in row and "training_time_seconds_mean" in row
                   for row in summaries["overall_summary.csv"])
        print("PASS: lambda=.1 exact config, source results/checkpoints, timing/epoch metadata and aggregation")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("main_Sim training requires CUDA; use a CUDA-enabled environment")
    root.mkdir(parents=True, exist_ok=True)
    root_config = {"analysis": "Memory Loss Weight Sensitivity Analysis",
        "weights": list(WEIGHTS), "seeds": list(SEEDS), "memory_slots": 16,
        "threshold_ratio": 0.5, "only_changed_parameter": "lambda_memory",
        "lambda_zero_semantics": "full adaptive memory/retrieval/gated fusion/relation decoder retained; auxiliary memory loss coefficient is zero",
        "default_protocol": default_config, "default_source": str(EXISTING_DEFAULT.resolve())}
    root_config_path = root / "config.json"
    if root_config_path.exists():
        if json.loads(root_config_path.read_text(encoding="utf-8")) != root_config:
            raise ValueError(f"Existing sensitivity configuration differs: {root_config_path}")
    else:
        main_Sim.save_json(root_config, root_config_path)
    all_rows = []
    for weight in WEIGHTS:
        directory = root / weight_name(weight)
        if weight == 0.1:
            expected = protocol(args, weight)
            if expected != default_config:
                raise ValueError("lambda=.1 source config differs")
            directory.mkdir(parents=True, exist_ok=True)
            manifest = directory / "reuse_manifest.json"
            content = {"reuse_existing": True, "source": str(EXISTING_DEFAULT.resolve()), "protocol": expected}
            if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != content:
                raise ValueError(f"Existing reuse manifest differs: {manifest}")
            if not manifest.exists():
                main_Sim.save_json(content, manifest)
            all_rows.extend(default_rows)
        else:
            all_rows.extend(run_weight(args, weight, root, device))
    write_csv(root / "scene_results.csv", all_rows)
    for name, rows in aggregate_rows(all_rows).items():
        write_csv(root / name, rows)
    print(f"Saved sensitivity results: {root}", flush=True)


if __name__ == "__main__":
    main()
