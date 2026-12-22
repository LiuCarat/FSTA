"""Memory-capacity sensitivity analysis using the unchanged MemoryEC protocol."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MemoryEC import main_Sim
from MemoryEC.train import resolve_device


SLOTS = (4, 8, 16, 32, 64)
SEEDS = (2024, 42, 1234)
K16_SOURCE = PROJECT_ROOT / "MemoryEC" / "outputs" / "simulation" / (
    "cv_train_MemoryEC_hybrid_r3_relation_heads_lag5_i16_lags1-2-3"
)
OUTPUT_DEFAULT = Path(__file__).resolve().parent / "outputs" / "memory_capacity"
METRICS = (
    "precision", "recall", "directed_f1", "accuracy", "shd", "auprc", "auroc", "fp", "fn",
)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty results: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main_args(seeds: list[int], device: str) -> argparse.Namespace:
    args = main_Sim.parse_args(["--seeds", *map(str, seeds), "--device", device])
    args.ratio = 0.5
    return args


def expected_training(args: argparse.Namespace, slots: int) -> dict:
    return {
        "hidden_dim": args.hidden_dim,
        "memory_slots": slots,
        "attention_heads": args.attention_heads,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "lambda_memory": args.lambda_memory,
        "max_lag": args.max_lag,
        "interaction_dim": args.interaction_dim,
        "interaction_lags": list(args.interaction_lags),
        "weight_decay": 1e-3,
        "memory_temperature": 1.0,
        "query_mode": "hybrid",
        "decoder_mode": "relation_heads",
        "memory_variant": "adaptive",
    }


def validate_k16_source(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    config_path = K16_SOURCE / "config.json"
    scene_path = K16_SOURCE / "scene_results.csv"
    if not config_path.is_file() or not scene_path.is_file():
        raise FileNotFoundError(f"Existing K=16 experiment is incomplete: {K16_SOURCE}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("protocol") != "unified_cv_v1":
        raise ValueError("K=16 source protocol is not unified_cv_v1")
    if config.get("seeds") != list(SEEDS):
        raise ValueError(f"K=16 seeds differ: {config.get('seeds')}")
    if config.get("training") != expected_training(args, 16):
        raise ValueError("K=16 source training config differs from requested main_Sim config")
    if config.get("checkpoint_selection") != "minimum validation BCE; early stopping on the same metric":
        raise ValueError("K=16 source checkpoint selection differs from main_Sim")
    threshold = config.get("threshold_selection", {})
    if threshold.get("method") != "per-scene ratio" or float(threshold.get("ratio", -1)) != args.ratio:
        raise ValueError("K=16 source threshold protocol differs")

    rows = read_csv(scene_path)
    by_seed = {seed: [] for seed in SEEDS}
    repeat_for_seed = {seed: index for index, seed in enumerate(SEEDS, start=1)}
    for row in rows:
        by_seed[int(row["seed"])].append(row)
    if any(len(by_seed[seed]) != 18 for seed in SEEDS):
        raise ValueError("K=16 source does not contain exactly 18 tested scenes per seed")
    for seed, seed_rows in by_seed.items():
        if {row["scene"] for row in seed_rows} != {
            scene for scenes in main_Sim.family_scenes().values() for scene in scenes
        }:
            raise ValueError(f"K=16 scene coverage is incomplete for seed {seed}")
        for row in seed_rows:
            repeat = int(row["repeat"])
            fold = int(row["fold"])
            if repeat != repeat_for_seed[seed]:
                raise ValueError(f"K=16 repeat/seed mapping is inconsistent: {row}")
            if row["scene"] not in config["splits"][str(fold)]["test"]:
                raise ValueError(f"K=16 scene/fold mapping differs from saved protocol: {row}")
            checkpoint = K16_SOURCE / f"repeat_{repeat:02d}" / f"fold_{fold:02d}" / "MemoryEC" / "MemoryEC_best.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"K=16 checkpoint missing: {checkpoint}")
            row["checkpoint_path"] = str(checkpoint.resolve())
            row["memory_slots"] = 16
            row["result_source"] = str(scene_path.resolve())
            row["checkpoint_selection"] = "minimum validation BCE"
            row["scene"] = row.pop("scene")
            for metric in METRICS:
                row[metric] = float(row[metric])
    return config, rows


def summarize(
    scene_rows: list[dict], capacities: tuple[int, ...] | list[int] = SLOTS,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    seed_rows = []
    family_rows = []
    for slots in capacities:
        for seed in SEEDS:
            group = [row for row in scene_rows
                     if int(row["memory_slots"]) == slots and int(row["seed"]) == seed]
            if len(group) != 18:
                raise ValueError(f"Expected 18 scene rows for K={slots}, seed={seed}; got {len(group)}")
            summary = {"memory_slots": slots, "seed": seed, "scene_count": len(group)}
            for metric in METRICS:
                values = np.asarray([float(row[metric]) for row in group])
                summary[f"{metric}_macro_mean"] = float(values.mean())
                summary[f"{metric}_sum" if metric in {"fp", "fn", "shd"} else f"{metric}_mean"] = (
                    float(values.sum()) if metric in {"fp", "fn", "shd"} else float(values.mean())
                )
            seed_rows.append(summary)
            for network in range(1, 10):
                network_group = [row for row in group if int(row["network"]) == network]
                if not network_group:
                    raise ValueError(f"Missing Network{network}: K={slots}, seed={seed}")
                family = {"memory_slots": slots, "seed": seed, "network": network,
                          "scene_count": len(network_group)}
                for metric in METRICS:
                    values = np.asarray([float(row[metric]) for row in network_group])
                    family[f"{metric}_macro_mean"] = float(values.mean())
                    family[f"{metric}_sum" if metric in {"fp", "fn", "shd"} else f"{metric}_mean"] = (
                        float(values.sum()) if metric in {"fp", "fn", "shd"} else float(values.mean())
                    )
                family_rows.append(family)

    network_stats = []
    for slots in capacities:
        for network in range(1, 10):
            group = [row for row in family_rows
                     if row["memory_slots"] == slots and row["network"] == network]
            item = {"memory_slots": slots, "network": network, "seed_count": len(group)}
            for metric in METRICS:
                key = f"{metric}_sum" if metric in {"fp", "fn", "shd"} else f"{metric}_mean"
                values = np.asarray([row[key] for row in group], dtype=float)
                item[f"{metric}_mean_across_seeds"] = float(values.mean())
                item[f"{metric}_sd_across_seeds"] = float(values.std(ddof=1))
            network_stats.append(item)

    overall = []
    for slots in capacities:
        group = [row for row in seed_rows if row["memory_slots"] == slots]
        item = {"memory_slots": slots, "seed_count": len(group), "aggregation": "mean and sample SD across seed-level scene aggregates"}
        for metric in METRICS:
            key = f"{metric}_sum" if metric in {"fp", "fn", "shd"} else f"{metric}_macro_mean"
            values = np.asarray([row[key] for row in group], dtype=float)
            item[f"{metric}_mean"] = float(values.mean())
            item[f"{metric}_sd"] = float(values.std(ddof=1))
        overall.append(item)
    return seed_rows, family_rows, network_stats, overall


def archive_incomplete_fold(fold_dir: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = fold_dir.with_name(f"{fold_dir.name}.incomplete_backup_{stamp}")
    suffix = 1
    while backup.exists():
        backup = fold_dir.with_name(f"{fold_dir.name}.incomplete_backup_{stamp}_{suffix}")
        suffix += 1
    fold_dir.rename(backup)
    return backup


def run_capacity(args, slots: int, output: Path, device: str,
                 restart_incomplete: bool = False) -> list[dict]:
    args.memory_slots = slots
    families = main_Sim.family_scenes()
    config = main_Sim.protocol(args, families)
    capacity_dir = output / f"memory_slots_{slots}"
    capacity_dir.mkdir(parents=True, exist_ok=True)
    config_path = capacity_dir / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Existing capacity configuration differs: {config_path}")
    else:
        main_Sim.save_json(config, config_path)
    records = []
    for repeat, seed in enumerate(SEEDS, start=1):
        for fold in range(1, 10):
            split = config["splits"][str(fold)]
            fold_dir = capacity_dir / f"repeat_{repeat:02d}" / f"fold_{fold:02d}"
            model_dir = fold_dir / "MemoryEC"
            result_path = model_dir / "results.json"
            checkpoint = model_dir / "MemoryEC_best.pt"
            summary_path = model_dir / "MemoryEC_train_summary.json"
            expected_scenes = set(split["test"])
            if result_path.is_file() and checkpoint.is_file() and summary_path.is_file():
                fold_records = json.loads(result_path.read_text(encoding="utf-8"))
                if {row["scene"] for row in fold_records} != expected_scenes:
                    if not restart_incomplete:
                        raise ValueError(f"Incomplete existing fold output: {result_path}; rerun with --restart-incomplete to preserve and restart it")
                    backup = archive_incomplete_fold(fold_dir)
                    print(f"Archived incomplete fold to {backup}", flush=True)
                    fold_records = None
            else:
                fold_records = None
            if fold_records is not None:
                print(f"Resume: skip completed K={slots}, seed={seed}, fold={fold}", flush=True)
            else:
                if fold_dir.exists() and any(fold_dir.iterdir()):
                    if not restart_incomplete:
                        raise FileExistsError(
                            f"Incomplete existing fold; use --restart-incomplete to archive it and restart safely: {fold_dir}"
                        )
                    backup = archive_incomplete_fold(fold_dir)
                    print(f"Archived incomplete fold to {backup}", flush=True)
                options = vars(args).copy()
                options.update(seed=seed, repeat=repeat, fold=fold, device=device,
                               output_dir=model_dir, split_scenes=split, model_type="MemoryEC")
                print(f"Train K={slots}, seed={seed}, fold={fold}", flush=True)
                fold_records = main_Sim.run_model(argparse.Namespace(**options), split, model_dir)
            checkpoint = model_dir / "MemoryEC_best.pt"
            for row in fold_records:
                record = dict(row)
                record.update(memory_slots=slots, checkpoint_path=str(checkpoint.resolve()),
                              result_source="new_training")
                records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--slots", type=int, nargs="+", choices=SLOTS, default=list(SLOTS))
    parser.add_argument("--smoke-test", action="store_true",
                        help="validate exact K=16 reuse and aggregation without training K=4/8/32")
    parser.add_argument("--restart-incomplete", action="store_true",
                        help="archive incomplete fold directories, then restart those folds from scratch")
    cli = parser.parse_args()
    if not cli.smoke_test and set(cli.slots) != set(SLOTS):
        parser.error("full sensitivity analysis requires --slots 4 8 16 32 together")
    args = main_args(list(SEEDS), cli.device)
    args.device = str(resolve_device(cli.device))
    device = args.device
    output = cli.output_dir.resolve()
    if not output.is_relative_to(Path(__file__).resolve().parent):
        parser.error("Output directory must be inside MemoryEC/sensitive")
    k16_config, k16_rows = validate_k16_source(args)
    if not cli.smoke_test and any(slots != 16 for slots in cli.slots) and not torch.cuda.is_available():
        raise RuntimeError("main_Sim training requires CUDA; use a CUDA-enabled environment")
    scene_rows = []
    for slots in cli.slots:
        if slots == 16:
            print(f"K=16: reusing verified results from {K16_SOURCE}", flush=True)
            scene_rows.extend(k16_rows)
            continue
        if cli.smoke_test:
            print(f"Smoke-test: verified K={slots} uses the same main_Sim train/val/test protocol; training skipped")
            continue
        scene_rows.extend(run_capacity(args, slots, output, device, cli.restart_incomplete))
    if cli.smoke_test:
        test_seed, test_family, test_network, test_overall = summarize(k16_rows, capacities=(16,))
        assert len(k16_rows) == 54 and len(test_seed) == 3 and len(test_family) == 27
        print("PASS: K=16 exact config, 54 seed-scene rows, 9-fold checkpoint mapping, family aggregation")
        return
    if set(cli.slots) != set(SLOTS):
        raise ValueError("Final summary requires all four capacities together")
    config_out = {
        "analysis": "Memory Capacity Analysis",
        "capacities": list(SLOTS),
        "seeds": list(SEEDS),
        "training": expected_training(args, 16),
        "changed_parameter": "memory_slots only",
        "protocol": "main_Sim nine-fold family rotation; 6 train/2 validation/1 test families",
        "checkpoint_selection": "minimum validation BCE; early stopping on validation BCE",
        "threshold": {"method": "per-scene ratio", "ratio": args.ratio},
        "k16_reuse": {"source": str(K16_SOURCE.resolve()), "config_verified": True,
                      "scene_results": str((K16_SOURCE / 'scene_results.csv').resolve())},
        "k16_verified_source_config": k16_config,
        "main_sim_protocol": main_Sim.protocol(
            argparse.Namespace(**{**vars(args), "memory_slots": 16}), main_Sim.family_scenes()
        ),
        "capacity_configs": {str(slots): expected_training(args, slots) for slots in SLOTS},
    }
    output.mkdir(parents=True, exist_ok=True)
    main_Sim.save_json(config_out, output / "config.json")
    seed_rows, family_rows, network_stats, overall = summarize(scene_rows)
    write_csv(output / "scene_results.csv", scene_rows)
    write_csv(output / "seed_results.csv", seed_rows)
    write_csv(output / "family_results.csv", family_rows)
    write_csv(output / "family_summary_across_seeds.csv", network_stats)
    write_csv(output / "overall_summary.csv", overall)
    print(f"Saved sensitivity analysis to {output}", flush=True)


if __name__ == "__main__":
    main()
