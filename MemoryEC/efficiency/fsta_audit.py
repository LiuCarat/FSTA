"""Fresh, instrumented FSTA-EC timing audit for selected simulation scenes."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def import_baseline():
    path = PROJECT_ROOT / "MemoryEC" / "baseline" / "FSTA-EC" / "run_simulations.py"
    spec = importlib.util.spec_from_file_location("fsta_fresh_audit_baseline", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import FSTA baseline from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output = args.output_dir.resolve()
    allowed = ROOT / "outputs"
    if not output.is_relative_to(allowed.resolve()):
        parser.error(f"Output must stay under {allowed}")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Fresh audit requires a new or empty output directory: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; RTX 5090 audit cannot run in this environment")
    device = torch.device(f"cuda:{args.gpu_id}")
    torch.cuda.set_device(device)
    gpu_name = torch.cuda.get_device_name(device)
    if "RTX 5090" not in gpu_name:
        raise RuntimeError(f"Expected RTX 5090, got {gpu_name}")

    module = import_baseline()
    scene_to_sim = {scene: sim for sim, scenes in module.SCENES.items() for scene in scenes}
    unknown = sorted(set(args.scenes) - set(scene_to_sim))
    if unknown:
        parser.error(f"Unknown scene(s): {', '.join(unknown)}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "audit_config.json").write_text(json.dumps({
        "method": "FSTA-EC", "seed": args.seed, "scenes": args.scenes,
        "gpu": gpu_name, "epochs_requested": 301, "subjects_expected": 60,
        "batch_size": 32, "runs_per_scene": 1,
        "fresh_initialization": True, "resume": False,
        "baseline_entry": "MemoryEC/baseline/FSTA-EC/run_simulations.py::run_scene",
        "external_timer": "/usr/bin/time -v wrapping this script",
    }, indent=2) + "\n", encoding="utf-8")

    audit_rows = []
    baseline_root = output / "baseline_runs"
    for scene in args.scenes:
        sim = scene_to_sim[scene]
        scene_output = baseline_root / scene
        scene_output.mkdir(parents=True, exist_ok=True)
        synchronize(device)
        scene_started = time.perf_counter()
        data, _, _ = module.load_scene(scene, module.REPO_ROOT / "dataset")
        if data.shape[0] != 60:
            raise RuntimeError(f"Expected 60 subjects for {scene}, got {data.shape[0]}")
        options = argparse.Namespace(
            seed=args.seed, runs=1, epochs=301, log_every=100,
            data_root=module.REPO_ROOT / "dataset", config_digests=set(),
        )
        requested = {
            "scenes": {sim: [scene]}, "runs": 1, "epochs": 301,
            "seed_start": args.seed, "threshold_ratio": 0.5, "batch_size": 32,
            "seed_policy": "seed once at the start of each Sim; continue the RNG stream across runs",
            "d_model": 16, "d_inner_hid": 64, "d_k": 8, "d_v": 8, "n_head": 2,
            "dropout": 0.2, "alpha_sp": 0.8, "warmup_steps": 4000, "lr_mul": 1.2,
            "betas": [0.9, 0.98], "data_root": str(options.data_root.resolve()),
        }
        digest, digests = module.prepare_output_config(scene_output, requested)
        options.config_digest, options.config_digests = digest, digests
        baseline_scene_dir = scene_output / scene
        if module.complete_runs(baseline_scene_dir, options.epochs, scene, args.seed, digests, 1):
            raise RuntimeError(f"Fresh audit unexpectedly found a completed run: {scene_output}")

        ec_postprocess_seconds = 0.0
        optimizer_steps = 0
        original_mean = module.np.mean
        original_soft_threshold = module.softThres
        original_metric_values = module.metric_values
        original_step = module.ScheduledOptim.step_and_update_lr

        def timed_mean(values, *positional, **keywords):
            nonlocal ec_postprocess_seconds
            should_time = False
            axis = positional[0] if positional else keywords.get("axis")
            if axis == 0:
                try:
                    should_time = isinstance(values, list) and bool(values) and module.np.asarray(values[0]).ndim == 3
                except (TypeError, ValueError):
                    should_time = False
            started = time.perf_counter() if should_time else None
            result = original_mean(values, *positional, **keywords)
            if started is not None:
                ec_postprocess_seconds += time.perf_counter() - started
            return result

        def timed_threshold(*positional, **keywords):
            nonlocal ec_postprocess_seconds
            started = time.perf_counter()
            try:
                return original_soft_threshold(*positional, **keywords)
            finally:
                ec_postprocess_seconds += time.perf_counter() - started

        def timed_metrics(*positional, **keywords):
            nonlocal ec_postprocess_seconds
            started = time.perf_counter()
            try:
                return original_metric_values(*positional, **keywords)
            finally:
                ec_postprocess_seconds += time.perf_counter() - started

        def counted_step(instance, *positional, **keywords):
            nonlocal optimizer_steps
            optimizer_steps += 1
            return original_step(instance, *positional, **keywords)

        module.np.mean = timed_mean
        module.softThres = timed_threshold
        module.metric_values = timed_metrics
        module.ScheduledOptim.step_and_update_lr = counted_step
        try:
            torch.cuda.reset_peak_memory_stats(device)
            synchronize(device)
            run_started = time.perf_counter()
            module.run_scene(sim, scene, options, scene_output, device)
            synchronize(device)
            run_scene_seconds = time.perf_counter() - run_started
            internal_total = time.perf_counter() - scene_started
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        finally:
            module.np.mean = original_mean
            module.softThres = original_soft_threshold
            module.metric_values = original_metric_values
            module.ScheduledOptim.step_and_update_lr = original_step

        training_log = baseline_scene_dir / "run_01" / "training.csv"
        with training_log.open(newline="", encoding="utf-8") as stream:
            training_rows = list(csv.DictReader(stream))
        actual_epochs = len(training_rows)
        batches_per_epoch = math.ceil(data.shape[0] / 32)
        expected_steps = actual_epochs * batches_per_epoch
        if actual_epochs != 301 or optimizer_steps != expected_steps:
            raise RuntimeError(
                f"Incomplete training for {scene}: epochs={actual_epochs}, "
                f"optimizer_steps={optimizer_steps}, expected={expected_steps}"
            )
        training_seconds = max(0.0, run_scene_seconds - ec_postprocess_seconds)
        model_options = argparse.Namespace(
            nodes_num=data.shape[2], time_num=data.shape[1], d_model=16, d_inner_hid=64,
            d_k=8, d_v=8, n_head=2, alpha_sp=0.8, soft_threshold=0.5,
            dropout=0.2, num_hidden_layers=1, num_attention_heads=2, hidden_act="gelu",
            attention_probs_dropout_prob=0.5, hidden_dropout_prob=0.5, initializer_range=0.02,
            no_filters=False, model_name="FMLPRec", weight_decay=0.0,
            adam_beta1=0.9, adam_beta2=0.999, variance=5,
        )
        count_model = module.FSTA(model_options, data.shape[1], 16, 64, 2, 8, 8, dropout=0.2)
        parameters = sum(p.numel() for p in count_model.parameters() if p.requires_grad)
        del count_model
        audit_rows.append({
            "method": "FSTA-EC", "seed": args.seed, "scene": scene,
            "subjects": data.shape[0], "actual_training_epochs": actual_epochs,
            "batch_size": 32, "training_batches_per_epoch": batches_per_epoch,
            "number_of_training_batches": optimizer_steps,
            "training_time_seconds_excluding_measured_ec_postprocess": training_seconds,
            "mean_time_per_epoch_seconds": training_seconds / actual_epochs,
            "ec_estimation_postprocess_seconds": ec_postprocess_seconds,
            "run_scene_seconds_including_postprocess": run_scene_seconds,
            "total_runtime_internal_seconds": internal_total,
            "peak_gpu_memory_mib": peak_mib, "trainable_parameters": parameters,
            "trainable_parameters_k": parameters / 1000,
            "hardware_gpu": gpu_name,
            "timing_note": "run_scene total includes initialization, all train batches, epoch-wise EC post-forward aggregation/threshold/metrics, and baseline result writes; EC postprocess excludes model forward and device-to-host attention copies which are inseparable from training in the unmodified baseline",
            "baseline_output": str(scene_output),
        })
        print(
            f"AUDIT {scene}: epochs={actual_epochs} batches={optimizer_steps} "
            f"train_s={training_seconds:.3f} ec_post_s={ec_postprocess_seconds:.3f} "
            f"run_s={run_scene_seconds:.3f} total_s={internal_total:.3f} params={parameters}", flush=True
        )

    write_csv(output / "fsta_audit_results.csv", audit_rows)
    print(f"Saved fresh FSTA audit to {output / 'fsta_audit_results.csv'}", flush=True)


if __name__ == "__main__":
    main()
