"""Utilities and entry point for MemoryEC simulation efficiency analysis.

This module deliberately does not import or alter baseline training code. Each
method runner can use ``measure_stage`` around its unchanged train/inference
call and append normalized records with ``EfficiencyStore``.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_OUTPUT = ROOT / "outputs" / "simulation"
METHODS = {
    "CR-VAE": "within-network",
    "FSTA-EC": "within-network",
    "F-SRNGC": "within-network",
    "Transformer": "cross-network",
    "ProtoNet": "cross-network",
    "ACD": "cross-network",
    "Diff-prior (MPM)": "cross-network",
    "MemoryEC": "cross-network",
}
SEEDS = (42, 1234, 2024)
NETWORKS = tuple(range(1, 10))

FOLD_FIELDS = (
    "method", "protocol", "seed", "fold", "offline_training_seconds",
    "peak_gpu_memory_mib", "parameter_count", "parameter_count_k",
    "hardware_gpu", "software_environment", "timing_scope", "status",
)
SCENE_FIELDS = (
    "method", "protocol", "seed", "network", "scene",
    "target_estimation_seconds", "peak_gpu_memory_mib", "parameter_count",
    "parameter_count_k", "hardware_gpu", "software_environment",
    "timing_scope", "status",
)


@dataclass
class Timing:
    seconds: float
    peak_gpu_memory_mib: float | None


def _sync(device: Any) -> None:
    if device is None:
        return
    try:
        import torch
    except ImportError:
        return
    if getattr(device, "type", str(device).split(":", 1)[0]) == "cuda":
        torch.cuda.synchronize(device)


def _resolve_device(args: argparse.Namespace):
    import torch

    if args.device == "auto":
        device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", args.gpu_id)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch reports no available CUDA device")
        torch.cuda.set_device(device)
    return device


def measure_stage(function: Callable[[], Any], device: Any = None) -> tuple[Any, Timing]:
    """Measure one stage with synchronized CUDA timing and allocated peak bytes."""
    try:
        import torch
    except ImportError:
        torch = None
    cuda = bool(torch and torch.cuda.is_available() and device is not None
                and getattr(device, "type", str(device).split(":", 1)[0]) == "cuda")
    if cuda:
        _sync(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    result = function()
    _sync(device)
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) / (1024**2) if cuda else None
    return result, Timing(elapsed, peak)


def count_trainable_parameters(model: Any) -> int:
    return sum(parameter.numel() for parameter in model.parameters()
               if getattr(parameter, "requires_grad", False))


def hardware_info(device: Any = None) -> dict[str, str | None]:
    gpu = None
    torch_version = "unavailable"
    cuda_version = None
    try:
        import torch
        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        if torch.cuda.is_available():
            if device is not None and getattr(device, "type", "") == "cuda":
                gpu = torch.cuda.get_device_name(device)
            else:
                gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return {
        "gpu": gpu,
        "cpu": platform.processor() or platform.machine(),
        "python": sys.version.split()[0],
        "pytorch": torch_version,
        "cuda_runtime": cuda_version,
        "platform": platform.platform(),
    }


def _write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class EfficiencyStore:
    """Append/resume normalized measurements in the isolated efficiency folder."""

    def __init__(self, output: Path, config: dict):
        self.output = output
        output.mkdir(parents=True, exist_ok=True)
        config_path = output / "config.json"
        if config_path.exists():
            existing = json.loads(config_path.read_text(encoding="utf-8"))
            ignored = {"methods", "protocols", "resume_requested"}
            comparable_existing = {key: value for key, value in existing.items() if key not in ignored}
            comparable_requested = {key: value for key, value in config.items() if key not in ignored}
            if comparable_existing != comparable_requested:
                raise ValueError(f"Efficiency configuration mismatch: {config_path}")
            existing["methods"] = sorted(set(existing.get("methods", [])) | set(config.get("methods", [])))
            existing["protocols"] = {**existing.get("protocols", {}), **config.get("protocols", {})}
            existing["resume_requested"] = config.get("resume_requested", False)
            config_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        else:
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        self.fold_path = output / "fold_results.csv"
        self.scene_path = output / "scene_results.csv"
        self.folds = self._read(self.fold_path)
        self.scenes = self._read(self.scene_path)

    @staticmethod
    def _read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    @staticmethod
    def _identity(row: dict, fold: bool) -> tuple:
        keys = ("method", "seed", "fold") if fold else ("method", "seed", "scene")
        return tuple(str(row.get(key, "")) for key in keys)

    def has_fold(self, method: str, seed: int, fold: int) -> bool:
        return any(self._identity(row, True) == (method, str(seed), str(fold))
                   and row.get("status") == "complete" for row in self.folds)

    def has_scene(self, method: str, seed: int, scene: str) -> bool:
        return any(self._identity(row, False) == (method, str(seed), scene)
                   and row.get("status") == "complete" for row in self.scenes)

    def add_fold(self, row: dict) -> None:
        self._upsert(self.folds, row, True)
        self.flush()

    def add_scene(self, row: dict) -> None:
        self._upsert(self.scenes, row, False)
        self.flush()

    def _upsert(self, rows: list[dict], row: dict, fold: bool) -> None:
        identity = self._identity(row, fold)
        rows[:] = [existing for existing in rows
                   if self._identity(existing, fold) != identity]
        rows.append(row)

    def flush(self) -> None:
        _write_csv(self.fold_path, self.folds, FOLD_FIELDS)
        _write_csv(self.scene_path, self.scenes, SCENE_FIELDS)

    def summarize(self) -> None:
        network_groups: dict[tuple[str, str, str], list[dict]] = {}
        for row in self.scenes:
            if row.get("status") != "complete":
                continue
            key = row["method"], row["protocol"], str(row["network"])
            network_groups.setdefault(key, []).append(row)
        network_rows = []
        for (method, protocol, network), group in sorted(network_groups.items()):
            network_rows.append({"method": method, "protocol": protocol, "network": network,
                                 "scene_count": len(group),
                                 **_stats(group, "target_estimation_seconds"),
                                 **_stats(group, "peak_gpu_memory_mib"),
                                 "parameter_count_k": _mean_numeric(group, "parameter_count_k")})
        _write_csv(self.output / "network_results.csv", network_rows,
                   ("method", "protocol", "network", "scene_count",
                    "target_estimation_seconds_mean", "target_estimation_seconds_std",
                    "peak_gpu_memory_mib_mean", "peak_gpu_memory_mib_std", "parameter_count_k"))

        methods = sorted(set(METHODS) | {row["method"] for row in self.scenes})
        overall = []
        for method in methods:
            protocol = METHODS.get(method, "unknown")
            folds = [row for row in self.folds if row.get("method") == method and row.get("status") == "complete"]
            scenes = [row for row in self.scenes if row.get("method") == method and row.get("status") == "complete"]
            offline = None if protocol == "within-network" else _stats(folds, "offline_training_seconds")
            target = _stats(scenes, "target_estimation_seconds")
            memory = _stats(scenes, "peak_gpu_memory_mib")
            overall.append({
                "method": method, "protocol": protocol,
                "offline_training_seconds_mean": "N/A" if offline is None else offline["offline_training_seconds_mean"],
                "offline_training_seconds_std": "N/A" if offline is None else offline["offline_training_seconds_std"],
                "target_estimation_seconds_mean": target["target_estimation_seconds_mean"],
                "target_estimation_seconds_std": target["target_estimation_seconds_std"],
                "peak_gpu_memory_mib_mean": memory["peak_gpu_memory_mib_mean"],
                "peak_gpu_memory_mib_std": memory["peak_gpu_memory_mib_std"],
                "parameter_count_k": _mean_numeric(scenes, "parameter_count_k"),
                "target_scene_samples": len(scenes), "offline_fold_samples": len(folds),
            })
        _write_csv(self.output / "overall_summary.csv", overall,
                   ("method", "protocol", "offline_training_seconds_mean", "offline_training_seconds_std",
                    "target_estimation_seconds_mean", "target_estimation_seconds_std",
                    "peak_gpu_memory_mib_mean", "peak_gpu_memory_mib_std", "parameter_count_k",
                    "target_scene_samples", "offline_fold_samples"))


def _mean_numeric(rows: list[dict], field: str) -> float | str:
    values = []
    for row in rows:
        try:
            value = float(row.get(field, ""))
        except (TypeError, ValueError):
            continue
        if value == value:
            values.append(value)
    return statistics.mean(values) if values else "N/A"


def _stats(rows: list[dict], field: str) -> dict[str, float | str]:
    values = []
    for row in rows:
        try:
            value = float(row.get(field, ""))
        except (TypeError, ValueError):
            continue
        if value == value:
            values.append(value)
    if not values:
        return {f"{field}_mean": "N/A", f"{field}_std": "N/A"}
    return {f"{field}_mean": statistics.mean(values),
            f"{field}_std": statistics.stdev(values) if len(values) > 1 else "N/A"}


def smoke_test(output: Path) -> None:
    """Exercise timing, resume identity, aggregation, N/A and optional columns."""
    value, timing = measure_stage(lambda: sum(range(1000)))
    assert value == 499500 and timing.seconds >= 0
    config = {"smoke_test": True, "seeds": list(SEEDS), "scenes": 18}
    store = EfficiencyStore(output, config)
    hardware = hardware_info()
    store.add_fold({"method": "MemoryEC", "protocol": "cross-network", "seed": 42,
                    "fold": 1, "offline_training_seconds": 12.0,
                    "peak_gpu_memory_mib": "N/A", "parameter_count": 1000,
                    "parameter_count_k": 1.0, "hardware_gpu": hardware["gpu"],
                    "software_environment": json.dumps(hardware), "timing_scope": "offline",
                    "status": "complete"})
    assert store.has_fold("MemoryEC", 42, 1)
    store.add_scene({"method": "CR-VAE", "protocol": "within-network", "seed": 42,
                     "network": 1, "scene": "Network1_amp", "target_estimation_seconds": timing.seconds,
                     "peak_gpu_memory_mib": "N/A", "parameter_count": 1000,
                     "parameter_count_k": 1.0, "hardware_gpu": hardware["gpu"],
                     "software_environment": json.dumps(hardware),
                     "timing_scope": "target fit + EC estimate", "status": "complete"})
    store.summarize()
    assert store.has_scene("CR-VAE", 42, "Network1_amp")
    with (output / "overall_summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    crvae = next(row for row in rows if row["method"] == "CR-VAE")
    memoryec = next(row for row in rows if row["method"] == "MemoryEC")
    assert crvae["offline_training_seconds_mean"] == "N/A"
    assert memoryec["offline_training_seconds_mean"] == "12.0"
    print("PASS smoke: synchronized stage-timer API, append/resume keys, N/A offline, CSV summaries")


def _import_module(name: str, path: Path):
    from types import ModuleType
    from contextlib import contextmanager

    parent = str(path.parent)
    if parent in sys.path:
        sys.path.remove(parent)
    sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module

    @contextmanager
    def isolated_vendor_namespaces():
        roots = ("model", "models", "utils")
        saved = {key: value for key, value in sys.modules.items()
                 if any(key == root or key.startswith(root + ".") for root in roots)}
        for key in saved:
            del sys.modules[key]
        try:
            for root in roots:
                package_dir = path.parent / root
                if not package_dir.is_dir():
                    continue
                init_file = package_dir / "__init__.py"
                if init_file.is_file():
                    package_spec = importlib.util.spec_from_file_location(
                        root, init_file, submodule_search_locations=[str(package_dir)]
                    )
                    if package_spec is None or package_spec.loader is None:
                        raise ImportError(f"Cannot isolate local package {root} from {package_dir}")
                    package = importlib.util.module_from_spec(package_spec)
                    sys.modules[root] = package
                    package_spec.loader.exec_module(package)
                else:
                    package = ModuleType(root)
                    package.__path__ = [str(package_dir)]
                    package.__package__ = root
                    sys.modules[root] = package
            yield
        finally:
            for key in tuple(sys.modules):
                if any(key == root or key.startswith(root + ".") for root in roots):
                    del sys.modules[key]
            sys.modules.update(saved)

    with isolated_vendor_namespaces():
        spec.loader.exec_module(module)
    return module


def _fold_for_scene(module: Any, families: dict, scene: str) -> int:
    for fold in range(1, 10):
        if scene in module.fold_split(fold, families)["test"]:
            return fold
    raise ValueError(f"Scene {scene} is absent from all nine test folds")


def _scene_network(scene: str) -> int:
    import re
    match = re.match(r"Network(\d+)", scene)
    if not match:
        raise ValueError(f"Unrecognized simulation scene: {scene}")
    return int(match.group(1))


def _run_memoryec(args: argparse.Namespace, store: EfficiencyStore) -> None:
    import torch

    from MemoryEC import main_Sim

    device = _resolve_device(args)
    sim_args = main_Sim.parse_args(["--device", str(device)])
    families = main_Sim.family_scenes()
    source_dir = main_Sim.OUTPUTS / main_Sim.experiment_name(sim_args)
    source_config = main_Sim.read_json(source_dir / "config.json") if (source_dir / "config.json").exists() else None
    if source_config is None:
        raise FileNotFoundError(f"MemoryEC source experiment config not found: {source_dir}")
    available_scenes = sorted(scene for scenes in families.values() for scene in scenes)
    if args.scene:
        if args.scene not in available_scenes:
            raise ValueError(f"Unknown simulation scene {args.scene}")
        selected_folds = [next(fold for fold in range(1, 10)
                               if args.scene in main_Sim.fold_split(fold, families)["test"])]
    else:
        selected_folds = [args.fold] if args.mode == "single" else list(range(1, 10))
    repeat_for_seed = {int(seed): index for index, seed in enumerate(source_config["seeds"], 1)}

    for seed in args.seeds:
        if seed not in repeat_for_seed:
            raise ValueError(f"Seed {seed} is absent from configured MemoryEC seeds {source_config['seeds']}")
        repeat = repeat_for_seed[seed]
        for fold in selected_folds:
            split = main_Sim.fold_split(fold, families)
            fold_dir = source_dir / f"repeat_{repeat:02d}" / f"fold_{fold:02d}" / "MemoryEC"
            checkpoint_path = fold_dir / "MemoryEC_best.pt"
            summary_path = fold_dir / "MemoryEC_train_summary.json"
            offline_seconds: float | str = "N/A"
            if checkpoint_path.is_file():
                if summary_path.is_file():
                    summary = main_Sim.read_json(summary_path)
                    offline_seconds = float(summary["elapsed_seconds"])
            else:
                isolated = ROOT / "outputs" / "profile_artifacts" / "MemoryEC" / f"seed_{seed}" / f"fold_{fold:02d}" / "MemoryEC"
                isolated.mkdir(parents=True, exist_ok=True)
                train_args = argparse.Namespace(**vars(sim_args))
                train_args.seed, train_args.repeat, train_args.fold = seed, repeat, fold
                train_args.device = str(device)
                train_args.ratio = 0.5
                train_args.split_scenes = split
                selection, timing = measure_stage(
                    lambda: main_Sim.train_and_select(train_args, split, isolated), device
                )
                checkpoint_path = Path(selection["checkpoint"])
                offline_seconds = timing.seconds
            if checkpoint_path.is_file():
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
                model = main_Sim.MemoryEC.from_config(checkpoint["model_config"]).to(device)
                model.load_state_dict(checkpoint["model_state"], strict=True)
                parameters = count_trainable_parameters(model)
            else:
                raise FileNotFoundError(f"MemoryEC checkpoint missing after training: {checkpoint_path}")
            store.add_fold({
                "method": "MemoryEC", "protocol": METHODS["MemoryEC"], "seed": seed,
                "fold": fold, "offline_training_seconds": offline_seconds,
                "peak_gpu_memory_mib": "N/A", "parameter_count": parameters,
                "parameter_count_k": parameters / 1000,
                "hardware_gpu": hardware_info(device)["gpu"],
                "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                "timing_scope": "complete six-train/two-validation-family offline fold; reused source summary when available",
                "status": "complete",
            })
            model.eval()
            target_scenes = [args.scene] if args.scene else split["test"]
            for scene in target_scenes:
                if args.resume and store.has_scene("MemoryEC", seed, scene):
                    print(f"Resume: skip MemoryEC seed={seed} scene={scene}", flush=True)
                    continue
                eval_args = argparse.Namespace(**vars(sim_args))
                eval_args.seed, eval_args.fold, eval_args.repeat = seed, fold, repeat
                eval_args.device = device
                eval_args.batch_size = sim_args.batch_size
                result, timing = measure_stage(
                    lambda scene=scene: main_Sim.aggregate_predictions(model, [scene], eval_args)[scene][0],
                    device,
                )
                store.add_scene({
                    "method": "MemoryEC", "protocol": METHODS["MemoryEC"],
                    "seed": seed, "network": _scene_network(scene), "scene": scene,
                    "target_estimation_seconds": timing.seconds,
                    "peak_gpu_memory_mib": timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else "N/A",
                    "parameter_count": parameters, "parameter_count_k": parameters / 1000,
                    "hardware_gpu": hardware_info(device)["gpu"],
                    "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                    "timing_scope": "frozen model inference over all 60 scene subjects; ends at continuous subject-mean EC matrix",
                    "status": "complete",
                })
                print(f"MemoryEC seed={seed} fold={fold} scene={scene}: target={timing.seconds:.4f}s peak={timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else 'N/A'} MiB params={parameters}", flush=True)


def _run_fsta(args: argparse.Namespace, store: EfficiencyStore) -> None:
    import torch

    module = _import_module("memoryec_efficiency_fsta", ROOT.parent / "baseline" / "FSTA-EC" / "run_simulations.py")
    device = _resolve_device(args)
    scene_map = {scene: sim for sim, scenes in module.SCENES.items() for scene in scenes}
    selected = ([args.scene] if args.scene else
                [module.SCENES["Sim1"][0]] if args.mode == "single" else
                [scene for scenes in module.SCENES.values() for scene in scenes])
    for seed in args.seeds:
        for scene in selected:
            if args.resume and store.has_scene("FSTA-EC", seed, scene):
                print(f"Resume: skip FSTA-EC seed={seed} scene={scene}", flush=True)
                continue
            data, _, _ = module.load_scene(scene, module.REPO_ROOT / "dataset")
            options = argparse.Namespace(
                seed=seed, runs=1, epochs=301, log_every=100,
                data_root=module.REPO_ROOT / "dataset",
                config_digests=set(),
            )
            scene_output = (store.output / "profile_artifacts" / "FSTA-EC"
                            / f"seed_{seed}" / scene)
            scene_output.mkdir(parents=True, exist_ok=True)
            requested = {
                "scenes": {scene_map[scene]: [scene]}, "runs": 1, "epochs": 301,
                "seed_start": seed, "threshold_ratio": 0.5, "batch_size": 32,
                "seed_policy": "one selected independent FSTA repetition per requested seed",
                "d_model": 16, "d_inner_hid": 64, "d_k": 8, "d_v": 8, "n_head": 2,
                "dropout": 0.2, "alpha_sp": 0.8, "warmup_steps": 4000, "lr_mul": 1.2,
                "betas": [0.9, 0.98], "data_root": str(options.data_root.resolve()),
            }
            digest, digests = module.prepare_output_config(scene_output, requested)
            options.config_digest, options.config_digests = digest, digests
            existing_runs = module.complete_runs(
                scene_output, options.epochs, scene, seed, digests, options.runs
            )
            if existing_runs:
                raise RuntimeError(
                    "FSTA-EC artifact exists without a matching efficiency record; "
                    f"refusing to report a cached run as a fresh timing: {scene_output}"
                )
            model_options = argparse.Namespace(
                nodes_num=data.shape[2], time_num=data.shape[1], d_model=16, d_inner_hid=64,
                d_k=8, d_v=8, n_head=2, alpha_sp=0.8, soft_threshold=0.5,
                dropout=0.2, num_hidden_layers=1, num_attention_heads=2, hidden_act="gelu",
                attention_probs_dropout_prob=0.5, hidden_dropout_prob=0.5, initializer_range=0.02,
                no_filters=False, model_name="FMLPRec", weight_decay=0.0,
                adam_beta1=0.9, adam_beta2=0.999, variance=5,
            )
            model = module.FSTA(model_options, data.shape[1], 16, 64, 2, 8, 8, dropout=0.2).to(device)
            parameters = count_trainable_parameters(model)
            records, timing = measure_stage(
                lambda: module.run_scene(scene_map[scene], scene, options, scene_output, device), device
            )
            store.add_scene({
                "method": "FSTA-EC", "protocol": METHODS["FSTA-EC"], "seed": seed,
                "network": _scene_network(scene), "scene": scene,
                "target_estimation_seconds": timing.seconds,
                "peak_gpu_memory_mib": timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else "N/A",
                "parameter_count": parameters, "parameter_count_k": parameters / 1000,
                "hardware_gpu": hardware_info(device)["gpu"],
                "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                "timing_scope": "one original 301-epoch target-specific FSTA training run and continuous EC matrix output; independent repeats not summed",
                "status": "complete",
            })
            print(f"FSTA-EC seed={seed} scene={scene}: target={timing.seconds:.4f}s peak={timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else 'N/A'} MiB params={parameters}", flush=True)


def _run_crvae(args: argparse.Namespace, store: EfficiencyStore) -> None:
    import numpy as np
    import torch

    module = _import_module("memoryec_efficiency_crvae", ROOT.parent / "baseline" / "CR-VAE" / "run_simulation.py")
    device = _resolve_device(args)
    all_scenes = sorted(path.stem for path in module.PROCESSED_DIR.glob("Network*.npz"))
    scenes = ([args.scene] if args.scene else
              ["Network1_amp"] if args.mode == "single" else all_scenes)
    options = argparse.Namespace(
        context=20, hidden=64, max_iter=1000, check_every=500, batch_size=2048,
        learning_rate=5e-2, lambda_sparse=0.1, lambda_ridge=0.0, ratio=0.3,
        verbose=0,
    )
    for seed in args.seeds:
        for scene in scenes:
            if args.resume and store.has_scene("CR-VAE", seed, scene):
                print(f"Resume: skip CR-VAE seed={seed} scene={scene}", flush=True)
                continue
            bold, target = module.load_scene(scene)
            output = ROOT / "outputs" / "profile_artifacts" / "CR-VAE" / f"seed_{seed}" / scene
            model = module.CRVAE(bold.shape[-1], np.ones((bold.shape[-1], bold.shape[-1]), dtype=np.float32), options.hidden)
            parameters = count_trainable_parameters(model)
            def fit_and_estimate():
                module.set_seed(seed)
                normalized = module.normalize_per_subject_roi(bold)
                series = torch.from_numpy(normalized).to(device)
                nodes = normalized.shape[-1]
                model = module.CRVAE(nodes, np.ones((nodes, nodes), dtype=np.float32), options.hidden).to(device)
                module.train_phase1(
                    model, series, context=options.context, lr=options.learning_rate,
                    max_iter=options.max_iter, lam=options.lambda_sparse,
                    lam_ridge=options.lambda_ridge, check_every=options.check_every,
                    batch_size=options.batch_size, verbose=options.verbose,
                )
                score = module.zero_diagonal(model.GC(threshold=False).detach().cpu().numpy().T.astype(np.float64))
                return score

            score, timing = measure_stage(fit_and_estimate, device)
            output.mkdir(parents=True, exist_ok=True)
            np.save(output / "ec_continuous.npy", score)
            store.add_scene({
                "method": "CR-VAE", "protocol": METHODS["CR-VAE"], "seed": seed,
                "network": _scene_network(scene), "scene": scene,
                "target_estimation_seconds": timing.seconds,
                "peak_gpu_memory_mib": timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else "N/A",
                "parameter_count": parameters, "parameter_count_k": parameters / 1000,
                "hardware_gpu": hardware_info(device)["gpu"],
                "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                "timing_scope": "target-specific CR-VAE training plus continuous GC matrix extraction; one seed run",
                "status": "complete",
            })
            print(f"CR-VAE seed={seed} scene={scene}: target={timing.seconds:.4f}s peak={timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else 'N/A'} MiB params={parameters}", flush=True)


def _run_srngc(args: argparse.Namespace, store: EfficiencyStore) -> None:
    import torch

    module = _import_module("memoryec_efficiency_srngc", ROOT.parent / "baseline" / "SRNGC" / "run_memoryec_simulation.py")
    device = _resolve_device(args)
    available = module.available_scenes()
    scenes = ([args.scene] if args.scene else
              ["Network1_amp"] if args.mode == "single" else available)
    options = argparse.Namespace(
        lag=1, max_epochs=2000, patience=50, batch_size=512,
        importance_batch_size=256, parameter_limit=len(module.PARAMETER_CANDIDATES),
        log_every=100, output_dir=ROOT / "outputs" / "profile_artifacts" / "F-SRNGC",
    )
    options.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for scene in scenes:
            if args.resume and store.has_scene("F-SRNGC", seed, scene):
                print(f"Resume: skip F-SRNGC seed={seed} scene={scene}", flush=True)
                continue
            result, timing = measure_stage(
                lambda: module.run_scene(scene, seed, options, device), device
            )
            model = module.build_model(result["nodes"], options.lag,
                                       result["selected_parameters"], device)
            parameters = count_trainable_parameters(model)
            store.add_scene({
                "method": "F-SRNGC", "protocol": METHODS["F-SRNGC"], "seed": seed,
                "network": _scene_network(scene), "scene": scene,
                "target_estimation_seconds": timing.seconds,
                "peak_gpu_memory_mib": timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else "N/A",
                "parameter_count": parameters, "parameter_count_k": parameters / 1000,
                "hardware_gpu": hardware_info(device)["gpu"],
                "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                "timing_scope": "four configured target-specific candidate fits + selected full-scene Info-Shap EC output; one seed run",
                "status": "complete",
            })
            print(f"F-SRNGC seed={seed} scene={scene}: target={timing.seconds:.4f}s peak={timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else 'N/A'} MiB params={parameters}", flush=True)


def _run_cross_neural(args: argparse.Namespace, store: EfficiencyStore, method: str) -> None:
    import torch

    baseline = method
    module_path = ROOT.parent / "baseline" / baseline / "run_simulation.py"
    module = _import_module(f"memoryec_efficiency_{baseline.lower()}", module_path)
    seed_options = [42, 1234, 2024]
    cli = ["--device", args.device, "--seeds", *map(str, seed_options)]
    model_args = module.parse_args(cli)
    model_args.ratio = 0.5
    device = _resolve_device(args)
    families = module.family_scenes()
    experiment = module.OUTPUTS / module.experiment_name(model_args)
    experiment_config = module._config(model_args, families) if method == "Transformer" else module.config(model_args, families)
    saved_config_path = experiment / "config.json"
    if not saved_config_path.is_file():
        raise FileNotFoundError(f"{method} source experiment config is missing: {saved_config_path}")
    saved_config = module.read_json(saved_config_path) if hasattr(module, "read_json") else json.loads(saved_config_path.read_text(encoding="utf-8"))
    if {key: value for key, value in saved_config.items() if key not in {"device"}} != {
        key: value for key, value in experiment_config.items() if key not in {"device"}
    }:
        raise ValueError(f"{method} source config does not match its current main-experiment defaults")
    selected_folds = [args.fold] if args.mode == "single" else list(range(1, 10))
    if args.scene:
        selected_folds = [_fold_for_scene(module, families, args.scene)]
    repeat_by_seed = {seed: index for index, seed in enumerate(seed_options, 1)}
    model_class = module.TransformerRelationModel if method == "Transformer" else module.ProtoNetEdgeModel

    for seed in args.seeds:
        for fold in selected_folds:
            split = module.fold_split(fold, families)
            target_scenes = [args.scene] if args.scene else split["test"]
            if any(scene not in split["test"] for scene in target_scenes):
                raise ValueError(f"Selected scene is not in {method} fold {fold} test split")
            repeat = repeat_by_seed[seed]
            fold_dir = experiment / f"repeat_{repeat:02d}" / f"fold_{fold:02d}" / method
            checkpoint_path = fold_dir / f"{method}_best.pt"
            run_path = fold_dir / "run.json"
            offline: float | str = "N/A"
            if checkpoint_path.is_file():
                if run_path.is_file():
                    run = json.loads(run_path.read_text(encoding="utf-8"))
                    if "elapsed_seconds" in run:
                        offline = float(run["elapsed_seconds"])
            else:
                isolated = ROOT / "outputs" / "profile_artifacts" / method / f"seed_{seed}" / f"fold_{fold:02d}"
                isolated.mkdir(parents=True, exist_ok=True)
                options = argparse.Namespace(**vars(model_args))
                options.seed, options.fold, options.device = seed, fold, device
                if method == "Transformer":
                    trained, train_timing = measure_stage(lambda: module.train_fold(options, split, isolated), device)
                else:
                    trained, train_timing = measure_stage(lambda: module.train_fold(options, split, isolated), device)
                offline = train_timing.seconds
                checkpoint_path = Path(trained["checkpoint"])
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"{method} checkpoint missing: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            config = checkpoint["model_config"]
            if method == "Transformer":
                model = model_class(hidden_dim=config["hidden_dim"], attention_heads=config["attention_heads"],
                                    dropout=config["dropout"], transformer_dim=config["transformer_dim"],
                                    feedforward_dim=config["feedforward_dim"]).to(device)
            else:
                model = model_class(hidden_dim=config["hidden_dim"], attention_heads=config["attention_heads"],
                                    dropout=config["dropout"], prototype_temperature=config["prototype_temperature"]).to(device)
            model.load_state_dict(checkpoint["model_state"], strict=True)
            model.eval()
            parameters = count_trainable_parameters(model)
            options = argparse.Namespace(**vars(model_args))
            options.seed, options.fold, options.device = seed, fold, device
            prototypes = prototype_counts = None
            if method == "ProtoNet":
                prototypes, prototype_counts = module.build_training_prototypes(model, split["train"], options, device)
            store.add_fold({
                "method": method, "protocol": METHODS[method], "seed": seed, "fold": fold,
                "offline_training_seconds": offline, "peak_gpu_memory_mib": "N/A",
                "parameter_count": parameters, "parameter_count_k": parameters / 1000,
                "hardware_gpu": hardware_info(device)["gpu"],
                "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                "timing_scope": "full six-train/two-validation-family model training; source run.json when available",
                "status": "complete",
            })
            for scene in target_scenes:
                if args.resume and store.has_scene(method, seed, scene):
                    print(f"Resume: skip {method} seed={seed} scene={scene}", flush=True)
                    continue
                if method == "Transformer":
                    predict = lambda scene=scene: module.aggregate_predictions(model, [scene], options)[scene][0]
                else:
                    predict = lambda scene=scene: module.aggregate_predictions(
                        model, [scene], prototypes, prototype_counts, options
                    )[scene][0]
                _, timing = measure_stage(predict, device)
                store.add_scene({
                    "method": method, "protocol": METHODS[method], "seed": seed,
                    "network": _scene_network(scene), "scene": scene,
                    "target_estimation_seconds": timing.seconds,
                    "peak_gpu_memory_mib": timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else "N/A",
                    "parameter_count": parameters, "parameter_count_k": parameters / 1000,
                    "hardware_gpu": hardware_info(device)["gpu"],
                    "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                    "timing_scope": "frozen inference over target scene subjects; ends at continuous subject-mean EC matrix",
                    "status": "complete",
                })
                print(f"{method} seed={seed} fold={fold} scene={scene}: target={timing.seconds:.4f}s peak={timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else 'N/A'} MiB params={parameters}", flush=True)


def _fit_acd_profile(module, seed: int, fold: int, split: dict, device, output: Path):
    import numpy as np
    import torch

    options = argparse.Namespace(
        seed=seed, fold=fold, output=output, epochs=500, batch_size=32,
        hidden_dim=256, learning_rate=5e-4, lr_decay=200, gamma=0.5,
        prediction_steps=10, variance=0.5, early_stopping=True, patience=50,
        save_checkpoint=True, save_subject_probabilities=False, smoke_test=False,
        resume=False,
    )
    module.validate_splits(split)
    train_data = module.SubjectDataset(split["train"])
    val_data = module.SubjectDataset(split["val"])
    timesteps = train_data.timesteps
    model_args = module.build_args(timesteps, device, options.prediction_steps, options.variance)
    encoder = module.MLPEncoder(model_args, timesteps, options.hidden_dim,
                                model_args.edge_types, do_prob=0.0, factor=True).to(device)
    decoder = module.MLPDecoder(model_args, 1, model_args.edge_types, options.hidden_dim,
                                options.hidden_dim, options.hidden_dim, do_prob=0.0,
                                skip_first=model_args.skip_first).to(device)
    optimizer = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=options.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=options.lr_decay, gamma=options.gamma)
    best_val, best_epoch, stale = float("inf"), 0, 0
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "best_model.pt"
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(options.epochs):
        encoder.train()
        decoder.train()
        for _, indices in module.make_batches(train_data, options.batch_size, True, seed + epoch):
            bold, relations, _, _, _ = module.collate(train_data, indices, device, permute_rois=True)
            nodes = bold.shape[1]
            model_args.num_atoms = nodes
            rel_rec, rel_send = module.relation_matrices(nodes, device)
            optimizer.zero_grad(set_to_none=True)
            losses, _, _, _ = module.forward_pass_and_eval(
                model_args, encoder, decoder, bold, relations, rel_rec, rel_send, hard=False,
            )
            losses["loss"].backward()
            optimizer.step()
        scheduler.step()
        encoder.eval()
        decoder.eval()
        val_losses = []
        with torch.no_grad():
            for _, indices in module.make_batches(val_data, options.batch_size, False, seed):
                bold, relations, _, _, _ = module.collate(val_data, indices, device)
                nodes = bold.shape[1]
                model_args.num_atoms = nodes
                rel_rec, rel_send = module.relation_matrices(nodes, device)
                losses, _, _, _ = module.forward_pass_and_eval(
                    model_args, encoder, decoder, bold, relations, rel_rec, rel_send,
                    hard=True, testing=True,
                )
                val_losses.append(float(losses["loss"].item()))
        val_loss = float(np.mean(val_losses))
        if val_loss < best_val:
            best_val, best_epoch, stale = val_loss, epoch + 1, 0
            torch.save({"encoder": encoder.state_dict(), "decoder": decoder.state_dict(),
                        "epoch": best_epoch, "val_loss": best_val}, checkpoint_path)
        else:
            stale += 1
            if options.early_stopping and stale >= options.patience:
                break
    elapsed = time.perf_counter() - started
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        peak = None
    best = torch.load(checkpoint_path, map_location=device, weights_only=False)
    encoder.load_state_dict(best["encoder"])
    decoder.load_state_dict(best["decoder"])
    parameters = count_trainable_parameters(encoder) + count_trainable_parameters(decoder)
    profile = {"offline_training_seconds": elapsed, "parameter_count": parameters,
               "best_epoch": best_epoch, "best_validation_loss": best_val,
               "peak_training_memory_mib": peak}
    (output / "training_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return encoder, decoder, model_args, profile


def _run_acd(args: argparse.Namespace, store: EfficiencyStore) -> None:
    import torch

    module = _import_module("memoryec_efficiency_acd", ROOT.parent / "baseline" / "ACD" / "run_memoryec_simulation.py")
    device = _resolve_device(args)
    families = module.find_families()
    folds = [args.fold] if args.mode == "single" else list(range(1, 10))
    if args.scene:
        folds = [_fold_for_scene(module, families, args.scene)]
    for seed in args.seeds:
        for fold in folds:
            split = module.fold_split(fold, families)
            scenes = [args.scene] if args.scene else split["test"]
            if any(scene not in split["test"] for scene in scenes):
                raise ValueError(f"Scene is not in ACD fold {fold} test partition")
            artifact_dir = ROOT / "outputs" / "profile_artifacts" / "ACD" / f"seed_{seed}" / f"fold_{fold:02d}"
            checkpoint_path = artifact_dir / "best_model.pt"
            profile_path = artifact_dir / "training_profile.json"
            if checkpoint_path.is_file() and profile_path.is_file():
                profile = json.loads(profile_path.read_text(encoding="utf-8"))
                train_data = module.SubjectDataset(split["train"])
                timesteps = train_data.timesteps
                options = argparse.Namespace(prediction_steps=10, variance=0.5, hidden_dim=256)
                model_args = module.build_args(timesteps, device, options.prediction_steps, options.variance)
                encoder = module.MLPEncoder(model_args, timesteps, options.hidden_dim,
                                            model_args.edge_types, do_prob=0.0, factor=True).to(device)
                decoder = module.MLPDecoder(model_args, 1, model_args.edge_types, options.hidden_dim,
                                            options.hidden_dim, options.hidden_dim, do_prob=0.0,
                                            skip_first=model_args.skip_first).to(device)
                state = torch.load(checkpoint_path, map_location=device, weights_only=False)
                encoder.load_state_dict(state["encoder"])
                decoder.load_state_dict(state["decoder"])
            else:
                encoder, decoder, model_args, profile = _fit_acd_profile(
                    module, seed, fold, split, device, artifact_dir
                )
            parameters = int(profile["parameter_count"])
            store.add_fold({
                "method": "ACD", "protocol": METHODS["ACD"], "seed": seed, "fold": fold,
                "offline_training_seconds": profile["offline_training_seconds"],
                "peak_gpu_memory_mib": profile.get("peak_training_memory_mib", "N/A"),
                "parameter_count": parameters, "parameter_count_k": parameters / 1000,
                "hardware_gpu": hardware_info(device)["gpu"],
                "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                "timing_scope": "ACD shared encoder/decoder fold training with original Gaussian NLL+KL validation checkpoint selection",
                "status": "complete",
            })
            for scene in scenes:
                if args.resume and store.has_scene("ACD", seed, scene):
                    continue
                dataset = module.SubjectDataset([scene])
                _, timing = measure_stage(
                    lambda dataset=dataset: module.aggregate_scene_predictions(
                        dataset,
                        module.score_model(encoder, dataset, 32, device, seed),
                        "test", False,
                    )[0][f"test__{scene}"],
                    device,
                )
                store.add_scene({
                    "method": "ACD", "protocol": METHODS["ACD"], "seed": seed,
                    "network": _scene_network(scene), "scene": scene,
                    "target_estimation_seconds": timing.seconds,
                    "peak_gpu_memory_mib": timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else "N/A",
                    "parameter_count": parameters, "parameter_count_k": parameters / 1000,
                    "hardware_gpu": hardware_info(device)["gpu"],
                    "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                    "timing_scope": "frozen encoder inference for all 60 target subjects and scene-average continuous EC matrix",
                    "status": "complete",
                })
                print(f"ACD seed={seed} fold={fold} scene={scene}: target={timing.seconds:.4f}s peak={timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else 'N/A'} MiB params={parameters}", flush=True)


def _fit_diffprior_profile(module, seed: int, fold: int, split: dict, device, output: Path):
    import torch

    options = argparse.Namespace(
        data_dir=module.PROCESSED_DIR, epochs=400, batch_size=64,
        inference_batch_size=1, hidden_dim=256, diffusion_steps=100,
        learning_rate=2.5e-4, lambda_diff=100.0, variance=5e-5,
        loss_scale=1e-5, prediction_steps=10, patience=0, log_every=100,
        save_subjects=True,
    )
    module.seed_all(seed)
    rng = __import__("numpy").random.default_rng(seed)
    train_subjects = module.load_subjects(split["train"], options.data_dir)
    val_subjects = module.load_subjects(split["val"], options.data_dir)
    model = module.make_model(options, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=options.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.5)
    best_loss, best_epoch = float("inf"), 0
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "best.pt"
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, options.epochs + 1):
        model.train()
        for _, states in module.batches(train_subjects, options.batch_size, rng):
            states = states.to(device)
            module.graph(model, states.shape[2], device)
            optimizer.zero_grad(set_to_none=True)
            loss = module.objective(model, states, options)
            (loss * options.loss_scale).backward()
            optimizer.step()
        scheduler.step()
        val_loss = module.validation(model, val_subjects, options, device)
        if val_loss < best_loss:
            best_loss, best_epoch = float(val_loss), epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "validation_loss": best_loss}, checkpoint_path)
    elapsed = time.perf_counter() - started
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        peak = None
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    parameters = count_trainable_parameters(model)
    profile = {"offline_training_seconds": elapsed, "parameter_count": parameters,
               "best_epoch": best_epoch, "best_validation_loss": best_loss,
               "peak_training_memory_mib": peak}
    (output / "training_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return model, options, profile


def _run_diffprior(args: argparse.Namespace, store: EfficiencyStore) -> None:
    import torch

    module = _import_module("memoryec_efficiency_diffprior", ROOT.parent / "baseline" / "Diffprior" / "run_memoryec_simulation.py")
    device = _resolve_device(args)
    families = {family: [] for family in range(1, 10)}
    for path in sorted(module.PROCESSED_DIR.glob("Network*.npz")):
        families[module.base_network(path.stem)].append(path.stem)
    folds = ([args.fold] if args.mode == "single" else list(range(1, 10)))
    if args.scene:
        folds = [_fold_for_scene(module, families, args.scene)]
    for seed in args.seeds:
        for fold in folds:
            split = module.fold_split(fold, families)
            scenes = [args.scene] if args.scene else split["test"]
            if any(scene not in split["test"] for scene in scenes):
                raise ValueError(f"Scene is not in Diff-prior fold {fold} test partition")
            artifact_dir = ROOT / "outputs" / "profile_artifacts" / "Diff-prior (MPM)" / f"seed_{seed}" / f"fold_{fold:02d}"
            checkpoint_path = artifact_dir / "best.pt"
            profile_path = artifact_dir / "training_profile.json"
            if checkpoint_path.is_file() and profile_path.is_file():
                options = argparse.Namespace(
                    data_dir=module.PROCESSED_DIR, epochs=400, batch_size=64,
                    inference_batch_size=1, hidden_dim=256, diffusion_steps=100,
                    learning_rate=2.5e-4, lambda_diff=100.0, variance=5e-5,
                    loss_scale=1e-5, prediction_steps=10, patience=0, log_every=100,
                    save_subjects=True,
                )
                model = module.make_model(options, device)
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint["model"], strict=True)
                profile = json.loads(profile_path.read_text(encoding="utf-8"))
            else:
                model, options, profile = _fit_diffprior_profile(module, seed, fold, split, device, artifact_dir)
            parameters = int(profile["parameter_count"])
            store.add_fold({
                "method": "Diff-prior (MPM)", "protocol": METHODS["Diff-prior (MPM)"],
                "seed": seed, "fold": fold,
                "offline_training_seconds": profile["offline_training_seconds"],
                "peak_gpu_memory_mib": profile.get("peak_training_memory_mib", "N/A"),
                "parameter_count": parameters, "parameter_count_k": parameters / 1000,
                "hardware_gpu": hardware_info(device)["gpu"],
                "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                "timing_scope": "official MPM+Diffusion Prior 400-epoch unsupervised source-family fold training",
                "status": "complete",
            })
            model.eval()
            for scene in scenes:
                if args.resume and store.has_scene("Diff-prior (MPM)", seed, scene):
                    continue
                subjects = module.load_subjects([scene], options.data_dir)
                matrices, timing = measure_stage(lambda: module.infer(model, subjects, options, device), device)
                selected = [matrix for entry, matrix in zip(subjects, matrices) if entry[0] == scene]
                if len(selected) != 60:
                    raise RuntimeError(f"Expected 60 target subject EC matrices for {scene}, got {len(selected)}")
                store.add_scene({
                    "method": "Diff-prior (MPM)", "protocol": METHODS["Diff-prior (MPM)"],
                    "seed": seed, "network": _scene_network(scene), "scene": scene,
                    "target_estimation_seconds": timing.seconds,
                    "peak_gpu_memory_mib": timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else "N/A",
                    "parameter_count": parameters, "parameter_count_k": parameters / 1000,
                    "hardware_gpu": hardware_info(device)["gpu"],
                    "software_environment": json.dumps(hardware_info(device), sort_keys=True),
                    "timing_scope": "frozen MPM+Diff-prior inference on all target subject windows and continuous scene-average EC output",
                    "status": "complete",
                })
                print(f"Diff-prior seed={seed} fold={fold} scene={scene}: target={timing.seconds:.4f}s peak={timing.peak_gpu_memory_mib if timing.peak_gpu_memory_mib is not None else 'N/A'} MiB params={parameters}", flush=True)


def run_selected(args: argparse.Namespace, store: EfficiencyStore) -> None:
    runners = {
        "MemoryEC": _run_memoryec, "FSTA-EC": _run_fsta,
        "CR-VAE": _run_crvae, "F-SRNGC": _run_srngc,
        "Transformer": lambda options, state: _run_cross_neural(options, state, "Transformer"),
        "ProtoNet": lambda options, state: _run_cross_neural(options, state, "ProtoNet"),
        "ACD": _run_acd,
        "Diff-prior (MPM)": _run_diffprior,
    }
    unsupported = [method for method in args.methods if method not in runners]
    if unsupported:
        raise NotImplementedError(
            "Adapters are not yet connected for: " + ", ".join(unsupported)
        )
    for method in args.methods:
        runners[method](args, store)
    store.summarize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true", help="reuse complete records in the efficiency output")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=("single", "full"), default="single")
    parser.add_argument("--fold", type=int, choices=range(1, 10), default=1)
    parser.add_argument("--scene", help="Profile one target scene")
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Output directory must remain under MemoryEC/efficiency")
    if args.smoke_test:
        smoke_test(output / "smoke_test")
        return
    config = {
        "analysis": "Computational Efficiency Analysis",
        "methods": args.methods,
        "protocols": {method: METHODS[method] for method in args.methods},
        "seeds": args.seeds,
        "network_families": list(NETWORKS),
        "scene_count": 18,
        "data_root": str((ROOT.parent / "data" / "simulation" / "processed").resolve()),
        "timing": "perf_counter; CUDA synchronized before/after; target scope ends at continuous EC matrix",
        "gpu_memory": "max_memory_allocated after reset_peak_memory_stats; N/A on CPU",
        "within_network_scope": "target-specific training + EC estimation; offline training is N/A",
        "cross_network_scope": "offline source-fold training separated from frozen target inference/EC estimation",
        "hardware_software": hardware_info(args.device),
        "resume_requested": args.resume,
        "mode": args.mode,
        "fold": args.fold if args.mode == "single" else None,
        "scene": args.scene,
        "status": "selected registered method adapters will run with their existing main-experiment settings",
    }
    store = EfficiencyStore(output, config)
    run_selected(args, store)
    print(f"Saved efficiency records under {output}")


if __name__ == "__main__":
    main()
