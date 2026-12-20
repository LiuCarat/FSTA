"""Reproduce FSTA-EC simulation baselines on Sanchez-Romero scenes."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.optim as optim

BASELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASELINE_DIR.parents[2]
for import_path in (BASELINE_DIR, REPO_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from model.FSTA import FSTA
from model.Optim import ScheduledOptim
from utils.utils import change01, loss_func, softThres


SCENES = {
    "Sim1": ["Network1_amp"],
    "Sim2": ["Network2_amp"],
    "Sim3": ["Network3_amp"],
    "Sim4": ["Network4_amp"],
    "Sim5": ["Network5_amp", "Network5_cont", "Network5_cont_p3n7", "Network5_cont_p7n3"],
    "Sim6": ["Network6_amp", "Network6_cont"],
    "Sim7": ["Network7_amp", "Network7_cont"],
    "Sim8": ["Network8_amp_amp", "Network8_amp_cont", "Network8_cont_amp"],
    "Sim9": ["Network9_amp_amp", "Network9_amp_cont", "Network9_cont_amp"],
}
METRICS = ("precision", "recall", "f1", "accuracy", "shd")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def load_scene(scene: str, root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    network_dir = root / "SanchezRomero2019_SimpleNetworks" / scene
    data_dir = network_dir / "data_fslfilter"
    paths = sorted(data_dir.glob("BOLDfslfilter_*.txt"))
    if len(paths) != 60:
        raise ValueError(f"{scene}: expected 60 subject files, found {len(paths)} in {data_dir}")
    data = np.stack([np.loadtxt(path, delimiter="\t", skiprows=1, dtype=np.float32) for path in paths])
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError(f"Invalid data array for {scene}: {data.shape}")
    matrix_data = sio.loadmat(network_dir / "Amatrices.mat")
    matrices = np.asarray(matrix_data["aa"])
    if matrices.ndim != 3 or matrices.shape[1:] != (data.shape[2], data.shape[2]):
        raise ValueError(f"Unexpected Amatrices shape for {scene}: {matrices.shape}")
    graph_path = network_dir / "graph" / f"{scene}.txt"
    if not graph_path.is_file():
        raise FileNotFoundError(f"Missing MemoryEC reference graph: {graph_path}")
    reference = np.zeros((data.shape[2], data.shape[2]), dtype=np.uint8)
    import re
    for source, target in re.findall(r"X(\d+)\s*-->\s*X(\d+)", graph_path.read_text(encoding="utf-8")):
        source_index, target_index = int(source) - 1, int(target) - 1
        if not (0 <= source_index < data.shape[2] and 0 <= target_index < data.shape[2]):
            raise ValueError(f"Out-of-range edge in reference graph for {scene}: {source} --> {target}")
        reference[source_index, target_index] = 1
    if reference.sum() == 0:
        raise ValueError(f"Empty MemoryEC reference graph for {scene}: {graph_path}")
    return data, reference, [path.name for path in paths]


def metric_values(prediction: np.ndarray, target: np.ndarray, exclude_diagonal: bool) -> dict:
    pred = prediction.astype(bool)
    truth = target.astype(bool)
    if exclude_diagonal:
        mask = ~np.eye(target.shape[0], dtype=bool)
        pred, truth = pred[mask], truth[mask]
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    tn = int(np.count_nonzero(~pred & ~truth))
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "accuracy": float((tp + tn) / (tp + fp + fn + tn)), "shd": int(fp + fn)}


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def config_digest(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def prepare_output_config(output_dir: Path, requested: dict) -> tuple[str, set[str]]:
    config_path = output_dir / "experiment_config.json"
    if not config_path.exists():
        if any(output_dir.iterdir()):
            raise RuntimeError(f"Non-empty output directory lacks experiment_config.json: {output_dir}")
        config_path.write_text(json.dumps(requested, indent=2), encoding="utf-8")
        digest = config_digest(requested)
        return digest, {digest}

    existing = read_json(config_path)
    compatible_digests = set(existing.pop("compatible_config_digests", []))
    previous_digest = config_digest(existing)
    existing_scenes = existing.get("scenes", {})
    requested_scenes = requested.get("scenes", {})

    def normalize_scenes(scenes: dict) -> dict[str, list[str]]:
        return {key: value if isinstance(value, list) else [value] for key, value in scenes.items()}

    old_normalized = normalize_scenes(existing_scenes)
    new_normalized = normalize_scenes(requested_scenes)
    old_core = {key: value for key, value in existing.items() if key != "scenes"}
    new_core = {key: value for key, value in requested.items() if key != "scenes"}
    if old_core != new_core:
        raise RuntimeError(f"Experiment parameters differ from {config_path}; use a fresh output directory")
    if any(new_normalized.get(key) != value for key, value in old_normalized.items()):
        raise RuntimeError(f"Existing scene mappings conflict with {config_path}")

    current_digest = config_digest(requested)
    if previous_digest != current_digest:
        compatible_digests.add(previous_digest)
    expanded = dict(requested)
    expanded["compatible_config_digests"] = sorted(compatible_digests)
    temporary = config_path.with_suffix(".json.part")
    temporary.write_text(json.dumps(expanded, indent=2), encoding="utf-8")
    os.replace(temporary, config_path)
    return current_digest, compatible_digests | {current_digest}


def complete_runs(scene_dir: Path, epochs: int, scene: str, seed_start: int,
                  config_digests: set[str], run_limit: int) -> dict[int, dict]:
    results = {}
    for result_path in scene_dir.glob("run_*/result.json"):
        try:
            result = read_json(result_path)
            run_id = int(result_path.parent.name.removeprefix("run_"))
            expected = {"scene": scene, "run": run_id, "seed": seed_start,
                        "completed_epochs": epochs}
            if run_id < 1 or run_id > run_limit:
                raise RuntimeError(f"Unexpected run directory: {result_path.parent}")
            for key, value in expected.items():
                if result.get(key) != value:
                    raise RuntimeError(f"Resume metadata mismatch ({key}) in {result_path}")
            if result.get("config_digest") not in config_digests:
                raise RuntimeError(f"Resume configuration mismatch in {result_path}")
            required_artifacts = ("training.csv", "ec_continuous.csv", "ec_binary.csv", "rng_state.pt")
            if not all((result_path.parent / name).is_file() for name in required_artifacts):
                raise RuntimeError(f"Incomplete result artifacts for {result_path.parent}")
            results[run_id] = result
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    return results


def summarize(output: Path, records: list[dict], seeds: list[int], runs: int, epochs: int) -> None:
    scene_rows = list(records)
    write_csv(scene_rows, output / "scene_results.csv")

    grouped: dict[tuple[int, int], list[dict]] = {}
    for row in scene_rows:
        grouped.setdefault((int(row["run"]), int(row["network"])), []).append(row)
    family_rows = []
    for (repeat, network), rows in sorted(grouped.items()):
        item = {"repeat": repeat, "seed": int(rows[0]["seed"]), "network": network,
                "scenes": ";".join(sorted({row["scene"] for row in rows})), "scene_count": len(rows)}
        for protocol in ("official", "memoryec"):
            for metric in METRICS:
                values = np.asarray([row[f"{protocol}_{metric}"] for row in rows], dtype=float)
                item[f"{protocol}_{metric}_mean"] = float(values.mean())
                item[f"{protocol}_{metric}_std"] = float(values.std())
        family_rows.append(item)
    write_csv(family_rows, output / "family_results.csv")
    network_rows = []
    for network in sorted({int(row["network"]) for row in family_rows}):
        rows = [row for row in family_rows if int(row["network"]) == network]
        item = {"network": network, "repeats": len(rows),
                "scenes": ";".join(sorted({scene for row in rows for scene in row["scenes"].split(";")}))}
        for protocol in ("official", "memoryec"):
            for metric in METRICS:
                values = np.asarray([row[f"{protocol}_{metric}_mean"] for row in rows], dtype=float)
                item[f"{protocol}_{metric}_mean"] = float(values.mean())
                item[f"{protocol}_{metric}_std"] = float(values.std())
        network_rows.append(item)
    write_csv(network_rows, output / "network_results.csv")
    summary = {"seeds": seeds, "runs_per_scene": runs, "epochs": epochs, "threshold_ratio": 0.5,
               "network_scenes": SCENES, "aggregation": "scene metrics equally averaged within repeat, then population mean/std across repeats",
               "official_accuracy_includes_diagonal": True, "memoryec_metrics_exclude_diagonal": True,
               "completed_runs": len(scene_rows), "results": network_rows}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def print_table(rows: list[dict], protocol: str, title: str, runs: int) -> None:
    print("\n" + "=" * 50, flush=True)
    print(f"FSTA-EC | Simulation Results | {runs} Runs | {title}", flush=True)
    print("=" * 50, flush=True)
    print(f"{'Dataset':<10}{'Metric':<18}{'FSTA-EC':>20}", flush=True)
    print("-" * 50, flush=True)
    for row in sorted(rows, key=lambda value: int(value["network"])):
        for index, metric in enumerate(METRICS):
            label = f"Sim{row['network']}" if index == 0 else ""
            mean = row[f"{protocol}_{metric}_mean"]
            std = row[f"{protocol}_{metric}_std"]
            metric_label = "SHD" if metric == "shd" else metric.title()
            print(f"{label:<10}{metric_label:<18}{mean:.2f}±{std:.2f}", flush=True)
        print("-" * 50, flush=True)
    print("=" * 50, flush=True)


def run_scene(sim: str, scene: str, args, output: Path, device: torch.device) -> list[dict]:
    scene_dir = output / scene
    scene_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    data, truth, subject_names = load_scene(scene, args.data_root)
    prior = complete_runs(scene_dir, args.epochs, scene, args.seed, args.config_digests, args.runs)
    completed_ids = sorted(prior)
    if completed_ids and completed_ids != list(range(1, completed_ids[-1] + 1)):
        raise RuntimeError(f"Completed runs are not a contiguous prefix in {scene_dir}; refusing an unsafe RNG resume")
    if completed_ids:
        rng_path = scene_dir / f"run_{completed_ids[-1]:02d}" / "rng_state.pt"
        restore_rng_state(torch.load(rng_path, map_location="cpu", weights_only=False))
    tensor = torch.from_numpy(data).to(device)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tensor), batch_size=32, shuffle=False)
    run_records = []
    for run_id in range(1, args.runs + 1):
        if run_id in prior:
            run_records.append(prior[run_id])
            print(f"{sim} {scene} Run {run_id:02d}/{args.runs} already complete; skipping.", flush=True)
            continue
        seed = args.seed
        options = argparse.Namespace(
            nodes_num=data.shape[2], time_num=data.shape[1], d_model=16, d_inner_hid=64,
            d_k=8, d_v=8, n_head=2, alpha_sp=0.8, soft_threshold=0.5,
            dropout=0.2, num_hidden_layers=1, num_attention_heads=2, hidden_act="gelu",
            attention_probs_dropout_prob=0.5, hidden_dropout_prob=0.5, initializer_range=0.02,
            no_filters=False, model_name="FMLPRec", weight_decay=0.0,
            adam_beta1=0.9, adam_beta2=0.999, variance=5,
        )
        model = FSTA(options, data.shape[1], 16, 64, 2, 8, 8, dropout=0.2).to(device)
        optimizer = ScheduledOptim(optim.Adam([{"params": model.parameters()}], betas=(0.9, 0.98), eps=1e-09),
                                   1.2, 16, 4000)
        criterion = loss_func(alpha_sp=0.8).to(device)
        run_dir = scene_dir / f"run_{run_id:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "training.csv"
        log_tmp = run_dir / "training.csv.part"
        log_handle = log_tmp.open("w", newline="", encoding="utf-8")
        fields = ["sim", "scene", "run", "seed", "epoch", "loss", "threshold"] + [f"official_{m}" for m in METRICS] + [f"memoryec_{m}" for m in METRICS]
        writer = csv.DictWriter(log_handle, fieldnames=fields)
        writer.writeheader()
        last = None
        for epoch in range(args.epochs):
            model.train()
            batch_losses, batch_adjs = [], []
            for (batch,) in loader:
                optimizer.zero_grad()
                prediction, attention = model(batch)
                loss = criterion(prediction, attention, batch)
                loss.backward()
                optimizer.step_and_update_lr()
                batch_losses.append(float(loss.detach().cpu()))
                batch_adjs.append(attention.detach().cpu().numpy())
            loss_value = float(np.mean(batch_losses))
            continuous = np.mean(batch_adjs, axis=0).T
            eval_matrix = continuous.copy()
            np.fill_diagonal(eval_matrix, 0)
            threshold = float(softThres(eval_matrix, 0.5))
            binary = change01(eval_matrix, threshold).astype(np.uint8)
            official = metric_values(binary, truth, exclude_diagonal=False)
            memoryec = metric_values(binary, truth, exclude_diagonal=True)
            last = {"run": run_id, "seed": seed, "completed_epochs": epoch + 1,
                    "threshold": threshold, "loss": loss_value, "official": official, "memoryec": memoryec}
            logrow = {"sim": sim, "scene": scene, "run": run_id, "seed": seed, "epoch": epoch,
                      "loss": loss_value, "threshold": threshold}
            logrow.update({f"official_{key}": value for key, value in official.items()})
            logrow.update({f"memoryec_{key}": value for key, value in memoryec.items()})
            writer.writerow(logrow)
            log_handle.flush()
            if epoch % args.log_every == 0 or epoch == args.epochs - 1:
                print(f"{sim} {scene} Run {run_id:02d}/{args.runs} Epoch {epoch:03d}/{args.epochs - 1} Loss {loss_value:.6f} "
                      f"P {official['precision']:.4f} R {official['recall']:.4f} F1 {official['f1']:.4f} "
                      f"Acc {official['accuracy']:.4f} SHD {official['shd']}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        log_handle.close()
        os.replace(log_tmp, log_path)
        assert last is not None
        last["completed_epochs"] = args.epochs
        last["sim"] = sim
        last["scene"] = scene
        last["network"] = int(scene[7:].split("_")[0])
        last["subject_files"] = subject_names
        last["config_digest"] = args.config_digest
        np.savetxt(run_dir / "ec_continuous.csv", continuous, delimiter=",", fmt="%.10g")
        np.savetxt(run_dir / "ec_binary.csv", binary, delimiter=",", fmt="%d")
        rng_tmp = run_dir / "rng_state.pt.part"
        torch.save(capture_rng_state(), rng_tmp)
        os.replace(rng_tmp, run_dir / "rng_state.pt")
        payload = last.copy()
        for key, value in official.items():
            payload[f"official_{key}"] = value
        for key, value in memoryec.items():
            payload[f"memoryec_{key}"] = value
        result_tmp = run_dir / "result.json.part"
        result_tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(result_tmp, run_dir / "result.json")
        run_records.append(payload)
    return run_records


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--output-dir", type=Path, default=BASELINE_DIR / "out" / "simulations")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=20, help="Use 20 for the paper reproduction")
    parser.add_argument("--epochs", type=int, default=301, help="Use 301 for the paper reproduction")
    parser.add_argument("--log-every", type=int, default=100, help="Console metric interval in epochs")
    parser.add_argument("--sim", choices=tuple(SCENES), help="Run one Network family Sim1–Sim9; omit to run all")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.runs < 1 or args.epochs < 1 or args.log_every < 1:
        raise ValueError("runs, epochs, and log-every must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to start the requested GPU experiment")
    device = torch.device(f"cuda:{args.gpu_id}")
    torch.cuda.set_device(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    experiment_config = {
        "scenes": SCENES, "runs": args.runs, "epochs": args.epochs,
        "seed_start": args.seed, "threshold_ratio": 0.5, "batch_size": 32,
        "seed_policy": "seed once at the start of each Sim; continue the RNG stream across runs",
        "d_model": 16, "d_inner_hid": 64, "d_k": 8, "d_v": 8, "n_head": 2,
        "dropout": 0.2, "alpha_sp": 0.8, "warmup_steps": 4000, "lr_mul": 1.2,
        "betas": [0.9, 0.98], "data_root": str(args.data_root.resolve()),
    }
    args.config_digest, args.config_digests = prepare_output_config(args.output_dir, experiment_config)
    selected_scenes = {args.sim: SCENES[args.sim]} if args.sim else SCENES
    all_records = []
    for sim, scenes in selected_scenes.items():
        sim_records = []
        for scene in scenes:
            print(f"\nStarting {sim}: {scene} ({args.runs} runs × {args.epochs} epochs)", flush=True)
            sim_records.extend(run_scene(sim, scene, args, args.output_dir, device))
        all_records.extend(sim_records)
        records_by_repeat: dict[int, list[dict]] = {}
        for item in sim_records:
            records_by_repeat.setdefault(int(item["run"]), []).append(item)
        repeat_metrics = {protocol: {metric: [] for metric in METRICS} for protocol in ("official", "memoryec")}
        for repeat, rows in sorted(records_by_repeat.items()):
            if len(rows) != len(scenes):
                raise RuntimeError(f"{sim} repeat {repeat} has {len(rows)}/{len(scenes)} scenario results")
            for protocol in repeat_metrics:
                for metric in METRICS:
                    repeat_metrics[protocol][metric].append(float(np.mean([row[f"{protocol}_{metric}"] for row in rows])))
        for protocol in repeat_metrics:
            if len(records_by_repeat) != args.runs:
                raise RuntimeError(f"{sim} has {len(records_by_repeat)}/{args.runs} completed repeats")
            rendered = ", ".join(
                f"{metric} {np.mean(values):.2f}±{np.std(values):.2f}"
                for metric, values in repeat_metrics[protocol].items()
            )
            print(f"{sim} {args.runs}-run Mean ± Std | {protocol}: {rendered}", flush=True)
        completed_records = []
        for family_scenes in SCENES.values():
            for scene in family_scenes:
                completed_records.extend(complete_runs(
                    args.output_dir / scene, args.epochs, scene, args.seed,
                    args.config_digests, args.runs,
                ).values())
        summarize(args.output_dir, completed_records, [args.seed], args.runs, args.epochs)
    final_records = []
    for scenes in SCENES.values():
        for scene in scenes:
            final_records.extend(complete_runs(
                args.output_dir / scene, args.epochs, scene, args.seed,
                args.config_digests, args.runs,
            ).values())
    summarize(args.output_dir, final_records, [args.seed], args.runs, args.epochs)
    network_rows = read_json(args.output_dir / "summary.json")["results"]
    print_table(network_rows, "official", "Official FSTA Metrics (Accuracy includes diagonal)", args.runs)
    print_table(network_rows, "memoryec", "MemoryEC Unified Metrics (diagonal excluded)", args.runs)


if __name__ == "__main__":
    main()
