"""Run the original FSTA-EC implementation on the repository datasets.

The upstream scripts assume a different checkout layout and Windows path
separators.  This entry point keeps the original model and loss, but adapts
the input readers to ``dataset/SanchezRomero2019_SimpleNetworks`` and
``dataset/MTLnet``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.optim as optim

BASELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASELINE_DIR.parents[2]
for path in (BASELINE_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model.FSTA import FSTA
from model.Optim import ScheduledOptim
from utils.FourierAttUtils import set_seed
from utils.utils import cal_metrics, change01, loss_func, real_data_label, softThres


def _default_dataset_root() -> Path:
    return REPO_ROOT / "dataset"


def _read_sanchez(root: Path, network: str, max_subjects: int | None):
    network_root = root / "SanchezRomero2019_SimpleNetworks" / network
    data_root = network_root / "data_fslfilter"
    paths = sorted(data_root.glob("*.txt"))
    if max_subjects is not None:
        paths = paths[:max_subjects]
    if not paths:
        raise FileNotFoundError(f"No Sanchez time-series files found in {data_root}")

    subjects = []
    for path in paths:
        values = np.loadtxt(path, dtype=np.float32, delimiter="\t", skiprows=1)
        if values.ndim == 1:
            values = values[None, :]
        subjects.append(values)
    shape = subjects[0].shape
    if any(subject.shape != shape for subject in subjects):
        raise ValueError(f"Sanchez files do not have a common shape: {shape}")

    ground_truth = None
    matrices_path = network_root / "Amatrices.mat"
    if matrices_path.is_file():
        matrices = sio.loadmat(matrices_path).get("aa")
        if matrices is not None:
            matrices = np.asarray(matrices)
            if matrices.ndim == 3 and matrices.shape[1:] == (shape[1], shape[1]):
                ground_truth = (np.mean(matrices, axis=0) > 0).astype(np.int64)
    return np.stack(subjects), ground_truth, [path.name for path in paths]


def _read_mtlnet(root: Path, hemisphere: str, max_subjects: int | None):
    functional_root = root / "MTLnet" / "functional"
    hemisphere_code = {"left": "L", "right": "R"}.get(hemisphere.lower())
    if hemisphere_code is None:
        raise ValueError(f"Unsupported MTLnet hemisphere: {hemisphere}")
    paths = sorted(functional_root.glob(f"S*/res_tcourse_{hemisphere_code}.txt"))
    if not paths:
        raise FileNotFoundError(
            f"No MTLnet {hemisphere!r} time-series files found in {functional_root}"
        )

    raw_subjects = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            header = handle.readline().split()
            if len(header) != 2:
                raise ValueError(f"Unexpected MTLnet header in {path}: {header}")
            node_count, time_count = map(int, header)
            rows = []
            for line in handle:
                fields = line.split()
                if len(fields) != time_count + 1:
                    raise ValueError(f"Unexpected row length in {path}: {len(fields)}")
                rows.append([float(value) for value in fields[1:]])
        values = np.asarray(rows, dtype=np.float32)
        if values.shape != (node_count, time_count):
            raise ValueError(f"Unexpected MTLnet shape in {path}: {values.shape}")
        roi_names = [line.split()[0] for line in path.read_text(encoding="utf-8").splitlines()[1:]]
        raw_subjects.append((path, values.T, roi_names))

    length_counts = {}
    for _, values, _ in raw_subjects:
        length_counts[values.shape[0]] = length_counts.get(values.shape[0], 0) + 1
    target_length = max(length_counts, key=length_counts.get)
    complete_subjects = [item for item in raw_subjects if item[1].shape[0] == target_length]
    excluded = [path.parent.name for path, _, _ in raw_subjects if path.parent.name not in {
        item[0].parent.name for item in complete_subjects
    }]
    if excluded:
        print(
            f"Excluding incomplete MTLnet scans {excluded}; "
            f"using the modal scan length of {target_length} points."
        )
    if max_subjects is not None:
        complete_subjects = complete_subjects[:max_subjects]

    required = {
        "CA1": ("CA1",),
        "CA23DG": ("CA2", "DG", "CA3"),
        "SUB": ("SUB",),
        "ERC": ("ERC",),
        "BA35": ("BA35",),
        "BA36": ("BA36",),
        "PHC": ("PHC",),
    }
    subjects, names = [], []
    for path, values, roi_names in complete_subjects:
        roi_indices = {}
        for target, source_suffixes in required.items():
            found = [
                index for index, roi_name in enumerate(roi_names)
                if any(roi_name.endswith(f"_{suffix}") for suffix in source_suffixes)
            ]
            if len(found) != len(source_suffixes):
                raise ValueError(
                    f"Could not map source ROIs {source_suffixes} to {target} in {path}"
                )
            roi_indices[target] = found
        aggregated = np.stack(
            [values[:, roi_indices[target]].mean(axis=1) for target in required],
            axis=1,
        )
        subjects.append(aggregated)
        names.append(path.parent.name)
    data = np.stack(subjects)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite values remain in the selected 7-ROI MTLnet data")
    return data, real_data_label(hemisphere), names


def load_dataset(args):
    if args.dataset == "sanchez":
        data, ground_truth, names = _read_sanchez(
            args.data_root, args.network, args.max_subjects
        )
    else:
        data, ground_truth, names = _read_mtlnet(
            args.data_root, args.hemisphere, args.max_subjects
        )
    if args.ground_truth is not None:
        ground_truth = np.loadtxt(args.ground_truth, delimiter=args.ground_truth_delimiter)
    if args.standardize:
        mean = data.mean(axis=1, keepdims=True)
        std = data.std(axis=1, keepdims=True)
        data = (data - mean) / np.maximum(std, 1e-6)
    if not np.isfinite(data).all():
        raise ValueError("Input time series contain non-finite values")
    return data.astype(np.float32), ground_truth, names


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    losses, attentions = [], []
    for (batch,) in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        output, attention = model(batch)
        loss = criterion(output, attention, batch)
        loss.backward()
        optimizer.step_and_update_lr()
        losses.append(float(loss.detach().cpu()))
        attentions.append(attention.detach().cpu().numpy())
    return float(np.mean(losses)), np.mean(attentions, axis=0).T


def build_args(args, data):
    args.nodes_num = data.shape[2]
    args.time_num = data.shape[1]
    args.num_hidden_layers = 1
    args.no_filters = False
    args.hidden_act = "gelu"
    args.hidden_dropout_prob = 0.5
    args.initializer_range = 0.02
    return args


def run(args):
    set_seed(args.seed)
    device = torch.device(
        f"cuda:{args.gpu_id}" if args.gpu_id >= 0 and torch.cuda.is_available() else "cpu"
    )
    data, ground_truth, names = load_dataset(args)
    args = build_args(args, data)
    tensor = torch.from_numpy(data).to(device)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(tensor),
        batch_size=args.batch_size,
        shuffle=False,
    )
    output_dir = args.output_dir / args.dataset
    if args.dataset == "mtlnet":
        output_dir = output_dir / args.hemisphere
    output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = []

    for run_index in range(args.runs):
        model = FSTA(
            opt=args,
            time_num=args.time_num,
            d_model=args.d_model,
            d_inner=args.d_inner_hid,
            n_head=args.n_head,
            d_k=args.d_k,
            d_v=args.d_v,
            dropout=args.dropout,
        ).to(device)
        optimizer = ScheduledOptim(
            optim.Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9),
            args.lr_mul,
            args.d_model,
            args.n_warmup_steps,
        )
        criterion = loss_func(alpha_sp=args.alpha_sp).to(device)
        adj = None
        for epoch in range(args.epochs):
            loss, adj = train_epoch(model, loader, optimizer, criterion, device)
            if epoch % args.log_every == 0 or epoch == args.epochs - 1:
                print(f"run={run_index + 1} epoch={epoch} loss={loss:.6f}")

        continuous = copy.deepcopy(adj)
        np.fill_diagonal(adj, 0)
        threshold = softThres(adj, args.soft_threshold)
        binary = change01(adj, threshold)
        result = {"run": run_index + 1, "loss": loss, "threshold": float(threshold)}
        if ground_truth is not None:
            if ground_truth.shape != binary.shape:
                raise ValueError(
                    f"Ground truth shape {ground_truth.shape} does not match EC {binary.shape}"
                )
            precision, recall, f1, accuracy, shd = cal_metrics(binary, ground_truth)
            result.update(
                {
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1": float(f1),
                    "accuracy": float(accuracy),
                    "shd": int(shd),
                }
            )
            predicted = binary.astype(bool)
            reference = ground_truth.astype(bool)
            np.fill_diagonal(predicted, False)
            np.fill_diagonal(reference, False)
            result.update(
                {
                    "true_positive_edges": int(np.count_nonzero(predicted & reference)),
                    "false_positive_edges": int(np.count_nonzero(predicted & ~reference)),
                    "false_negative_edges": int(np.count_nonzero(~predicted & reference)),
                }
            )
        all_metrics.append(result)
        np.savetxt(output_dir / f"run_{run_index + 1:02d}_ec.txt", continuous, fmt="%.8f", delimiter="\t")
        np.savetxt(output_dir / f"run_{run_index + 1:02d}_ec_binary.txt", binary, fmt="%d", delimiter="\t")

    summary = {}
    if all_metrics and "precision" in all_metrics[0]:
        for key in (
            "precision",
            "recall",
            "f1",
            "accuracy",
            "shd",
            "true_positive_edges",
            "false_positive_edges",
            "false_negative_edges",
        ):
            values = np.asarray([metric[key] for metric in all_metrics], dtype=np.float64)
            summary[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }

    metadata = {
        "dataset": args.dataset,
        "network": args.network,
        "hemisphere": args.hemisphere,
        "subjects": names,
        "data_shape": list(data.shape),
        "device": str(device),
        "config": vars(args),
        "metrics": all_metrics,
        "summary": summary,
    }
    (output_dir / "summary.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(f"Saved FSTA-EC outputs to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("sanchez", "mtlnet"), default="mtlnet")
    parser.add_argument("--data-root", type=Path, default=_default_dataset_root())
    parser.add_argument("--network", default="Network1_amp")
    parser.add_argument("--hemisphere", choices=("left", "right"), default="right")
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument("--ground-truth-delimiter", default="\t")
    parser.add_argument("--max-subjects", type=int)
    parser.add_argument("--standardize", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", type=Path, default=BASELINE_DIR / "out")
    parser.add_argument("--epochs", type=int, default=301)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--d-model", type=int, default=16)
    parser.add_argument("--d-inner-hid", type=int, default=64)
    parser.add_argument("--d-k", type=int, default=8)
    parser.add_argument("--d-v", type=int, default=8)
    parser.add_argument("--n-head", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--alpha-sp", type=float, default=0.8)
    parser.add_argument("--soft-threshold", type=float, default=0.5)
    parser.add_argument("--n-warmup-steps", type=int, default=4000)
    parser.add_argument("--lr-mul", type=float, default=1.2)
    return parser.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")
    run(parse_args())
