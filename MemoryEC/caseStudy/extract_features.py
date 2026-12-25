"""Extract matched subject metadata, Pearson FC, and raw MemoryEC EC matrices."""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MemoryEC.caseStudy.common import (
    AAL90_LABELS,
    ATLAS_PATH,
    DEFAULT_CHECKPOINT,
    DEFAULT_OUTPUT_DIR,
    RAW_DATA_DIR,
    PHENOTYPE_PATH,
    ROI_COUNT,
    ROI_DIR,
    aal_system,
    safe_float,
    save_json,
    write_csv,
)
from MemoryEC.model.memory_ec import MemoryEC


METADATA_FIELDS = [
    "subject_index", "subject_id", "file_id", "roi_file", "diagnosis", "label_asd",
    "site", "age", "sex_code", "sex", "mean_fd", "num_fd", "percent_fd", "dvars",
    "func_outlier", "func_quality", "qc_rater_1", "qc_func_rater_2", "qc_func_rater_3",
    "timepoints", "source_roi_count",
]


def read_phenotypes(path: Path) -> dict[int, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return {int(float(row["SUB_ID"])): row for row in csv.DictReader(handle)}


def collect_subjects(max_subjects: int | None = None) -> list[dict]:
    phenotypes = read_phenotypes(PHENOTYPE_PATH)
    subjects = []
    for path in sorted(ROI_DIR.glob("*_rois_aal.1D")):
        match = re.search(r"(\d+)_rois_aal$", path.stem)
        if match is None:
            continue
        subject_id = int(match.group(1))
        phenotype = phenotypes.get(subject_id)
        if phenotype is None or phenotype.get("DX_GROUP") not in {"1", "2"}:
            continue
        subjects.append({"subject_id": subject_id, "path": path, "phenotype": phenotype})
    if max_subjects is None or max_subjects >= len(subjects):
        return subjects
    asd = [row for row in subjects if row["phenotype"]["DX_GROUP"] == "1"]
    hc = [row for row in subjects if row["phenotype"]["DX_GROUP"] == "2"]
    first = max_subjects // 2
    return sorted(asd[:first] + hc[: max_subjects - first], key=lambda row: row["path"].name)


def load_subject_data(subjects: list[dict]) -> tuple[list[np.ndarray], list[dict], list[str], int]:
    bold_data = []
    metadata = []
    roi_codes = None
    source_counts = set()
    for index, subject in enumerate(subjects):
        path = subject["path"]
        with path.open(encoding="utf-8") as handle:
            current_codes = handle.readline().strip().split()[:ROI_COUNT]
        if len(current_codes) != ROI_COUNT:
            raise ValueError(f"Expected {ROI_COUNT} ROI labels in {path}")
        if roi_codes is None:
            roi_codes = current_codes
        elif current_codes != roi_codes:
            raise ValueError(f"ROI ordering mismatch in {path}")
        full_bold = np.loadtxt(path, skiprows=1, dtype=np.float32)
        if full_bold.ndim == 1:
            full_bold = full_bold[None, :]
        source_counts.add(full_bold.shape[1])
        if full_bold.shape[1] < ROI_COUNT:
            raise ValueError(f"Expected at least {ROI_COUNT} ROI columns in {path}")
        bold = full_bold[:, :ROI_COUNT]
        if not np.isfinite(bold).all():
            raise ValueError(f"Non-finite BOLD values in {path}")
        phenotype = subject["phenotype"]
        sex_code = phenotype.get("SEX", "")
        metadata.append({
            "subject_index": index,
            "subject_id": subject["subject_id"],
            "file_id": phenotype.get("FILE_ID", ""),
            "roi_file": str(path.relative_to(PROJECT_ROOT)),
            "diagnosis": "ASD" if phenotype["DX_GROUP"] == "1" else "HC",
            "label_asd": int(phenotype["DX_GROUP"] == "1"),
            "site": phenotype.get("SITE_ID", ""),
            "age": safe_float(phenotype.get("AGE_AT_SCAN")),
            "sex_code": sex_code,
            "sex": {"1": "Male", "2": "Female"}.get(sex_code, "Unknown"),
            "mean_fd": safe_float(phenotype.get("func_mean_fd")),
            "num_fd": safe_float(phenotype.get("func_num_fd")),
            "percent_fd": safe_float(phenotype.get("func_perc_fd")),
            "dvars": safe_float(phenotype.get("func_dvars")),
            "func_outlier": safe_float(phenotype.get("func_outlier")),
            "func_quality": safe_float(phenotype.get("func_quality")),
            "qc_rater_1": phenotype.get("qc_rater_1", ""),
            "qc_func_rater_2": phenotype.get("qc_func_rater_2", ""),
            "qc_func_rater_3": phenotype.get("qc_func_rater_3", ""),
            "timepoints": bold.shape[0],
            "source_roi_count": full_bold.shape[1],
        })
        bold_data.append(bold)
    if len(source_counts) != 1:
        raise ValueError(f"Inconsistent source ROI counts: {sorted(source_counts)}")
    return bold_data, metadata, roi_codes or [], source_counts.pop()


def atlas_metadata(roi_codes: list[str]) -> list[dict]:
    expected_codes = [f"#{code}" for code, _ in AAL90_LABELS]
    if roi_codes != expected_codes:
        raise ValueError("ABIDE ROI header does not match the expected AAL90 code ordering")
    image = nib.load(ATLAS_PATH)
    atlas = np.asanyarray(image.dataobj)
    rows = []
    for index, (code, label) in enumerate(AAL90_LABELS):
        voxels = np.argwhere(atlas == code)
        if voxels.size == 0:
            raise ValueError(f"Atlas contains no voxels for AAL code {code}")
        world = nib.affines.apply_affine(image.affine, voxels).mean(axis=0)
        rows.append({
            "roi_index": index,
            "aal_code": code,
            "roi_label": label,
            "hemisphere": "L" if label.endswith("_L") else "R",
            "network": aal_system(label),
            "mni_x": float(world[0]),
            "mni_y": float(world[1]),
            "mni_z": float(world[2]),
            "voxel_count": int(voxels.shape[0]),
            "coordinate_definition": "center of mass of matching label in AAL116_MNI152NLin6Asym.nii.gz",
        })
    return rows


def extract_matrices(
    bold_data: list[np.ndarray],
    checkpoint_path: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MemoryEC.from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().requires_grad_(False)
    subject_count = len(bold_data)
    fc = np.empty((subject_count, ROI_COUNT, ROI_COUNT), dtype=np.float32)
    ec = np.zeros((subject_count, ROI_COUNT, ROI_COUNT), dtype=np.float32)
    for index, bold in enumerate(bold_data):
        centered = bold.astype(np.float64) - bold.mean(axis=0, keepdims=True)
        denominator = np.sqrt(np.sum(centered * centered, axis=0))
        current = centered.T @ centered
        current /= np.where(denominator[:, None] * denominator[None, :] > 0, denominator[:, None] * denominator[None, :], 1.0)
        current[denominator == 0, :] = 0.0
        current[:, denominator == 0] = 0.0
        np.fill_diagonal(current, 1.0)
        fc[index] = current.astype(np.float32)
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, bold in enumerate(bold_data):
        by_length[bold.shape[0]].append(index)
    upper_i, upper_j = np.triu_indices(ROI_COUNT, k=1)
    total_batches = sum(math.ceil(len(indices) / batch_size) for indices in by_length.values())
    completed = 0
    with torch.inference_mode():
        for length, indices in sorted(by_length.items()):
            for start in range(0, len(indices), batch_size):
                selected = indices[start : start + batch_size]
                batch = torch.from_numpy(np.stack([bold_data[i] for i in selected])).to(device)
                _, auxiliary = model(batch, return_aux=True)
                probabilities = auxiliary["relation_probs"]
                forward = probabilities[:, upper_i, upper_j, 1] + probabilities[:, upper_i, upper_j, 3]
                reverse = probabilities[:, upper_i, upper_j, 2] + probabilities[:, upper_i, upper_j, 3]
                ec[np.asarray(selected)[:, None], upper_i[None, :], upper_j[None, :]] = forward.cpu().numpy()
                ec[np.asarray(selected)[:, None], upper_j[None, :], upper_i[None, :]] = reverse.cpu().numpy()
                completed += 1
                if completed == 1 or completed % 25 == 0 or completed == total_batches:
                    print(f"EC extraction batch {completed}/{total_batches}", flush=True)
    metadata = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_selection": checkpoint.get("selection"),
        "model_config": checkpoint["model_config"],
        "ec_definition": "continuous marginal relation probability; E[i,j] is source ROI i to target ROI j",
        "ec_forward_formula": "P(i->j only) + P(bidirectional)",
        "binarized": False,
    }
    return fc, ec, metadata


def run(output_dir: Path, checkpoint: Path, device_name: str, batch_size: int, max_subjects: int | None) -> None:
    raw_dir = output_dir / "raw_data"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    subjects = collect_subjects(max_subjects=max_subjects)
    bold_data, metadata, roi_codes, source_roi_count = load_subject_data(subjects)
    roi_rows = atlas_metadata(roi_codes)
    fc, ec, inference = extract_matrices(bold_data, checkpoint, device, batch_size)
    if not np.allclose(fc, fc.transpose(0, 2, 1), atol=1e-6):
        raise AssertionError("Pearson FC matrices are not symmetric")
    if not np.allclose(np.diagonal(ec, axis1=1, axis2=2), 0.0):
        raise AssertionError("EC diagonal must be zero")
    write_csv(raw_dir / "subject_metadata.csv", metadata, METADATA_FIELDS)
    write_csv(raw_dir / "roi_metadata.csv", roi_rows)
    np.save(raw_dir / "fc_matrices.npy", fc)
    np.save(raw_dir / "ec_matrices.npy", ec)
    save_json(raw_dir / "extraction_manifest.json", {
        "dataset": "ABIDE-I C-PAC filt_noglobal",
        "subject_count": len(subjects),
        "class_counts": {
            "ASD": sum(row["diagnosis"] == "ASD" for row in metadata),
            "HC": sum(row["diagnosis"] == "HC" for row in metadata),
        },
        "roi_count": ROI_COUNT,
        "source_roi_count": source_roi_count,
        "excluded_trailing_roi_count": source_roi_count - ROI_COUNT,
        "atlas": str(ATLAS_PATH.resolve()),
        "roi_order_verified": True,
        "fc_definition": "subject-level Pearson correlation of AAL90 ROI time series",
        "device": str(device),
        **inference,
    })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-subjects", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments.output_dir, arguments.checkpoint, arguments.device, arguments.batch_size, arguments.max_subjects)
