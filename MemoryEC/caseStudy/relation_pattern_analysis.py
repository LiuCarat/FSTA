"""Extract and analyze the four MemoryEC relation probabilities for ABIDE-I."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from MemoryEC.caseStudy.common import DEFAULT_CHECKPOINT, DEFAULT_OUTPUT_DIR, bh_fdr, build_design, hc3_ols, read_csv, write_csv
from MemoryEC.caseStudy.extract_features import collect_subjects, load_subject_data
from MemoryEC.model.memory_ec import MemoryEC


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = DEFAULT_OUTPUT_DIR
DEFAULT_OUTPUT = DEFAULT_OUTPUT_DIR / "relation_analysis"
RELATION_NAMES = ("Null", "Forward", "Reverse", "Reciprocal")
ROI_COUNT = 90
SUBJECT_BATCH_SIZE = 16


def relation_pairs() -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(ROI_COUNT, k=1)


def load_bold_in_metadata_order(input_dir: Path) -> tuple[list[np.ndarray], list[dict[str, str]]]:
    metadata = read_csv(input_dir / "raw_data" / "subject_metadata.csv")
    subjects = collect_subjects()
    subject_ids = [int(row["subject_id"]) for row in metadata]
    discovered_ids = [int(row["subject_id"]) for row in subjects]
    if subject_ids != discovered_ids:
        raise ValueError("ABIDE-I subject order/IDs do not exactly match the existing case-study metadata")
    bold, _, roi_codes, source_roi_count = load_subject_data(subjects)
    if source_roi_count != 116 or len(roi_codes) != ROI_COUNT:
        raise ValueError(f"Unexpected input ROI configuration: source={source_roi_count}, used={len(roi_codes)}")
    return bold, metadata


def extract_relation_probabilities(
    bold: list[np.ndarray], checkpoint_path: Path, device: torch.device, batch_size: int
) -> tuple[np.ndarray, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("epoch") != 158 or checkpoint.get("selection") != "best":
        raise ValueError("Expected the existing Seed 42 best checkpoint selected at Epoch 158")
    model = MemoryEC.from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    model.requires_grad_(False)
    model.requires_grad_(False)
    upper_i, upper_j = relation_pairs()
    output = np.empty((len(bold), len(upper_i), 4), dtype=np.float32)
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, time_series in enumerate(bold):
        by_length[time_series.shape[0]].append(index)
    total_batches = sum(math.ceil(len(indices) / batch_size) for indices in by_length.values())
    completed = 0
    with torch.inference_mode():
        for length, indices in sorted(by_length.items()):
            for start in range(0, len(indices), batch_size):
                selected = indices[start : start + batch_size]
                batch = torch.from_numpy(np.stack([bold[index] for index in selected])).to(device)
                _, auxiliary = model(batch, return_aux=True)
                probabilities = auxiliary["relation_probs"][:, upper_i, upper_j, :]
                if probabilities.shape != (len(selected), len(upper_i), 4):
                    raise ValueError(f"Unexpected relation_probs shape: {tuple(probabilities.shape)}")
                output[np.asarray(selected)] = probabilities.cpu().numpy()
                completed += 1
                if completed == 1 or completed % 25 == 0 or completed == total_batches:
                    print(f"Relation inference batch {completed}/{total_batches}", flush=True)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite relation probabilities found")
    if output.min() < -1e-6 or output.max() > 1 + 1e-6:
        raise ValueError("Relation probability outside [0, 1]")
    metadata = {
        "checkpoint": str(checkpoint_path.resolve()),
        "seed": 42,
        "epoch": int(checkpoint["epoch"]),
        "selection": checkpoint["selection"],
        "subject_count": len(bold),
        "roi_count": ROI_COUNT,
        "unordered_pair_count": int(len(upper_i)),
        "relation_order": list(RELATION_NAMES),
        "pair_order": "NumPy upper triangle row-major order: i<j",
        "forward_reverse_reference": "Forward means i->j and Reverse means j->i for each stored i<j pair",
        "inference": "frozen checkpoint, eval mode, torch.inference_mode",
    }
    return output, metadata


def mean_ci(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    sem = stats.sem(values)
    half_width = float(stats.t.ppf((1 + confidence) / 2, len(values) - 1) * sem)
    return mean, sd, mean - half_width, mean + half_width


def welch_difference(group_asd: np.ndarray, group_hc: np.ndarray) -> dict[str, float]:
    difference = float(group_asd.mean() - group_hc.mean())
    result = stats.ttest_ind(group_asd, group_hc, equal_var=False)
    var_a, var_h = group_asd.var(ddof=1), group_hc.var(ddof=1)
    se2 = var_a / len(group_asd) + var_h / len(group_hc)
    df = se2**2 / ((var_a / len(group_asd)) ** 2 / (len(group_asd) - 1) + (var_h / len(group_hc)) ** 2 / (len(group_hc) - 1))
    half_width = stats.t.ppf(0.975, df) * np.sqrt(se2)
    return {"difference_asd_minus_hc": difference, "difference_ci95_low": float(difference - half_width), "difference_ci95_high": float(difference + half_width), "welch_p": float(result.pvalue)}


def build_representative_outputs(
    output_dir: Path,
    representative_rows: list[dict[str, str]],
    metadata: list[dict[str, str]],
    relation_probs: np.ndarray,
    existing_ec: np.ndarray,
    existing_fc: np.ndarray,
) -> dict:
    upper_i, upper_j = relation_pairs()
    pair_lookup = {(int(i), int(j)): index for index, (i, j) in enumerate(zip(upper_i, upper_j, strict=True))}
    labels = np.asarray([int(row["label_asd"]) for row in metadata])
    asd, hc = labels == 1, labels == 0
    subject_rows = []
    summary_rows = []
    validation_max_forward_error = 0.0
    validation_max_reverse_error = 0.0
    for representative in representative_rows:
        source = int(representative["source_roi"])
        target = int(representative["target_roi"])
        i, j = sorted((source, target))
        pair_index = pair_lookup[(i, j)]
        stored = relation_probs[:, pair_index, :]
        if source == i:
            null, forward, reverse, reciprocal = stored.T
        else:
            null, reverse, forward, reciprocal = stored.T
        forward_ec = existing_ec[:, source, target]
        reverse_ec = existing_ec[:, target, source]
        validation_max_forward_error = max(validation_max_forward_error, float(np.max(np.abs(forward + reciprocal - forward_ec))))
        validation_max_reverse_error = max(validation_max_reverse_error, float(np.max(np.abs(reverse + reciprocal - reverse_ec))))
        total = null + forward + reverse + reciprocal
        if not np.allclose(total, 1.0, atol=1e-6):
            raise AssertionError(f"Relation probabilities do not sum to one for pair {source}->{target}")
        fc_values = existing_fc[:, source, target]
        values = {"Null": null, "Forward": forward, "Reverse": reverse, "Reciprocal": reciprocal}
        for subject_index, subject in enumerate(metadata):
            subject_rows.append({
                "representative_rank": representative["representative_rank"],
                "source_roi": source,
                "target_roi": target,
                "source_label": representative["source_label"],
                "target_label": representative["target_label"],
                "subject_index": subject_index,
                "subject_id": subject["subject_id"],
                "diagnosis": subject["diagnosis"],
                "label_asd": subject["label_asd"],
                "site": subject["site"],
                "age": subject["age"],
                "sex": subject["sex"],
                "mean_fd": subject["mean_fd"],
                "pearson_fc": fc_values[subject_index],
                "null_probability": null[subject_index],
                "forward_probability_source_to_target": forward[subject_index],
                "reverse_probability_target_to_source": reverse[subject_index],
                "reciprocal_probability": reciprocal[subject_index],
                "probability_sum": total[subject_index],
                "forward_ec_check": forward_ec[subject_index],
                "reverse_ec_check": reverse_ec[subject_index],
                "fc_ec_status": representative["fc_ec_status"],
            })
        for relation_name, relation_values in values.items():
            asd_stats = mean_ci(relation_values[asd])
            hc_stats = mean_ci(relation_values[hc])
            difference = welch_difference(relation_values[asd], relation_values[hc])
            summary_rows.append({
                "representative_rank": representative["representative_rank"],
                "source_roi": source,
                "target_roi": target,
                "source_label": representative["source_label"],
                "target_label": representative["target_label"],
                "relation": relation_name,
                "asd_n": int(asd.sum()),
                "asd_mean": asd_stats[0],
                "asd_sd": asd_stats[1],
                "asd_ci95_low": asd_stats[2],
                "asd_ci95_high": asd_stats[3],
                "hc_n": int(hc.sum()),
                "hc_mean": hc_stats[0],
                "hc_sd": hc_stats[1],
                "hc_ci95_low": hc_stats[2],
                "hc_ci95_high": hc_stats[3],
                **difference,
                "fc_ec_status": representative["fc_ec_status"],
                "inference_note": "descriptive relation-pattern comparison; Welch test unadjusted",
            })
    write_csv(output_dir / "representative_relation_subject_values.csv", subject_rows)
    write_csv(output_dir / "representative_relation_group_statistics.csv", summary_rows)
    return {
        "representative_pair_count": len(representative_rows),
        "max_probability_sum_abs_error": float(max(abs(float(row["probability_sum"]) - 1.0) for row in subject_rows)),
        "max_forward_ec_identity_abs_error": validation_max_forward_error,
        "max_reverse_ec_identity_abs_error": validation_max_reverse_error,
    }


def reciprocal_group_analysis(
    output_dir: Path,
    relation_probs: np.ndarray,
    metadata: list[dict[str, str]],
    roi_metadata: list[dict[str, str]],
) -> dict:
    design, complete, design_names = build_design(metadata)
    labels = np.asarray([int(row["label_asd"]) for row in metadata])[complete]
    reciprocal = relation_probs[complete, :, 3].astype(np.float64)
    adjusted = hc3_ols(design, reciprocal)
    q_values = np.asarray(bh_fdr(adjusted["p"]))
    upper_i, upper_j = relation_pairs()
    rows = []
    for pair_index, (i, j) in enumerate(zip(upper_i, upper_j, strict=True)):
        asd_values = reciprocal[labels == 1, pair_index]
        hc_values = reciprocal[labels == 0, pair_index]
        asd_stats = mean_ci(asd_values)
        hc_stats = mean_ci(hc_values)
        rows.append({
            "pair_index": pair_index,
            "roi_i": int(i),
            "roi_j": int(j),
            "roi_i_label": roi_metadata[i]["roi_label"],
            "roi_j_label": roi_metadata[j]["roi_label"],
            "network_i": roi_metadata[i]["network"],
            "network_j": roi_metadata[j]["network"],
            "asd_n": int((labels == 1).sum()),
            "asd_reciprocal_mean": asd_stats[0],
            "asd_reciprocal_sd": asd_stats[1],
            "asd_reciprocal_ci95_low": asd_stats[2],
            "asd_reciprocal_ci95_high": asd_stats[3],
            "hc_n": int((labels == 0).sum()),
            "hc_reciprocal_mean": hc_stats[0],
            "hc_reciprocal_sd": hc_stats[1],
            "hc_reciprocal_ci95_low": hc_stats[2],
            "hc_reciprocal_ci95_high": hc_stats[3],
            "adjusted_beta_asd_minus_hc": adjusted["beta"][pair_index],
            "ci95_low": adjusted["ci_low"][pair_index],
            "ci95_high": adjusted["ci_high"][pair_index],
            "p_value_hc3": adjusted["p"][pair_index],
            "q_value_bh": q_values[pair_index],
            "fdr_significant_q_lt_0.05": bool(q_values[pair_index] < 0.05),
            "analysis_subjects": int(complete.sum()),
        })
    write_csv(output_dir / "reciprocal_all_roi_pairs.csv", rows)
    significant = [row for row in rows if row["fdr_significant_q_lt_0.05"]]
    write_csv(output_dir / "reciprocal_significant_roi_pairs.csv", significant, list(rows[0]) if rows else [])
    return {
        "complete_case_count": int(complete.sum()),
        "design_columns": design_names,
        "reciprocal_fdr_significant_pair_count": len(significant),
        "reciprocal_min_q": float(np.nanmin(q_values)),
    }


def run(input_dir: Path, output_dir: Path, checkpoint_path: Path, device_name: str, batch_size: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = input_dir / "raw_data"
    metadata = read_csv(raw_dir / "subject_metadata.csv")
    roi_metadata = read_csv(raw_dir / "roi_metadata.csv")
    representative_path = input_dir / "representative_pairs" / "representative_robust_pairs.csv"
    representative_rows = read_csv(representative_path)
    if len(metadata) != 871 or len(representative_rows) != 3:
        raise ValueError(f"Expected 871 subjects and exactly 3 preselected pairs; got {len(metadata)} and {len(representative_rows)}")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    bold, _ = load_bold_in_metadata_order(input_dir)
    relation_probs, manifest = extract_relation_probabilities(bold, checkpoint_path, device, batch_size)
    pairs_i, pairs_j = relation_pairs()
    np.save(output_dir / "relation_probs.npy", relation_probs)
    write_csv(output_dir / "relation_pair_index.csv", [
        {"pair_index": index, "roi_i": int(i), "roi_j": int(j), "roi_i_label": roi_metadata[i]["roi_label"], "roi_j_label": roi_metadata[j]["roi_label"], "relation_order": "Null,Forward(i->j),Reverse(j->i),Reciprocal"}
        for index, (i, j) in enumerate(zip(pairs_i, pairs_j, strict=True))
    ])
    existing_ec = np.load(raw_dir / "ec_matrices.npy", mmap_mode="r")
    existing_fc = np.load(raw_dir / "fc_matrices.npy", mmap_mode="r")
    representative_validation = build_representative_outputs(
        output_dir, representative_rows, metadata, relation_probs, existing_ec, existing_fc
    )
    reciprocal_summary = reciprocal_group_analysis(output_dir, relation_probs, metadata, roi_metadata)
    manifest.update(representative_validation)
    manifest.update(reciprocal_summary)
    manifest["probability_sum_max_abs_error_all_pairs"] = float(np.max(np.abs(relation_probs.sum(axis=2) - 1.0)))
    manifest["relation_probabilities_shape"] = list(relation_probs.shape)
    manifest["relation_probabilities_file"] = "relation_probs.npy"
    manifest["images_generated"] = False
    (output_dir / "relation_analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(
        "# MemoryEC Relation Pattern Analysis\n\n"
        "The saved tensor has shape `(subjects, 4005 unordered ROI pairs, 4 relations)`. Pair order is `i<j` in upper-triangle row-major order. "
        "For each pair, Forward is `i→j`, Reverse is `j→i`, and Reciprocal is bidirectional. For representative rows whose source ROI is the larger index, Forward/Reverse are swapped when mapping from the canonical pair tensor so they match the selected source→target direction.\n\n"
        "The model is the frozen Seed 42, Epoch 158 best checkpoint. Reciprocal group tests use the existing complete-case OLS design and HC3 two-sided t p-values; BH-FDR is across all 4005 pairs. Representative relation summaries are descriptive and use unadjusted Welch comparisons.\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=SUBJECT_BATCH_SIZE)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.input_dir, args.output_dir, args.checkpoint, args.device, args.batch_size)
