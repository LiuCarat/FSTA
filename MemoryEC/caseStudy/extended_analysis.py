"""Post-process existing case-study matrices without model inference or plotting."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from MemoryEC.caseStudy.common import DEFAULT_OUTPUT_DIR, bh_fdr, build_design, hc3_ols, read_csv, write_csv


ROI_COUNT = 90
ALPHA = 0.05


def as_float(value: str) -> float:
    return float(value) if value not in ("", None) else float("nan")


def load_pair_rows(path: Path) -> dict[tuple[int, int], dict[str, str]]:
    rows = read_csv(path)
    return {(int(row["roi_i"]), int(row["roi_j"])): row for row in rows}


def make_directed_rows(
    pair_rows: dict[tuple[int, int], dict[str, str]],
    roi_metadata: list[dict[str, str]],
    original_effect: dict[tuple[int, int], dict[str, float]],
    centered_effect: dict[tuple[int, int], dict[str, float]],
    original_q_cutoff: float = ALPHA,
) -> list[dict]:
    rows = []
    for (i, j), pair in pair_rows.items():
        for source, target, direction in ((i, j, "i_to_j"), (j, i, "j_to_i")):
            original = original_effect[(source, target)]
            centered = centered_effect[(source, target)]
            rows.append({
                "source_roi": source,
                "target_roi": target,
                "source_label": roi_metadata[source]["roi_label"],
                "target_label": roi_metadata[target]["roi_label"],
                "source_network": roi_metadata[source]["network"],
                "target_network": roi_metadata[target]["network"],
                "pair_index": pair["pair_index"],
                "pair_direction": direction,
                "asd_mean_ec": pair[f"ec_{direction}_asd"],
                "hc_mean_ec": pair[f"ec_{direction}_hc"],
                "original_adjusted_beta": original["beta"],
                "original_ci95_low": original["ci_low"],
                "original_ci95_high": original["ci_high"],
                "original_p": original["p"],
                "original_q": original["q"],
                "centered_asd_mean_ec": centered["asd_mean"],
                "centered_hc_mean_ec": centered["hc_mean"],
                "centered_adjusted_beta": centered["beta"],
                "centered_ci95_low": centered["ci_low"],
                "centered_ci95_high": centered["ci_high"],
                "centered_p": centered["p"],
                "centered_q": centered["q"],
                "effect_direction_original": "increase" if original["beta"] > 0 else "decrease",
                "effect_direction_centered": "increase" if centered["beta"] > 0 else "decrease",
                "original_fdr_significant": bool(original["q"] < original_q_cutoff),
                "centered_fdr_significant": bool(centered["q"] < ALPHA),
                "robust_significant": bool(original["q"] < original_q_cutoff and centered["q"] < ALPHA and original["beta"] * centered["beta"] > 0),
                "fc_equivalence_p": pair["p_equivalence"],
                "fc_ec_joint_q": pair["q_joint"],
                "fc_ec_joint_passed": pair["significant_joint"],
                "fc_ec_status": "confirmatory_joint_pass" if pair["significant_joint"] == "True" else "exploratory_fc_ec_joint_not_passed",
            })
    return rows


def write_directed_outputs(output_dir: Path, directed_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    fields = list(directed_rows[0]) if directed_rows else []
    significant = [row for row in directed_rows if row["original_fdr_significant"]]
    robust = [row for row in directed_rows if row["robust_significant"]]
    write_csv(output_dir / "significant_directed_ec.csv", significant, fields)
    write_csv(output_dir / "robust_directed_ec.csv", robust, fields)
    write_csv(output_dir / "all_directed_ec_postprocessed.csv", directed_rows, fields)
    return significant, robust


def chord_rows(rows: list[dict], roi_metadata: list[dict[str, str]]) -> list[dict]:
    counts: dict[tuple[str, str, str], int] = {}
    network_sizes: dict[str, int] = {}
    for roi in roi_metadata:
        network_sizes[roi["network"]] = network_sizes.get(roi["network"], 0) + 1
    for row in rows:
        direction = "increase" if float(row["original_adjusted_beta"]) > 0 else "decrease"
        key = (row["source_network"], row["target_network"], direction)
        counts[key] = counts.get(key, 0) + 1
    output = []
    for (source, target, direction), count in sorted(counts.items()):
        possible = network_sizes[source] * (network_sizes[target] - (source == target))
        output.append({
            "source_network": source,
            "target_network": target,
            "effect_direction": direction,
            "connection_count": count,
            "possible_directed_connections": possible,
            "normalized_proportion": count / possible if possible else np.nan,
        })
    return output


def node_and_edge_exports(output_dir: Path, set_name: str, rows: list[dict], roi_metadata: list[dict[str, str]]) -> None:
    root = output_dir / "brainnet" / set_name
    root.mkdir(parents=True, exist_ok=True)
    node_lines = [
        f"{float(roi['mni_x']):.6f} {float(roi['mni_y']):.6f} {float(roi['mni_z']):.6f} 0 1 {roi['roi_label']}\n"
        for roi in roi_metadata
    ]
    (root / "aal90.node").write_text("".join(node_lines), encoding="utf-8")
    metrics = []
    for direction in ("increase", "decrease"):
        matrix = np.zeros((ROI_COUNT, ROI_COUNT), dtype=float)
        for row in rows:
            beta = float(row["original_adjusted_beta"])
            if (direction == "increase" and beta > 0) or (direction == "decrease" and beta < 0):
                matrix[int(row["source_roi"]), int(row["target_roi"])] = abs(beta)
        np.savetxt(root / f"{direction}.edge", matrix, fmt="%.10g")
        in_degree = np.count_nonzero(matrix, axis=0)
        out_degree = np.count_nonzero(matrix, axis=1)
        in_effect = matrix.sum(axis=0)
        out_effect = matrix.sum(axis=1)
        for index, roi in enumerate(roi_metadata):
            metrics.append({
                "effect_direction": direction,
                "roi_index": index,
                "roi_label": roi["roi_label"],
                "network": roi["network"],
                "in_degree": int(in_degree[index]),
                "out_degree": int(out_degree[index]),
                "incoming_abs_beta_total": float(in_effect[index]),
                "outgoing_abs_beta_total": float(out_effect[index]),
                "difference_effect_total": float(out_effect[index] - in_effect[index]),
            })
    write_csv(root / "node_metrics.csv", metrics)


def representative_pairs(
    output_dir: Path,
    robust: list[dict],
    pair_rows: dict[tuple[int, int], dict[str, str]],
    fc: np.ndarray,
    ec: np.ndarray,
    metadata: list[dict[str, str]],
) -> None:
    candidates = sorted(robust, key=lambda row: abs(float(row["centered_adjusted_beta"])), reverse=True)
    selected = []
    seen = set()
    for row in candidates:
        pair = tuple(sorted((int(row["source_roi"]), int(row["target_roi"]))))
        if pair in seen:
            continue
        seen.add(pair)
        selected.append(row)
        if len(selected) == 3:
            break
    stats_rows = []
    subject_rows = []
    labels = np.asarray([int(row["label_asd"]) for row in metadata])
    upper_i, upper_j = np.triu_indices(ROI_COUNT, k=1)
    for rank, row in enumerate(selected, start=1):
        source, target = int(row["source_roi"]), int(row["target_roi"])
        i, j = sorted((source, target))
        pair = pair_rows[(i, j)]
        stats_rows.append({"representative_rank": rank, **row})
        for subject_index, subject in enumerate(metadata):
            subject_rows.append({
                "representative_rank": rank,
                "subject_index": subject_index,
                "subject_id": subject["subject_id"],
                "diagnosis": subject["diagnosis"],
                "site": subject["site"],
                "age": subject["age"],
                "sex": subject["sex"],
                "mean_fd": subject["mean_fd"],
                "source_roi": source,
                "target_roi": target,
                "source_label": row["source_label"],
                "target_label": row["target_label"],
                "pearson_fc": fc[subject_index, i, j],
                "positive_ec_source_to_target": ec[subject_index, source, target],
                "reverse_ec_target_to_source": ec[subject_index, target, source],
                "mean_ec": (ec[subject_index, source, target] + ec[subject_index, target, source]) / 2,
                "directional_asymmetry_source_minus_target": ec[subject_index, source, target] - ec[subject_index, target, source],
                "fc_ec_status": row["fc_ec_status"],
            })
    write_csv(output_dir / "representative_robust_pairs.csv", stats_rows)
    write_csv(output_dir / "representative_robust_subject_values.csv", subject_rows)


def run(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = input_dir / "raw_data"
    statistics_dir = output_dir / "statistics"
    chord_dir = output_dir / "chord" / "extended"
    representative_dir = output_dir / "representative_pairs"
    metadata = read_csv(raw_dir / "subject_metadata.csv")
    roi_metadata = read_csv(raw_dir / "roi_metadata.csv")
    pair_rows = load_pair_rows(input_dir / "statistics" / "all_roi_pairs.csv")
    fc = np.load(raw_dir / "fc_matrices.npy", mmap_mode="r")
    ec = np.load(raw_dir / "ec_matrices.npy", mmap_mode="r").astype(np.float64)
    if fc.shape != (len(metadata), ROI_COUNT, ROI_COUNT) or ec.shape != fc.shape:
        raise ValueError(f"Unexpected matrix dimensions: FC={fc.shape}, EC={ec.shape}")

    design, complete, design_names = build_design(metadata)
    complete_ec = ec[complete]
    off_diagonal = ~np.eye(ROI_COUNT, dtype=bool)
    whole_brain_mean = complete_ec[:, off_diagonal].mean(axis=1)
    centered_ec = complete_ec - whole_brain_mean[:, None, None]
    upper_i, upper_j = np.triu_indices(ROI_COUNT, k=1)
    original_effect = {}
    centered_effect = {}
    centered_p = []
    labels = np.asarray([int(row["label_asd"]) for row in metadata])
    complete_labels = labels[complete]
    for source, target in zip(upper_i, upper_j, strict=True):
        for a, b in ((source, target), (target, source)):
            key = (int(a), int(b))
            pair = pair_rows[(int(source), int(target))]
            direction = "i_to_j" if (a, b) == (source, target) else "j_to_i"
            original = hc3_ols(design, complete_ec[:, a, b])
            original_effect[key] = {
                "beta": float(original["beta"][0]),
                "ci_low": float(original["ci_low"][0]),
                "ci_high": float(original["ci_high"][0]),
                "p": float(original["p"][0]),
                "q": as_float(pair[f"ec_{direction}_q"]),
            }
            outcomes = centered_ec[:, a, b]
            effect = hc3_ols(design, outcomes)
            centered_effect[key] = {name: float(effect[name][0]) for name in ("beta", "ci_low", "ci_high", "p", "standardized")}
            centered_p.append(centered_effect[key]["p"])
    centered_q = bh_fdr(np.asarray(centered_p))
    for index, key in enumerate(original_effect):
        centered_effect[key]["q"] = float(centered_q[index])
    for key, effect in centered_effect.items():
        effect["asd_mean"] = float(centered_ec[complete_labels == 1, key[0], key[1]].mean())
        effect["hc_mean"] = float(centered_ec[complete_labels == 0, key[0], key[1]].mean())

    directed_rows = make_directed_rows(pair_rows, roi_metadata, original_effect, centered_effect)
    significant, robust = write_directed_outputs(statistics_dir, directed_rows)
    chord_fields = ["source_network", "target_network", "effect_direction", "connection_count", "possible_directed_connections", "normalized_proportion"]
    write_csv(chord_dir / "significant_network_connections.csv", chord_rows(significant, roi_metadata), chord_fields)
    write_csv(chord_dir / "robust_network_connections.csv", chord_rows(robust, roi_metadata), chord_fields)
    node_and_edge_exports(output_dir / "brainnet" / "extended", "all_significant", significant, roi_metadata)
    node_and_edge_exports(output_dir / "brainnet" / "extended", "robust", robust, roi_metadata)
    representative_pairs(representative_dir, robust, pair_rows, fc, ec, metadata)
    summary = {
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "subject_count": len(metadata),
        "complete_case_count": int(complete.sum()),
        "design_columns": design_names,
        "whole_brain_centering": "subtract each complete-case subject's mean EC across all off-diagonal directed ROI entries",
        "original_significant_directed_connections": len(significant),
        "robust_directed_connections": len(robust),
        "representative_pair_limit": 3,
        "fdr_threshold": ALPHA,
        "no_retraining_or_inference": True,
        "images_generated": False,
    }
    (statistics_dir / "extended_analysis_summary.md").write_text(
        "# Extended Case-Study Post-processing\n\n"
        f"- Input: `{input_dir}`; no retraining or model inference was performed.\n"
        f"- Subjects: {len(metadata)}; complete cases for adjusted models: {int(complete.sum())}.\n"
        f"- Original BH-FDR significant directed EC connections: {len(significant)}.\n"
        f"- Robust connections after whole-brain EC mean-centering and same HC3 OLS: {len(robust)}.\n"
        "- Robust means both original and centered analyses have q < 0.05 and the adjusted beta signs agree.\n"
        "- FC–EC joint status is retained per connection; connections not passing the original joint test are marked exploratory.\n"
        "- EC is continuous, so binary connection-pattern proportions are not generated.\n",
        encoding="utf-8",
    )
    (statistics_dir / "extended_analysis_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.input_dir, args.output_dir)
