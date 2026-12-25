"""Run ROI-pair equivalence and directional-asymmetry analyses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import stats

from MemoryEC.caseStudy.common import DEFAULT_OUTPUT_DIR, bh_fdr, build_design, hc3_ols, read_csv, write_csv


PAIR_FIELDS = [
    "pair_index", "roi_i", "roi_j", "roi_i_label", "roi_j_label", "network_i", "network_j",
    "fc_asd_mean", "fc_hc_mean", "fc_raw_difference", "fc_fisher_z_asd_mean",
    "fc_fisher_z_hc_mean", "fc_fisher_z_difference", "fc_difference_ci90_low",
    "fc_difference_ci90_high", "fc_hedges_g", "equivalence_bound", "p_equivalence",
    "p_equivalence_bound_0.05", "p_equivalence_bound_0.10", "p_equivalence_bound_0.15",
    "mean_ec_asd", "mean_ec_hc", "mean_ec_difference", "ec_i_to_j_asd", "ec_i_to_j_hc",
    "ec_i_to_j_difference", "ec_i_to_j_adjusted_beta", "ec_i_to_j_p", "ec_i_to_j_q",
    "ec_j_to_i_asd", "ec_j_to_i_hc", "ec_j_to_i_difference", "ec_j_to_i_adjusted_beta",
    "ec_j_to_i_p", "ec_j_to_i_q", "asymmetry_asd", "asymmetry_hc", "asymmetry_difference",
    "asymmetry_adjusted_beta", "asymmetry_adjusted_ci95_low", "asymmetry_adjusted_ci95_high",
    "asymmetry_adjusted_standardized_effect", "asymmetry_standardized_ci95_low",
    "asymmetry_standardized_ci95_high", "asymmetry_hedges_g", "p_asymmetry", "p_joint",
    "q_joint", "q_joint_bound_0.05", "q_joint_bound_0.10", "q_joint_bound_0.15",
    "fc_equivalent", "asymmetry_significant", "significant_joint", "direction_preference_flip",
    "preferred_direction_asd", "preferred_direction_hc", "analysis_subjects", "analysis_asd", "analysis_hc",
]


def hedges_g(group_a: np.ndarray, group_b: np.ndarray) -> np.ndarray:
    n_a, n_b = group_a.shape[0], group_b.shape[0]
    pooled = np.sqrt(((n_a - 1) * group_a.var(0, ddof=1) + (n_b - 1) * group_b.var(0, ddof=1)) / (n_a + n_b - 2))
    correction = 1.0 - 3.0 / (4.0 * (n_a + n_b) - 9.0)
    return correction * (group_a.mean(0) - group_b.mean(0)) / np.where(pooled > 0, pooled, np.nan)


def tost(group_a: np.ndarray, group_b: np.ndarray, bound: float) -> dict[str, np.ndarray]:
    n_a, n_b = group_a.shape[0], group_b.shape[0]
    mean_a, mean_b = group_a.mean(0), group_b.mean(0)
    var_a, var_b = group_a.var(0, ddof=1), group_b.var(0, ddof=1)
    difference = mean_a - mean_b
    se2 = var_a / n_a + var_b / n_b
    se = np.sqrt(se2)
    denominator = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    df = np.divide(se2**2, denominator, out=np.full_like(se2, np.inf), where=denominator > 0)
    lower_stat = (difference + bound) / se
    upper_stat = (difference - bound) / se
    p_lower = stats.t.sf(lower_stat, df)
    p_upper = stats.t.cdf(upper_stat, df)
    p_equivalence = np.maximum(p_lower, p_upper)
    critical = stats.t.ppf(0.95, df)
    return {
        "difference": difference,
        "ci_low": difference - critical * se,
        "ci_high": difference + critical * se,
        "p": p_equivalence,
    }


def representative_indices(rows: list[dict], maximum: int = 5) -> list[int]:
    significant = [index for index, row in enumerate(rows) if row["significant_joint"]]
    significant.sort(key=lambda index: abs(rows[index]["asymmetry_adjusted_standardized_effect"]), reverse=True)
    selected = []
    represented = set()
    for index in significant:
        network_pair = tuple(sorted((rows[index]["network_i"], rows[index]["network_j"])))
        if network_pair not in represented:
            selected.append(index)
            represented.add(network_pair)
        if len(selected) == maximum:
            return selected
    for index in significant:
        if index not in selected:
            selected.append(index)
        if len(selected) == maximum:
            break
    return selected


def run(output_dir: Path, equivalence_bound: float = 0.10, fdr_threshold: float = 0.05) -> None:
    raw_dir = output_dir / "raw_data"
    statistics_dir = output_dir / "statistics"
    representative_dir = output_dir / "representative_pairs"
    statistics_dir.mkdir(parents=True, exist_ok=True)
    representative_dir.mkdir(parents=True, exist_ok=True)
    metadata = read_csv(raw_dir / "subject_metadata.csv")
    roi_metadata = read_csv(raw_dir / "roi_metadata.csv")
    fc = np.load(raw_dir / "fc_matrices.npy")
    ec = np.load(raw_dir / "ec_matrices.npy")
    if fc.shape != ec.shape or fc.shape[0] != len(metadata) or fc.shape[1:] != (90, 90):
        raise ValueError("Subject or ROI dimensions do not align across metadata, FC, and EC")
    upper_i, upper_j = np.triu_indices(90, k=1)
    labels = np.asarray([int(row["label_asd"]) for row in metadata], dtype=int)
    asd, hc = labels == 1, labels == 0
    fc_pairs = fc[:, upper_i, upper_j].astype(float)
    fisher = np.arctanh(np.clip(fc_pairs, -0.999999, 0.999999))
    ec_forward = ec[:, upper_i, upper_j].astype(float)
    ec_reverse = ec[:, upper_j, upper_i].astype(float)
    mean_ec = (ec_forward + ec_reverse) / 2.0
    asymmetry = ec_forward - ec_reverse
    design, complete, design_names = build_design(metadata)
    if len(set(labels[complete])) != 2:
        raise ValueError("Complete-case confound design does not contain both diagnostic groups")
    asym_effect = hc3_ols(design, asymmetry[complete])
    forward_effect = hc3_ols(design, ec_forward[complete])
    reverse_effect = hc3_ols(design, ec_reverse[complete])
    directional_q = bh_fdr(np.concatenate((forward_effect["p"], reverse_effect["p"])))
    forward_q, reverse_q = np.split(directional_q, 2)
    tost_results = {bound: tost(fisher[asd], fisher[hc], bound) for bound in (0.05, 0.10, 0.15)}
    active_tost = tost(fisher[asd], fisher[hc], equivalence_bound)
    p_joint = np.maximum(active_tost["p"], asym_effect["p"])
    q_joint = bh_fdr(p_joint)
    sensitivity_q = {
        bound: bh_fdr(np.maximum(result["p"], asym_effect["p"]))
        for bound, result in tost_results.items()
    }
    fc_g = hedges_g(fisher[asd], fisher[hc])
    asym_g = hedges_g(asymmetry[asd], asymmetry[hc])
    rows = []
    for pair_index, (i, j) in enumerate(zip(upper_i, upper_j, strict=True)):
        asym_asd = asymmetry[asd, pair_index].mean()
        asym_hc = asymmetry[hc, pair_index].mean()
        flip = bool(asym_asd * asym_hc < 0)
        row = {
            "pair_index": pair_index,
            "roi_i": int(i), "roi_j": int(j),
            "roi_i_label": roi_metadata[i]["roi_label"], "roi_j_label": roi_metadata[j]["roi_label"],
            "network_i": roi_metadata[i]["network"], "network_j": roi_metadata[j]["network"],
            "fc_asd_mean": fc_pairs[asd, pair_index].mean(), "fc_hc_mean": fc_pairs[hc, pair_index].mean(),
            "fc_raw_difference": fc_pairs[asd, pair_index].mean() - fc_pairs[hc, pair_index].mean(),
            "fc_fisher_z_asd_mean": fisher[asd, pair_index].mean(), "fc_fisher_z_hc_mean": fisher[hc, pair_index].mean(),
            "fc_fisher_z_difference": active_tost["difference"][pair_index],
            "fc_difference_ci90_low": active_tost["ci_low"][pair_index],
            "fc_difference_ci90_high": active_tost["ci_high"][pair_index], "fc_hedges_g": fc_g[pair_index],
            "equivalence_bound": equivalence_bound, "p_equivalence": active_tost["p"][pair_index],
            "p_equivalence_bound_0.05": tost_results[0.05]["p"][pair_index],
            "p_equivalence_bound_0.10": tost_results[0.10]["p"][pair_index],
            "p_equivalence_bound_0.15": tost_results[0.15]["p"][pair_index],
            "mean_ec_asd": mean_ec[asd, pair_index].mean(), "mean_ec_hc": mean_ec[hc, pair_index].mean(),
            "mean_ec_difference": mean_ec[asd, pair_index].mean() - mean_ec[hc, pair_index].mean(),
            "ec_i_to_j_asd": ec_forward[asd, pair_index].mean(), "ec_i_to_j_hc": ec_forward[hc, pair_index].mean(),
            "ec_i_to_j_difference": ec_forward[asd, pair_index].mean() - ec_forward[hc, pair_index].mean(),
            "ec_i_to_j_adjusted_beta": forward_effect["beta"][pair_index], "ec_i_to_j_p": forward_effect["p"][pair_index],
            "ec_i_to_j_q": forward_q[pair_index],
            "ec_j_to_i_asd": ec_reverse[asd, pair_index].mean(), "ec_j_to_i_hc": ec_reverse[hc, pair_index].mean(),
            "ec_j_to_i_difference": ec_reverse[asd, pair_index].mean() - ec_reverse[hc, pair_index].mean(),
            "ec_j_to_i_adjusted_beta": reverse_effect["beta"][pair_index], "ec_j_to_i_p": reverse_effect["p"][pair_index],
            "ec_j_to_i_q": reverse_q[pair_index],
            "asymmetry_asd": asym_asd, "asymmetry_hc": asym_hc, "asymmetry_difference": asym_asd - asym_hc,
            "asymmetry_adjusted_beta": asym_effect["beta"][pair_index],
            "asymmetry_adjusted_ci95_low": asym_effect["ci_low"][pair_index],
            "asymmetry_adjusted_ci95_high": asym_effect["ci_high"][pair_index],
            "asymmetry_adjusted_standardized_effect": asym_effect["standardized"][pair_index],
            "asymmetry_standardized_ci95_low": asym_effect["standardized_ci_low"][pair_index],
            "asymmetry_standardized_ci95_high": asym_effect["standardized_ci_high"][pair_index],
            "asymmetry_hedges_g": asym_g[pair_index], "p_asymmetry": asym_effect["p"][pair_index],
            "p_joint": p_joint[pair_index], "q_joint": q_joint[pair_index],
            "q_joint_bound_0.05": sensitivity_q[0.05][pair_index],
            "q_joint_bound_0.10": sensitivity_q[0.10][pair_index],
            "q_joint_bound_0.15": sensitivity_q[0.15][pair_index],
            "fc_equivalent": bool(active_tost["p"][pair_index] < 0.05),
            "asymmetry_significant": bool(asym_effect["p"][pair_index] < 0.05),
            "significant_joint": bool(q_joint[pair_index] < fdr_threshold),
            "direction_preference_flip": flip,
            "preferred_direction_asd": f"{roi_metadata[i]['roi_label']}->{roi_metadata[j]['roi_label']}" if asym_asd >= 0 else f"{roi_metadata[j]['roi_label']}->{roi_metadata[i]['roi_label']}",
            "preferred_direction_hc": f"{roi_metadata[i]['roi_label']}->{roi_metadata[j]['roi_label']}" if asym_hc >= 0 else f"{roi_metadata[j]['roi_label']}->{roi_metadata[i]['roi_label']}",
            "analysis_subjects": int(complete.sum()), "analysis_asd": int(labels[complete].sum()),
            "analysis_hc": int(complete.sum() - labels[complete].sum()),
        }
        rows.append(row)
    rows.sort(key=lambda row: abs(row["asymmetry_adjusted_standardized_effect"]), reverse=True)
    significant_rows = [row for row in rows if row["significant_joint"]]
    write_csv(statistics_dir / "all_roi_pairs.csv", rows, PAIR_FIELDS)
    write_csv(statistics_dir / "significant_roi_pairs.csv", significant_rows, PAIR_FIELDS)
    selected_positions = representative_indices(rows)
    representative_rows = [dict(rows[index], representative_rank=rank + 1) for rank, index in enumerate(selected_positions)]
    write_csv(representative_dir / "primary_roi_pairs.csv", representative_rows, PAIR_FIELDS + ["representative_rank"])
    representative_subject_rows = []
    original_pair_lookup = {(int(i), int(j)): pair for pair, (i, j) in enumerate(zip(upper_i, upper_j, strict=True))}
    for representative in representative_rows:
        i, j = int(representative["roi_i"]), int(representative["roi_j"])
        pair = original_pair_lookup[(i, j)]
        for subject_index, subject in enumerate(metadata):
            representative_subject_rows.append({
                "representative_rank": representative["representative_rank"],
                "pair_index": representative["pair_index"], "subject_index": subject_index,
                "subject_id": subject["subject_id"], "diagnosis": subject["diagnosis"],
                "site": subject["site"], "age": subject["age"], "sex": subject["sex"], "mean_fd": subject["mean_fd"],
                "roi_i": i, "roi_j": j, "roi_i_label": representative["roi_i_label"],
                "roi_j_label": representative["roi_j_label"], "fc": fc_pairs[subject_index, pair],
                "ec_i_to_j": ec_forward[subject_index, pair], "ec_j_to_i": ec_reverse[subject_index, pair],
                "mean_ec": mean_ec[subject_index, pair], "directional_asymmetry": asymmetry[subject_index, pair],
            })
    subject_fields = [
        "representative_rank", "pair_index", "subject_index", "subject_id", "diagnosis", "site", "age", "sex",
        "mean_fd", "roi_i", "roi_j", "roi_i_label", "roi_j_label", "fc", "ec_i_to_j", "ec_j_to_i",
        "mean_ec", "directional_asymmetry",
    ]
    write_csv(representative_dir / "primary_subject_values.csv", representative_subject_rows, subject_fields)
    (statistics_dir / "analysis_design.txt").write_text(
        "Directional models use complete-case OLS with HC3 robust standard errors.\n"
        f"Design columns: {', '.join(design_names)}\n"
        "The diagnosis coefficient is ASD minus HC.\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--equivalence-bound", type=float, default=0.10)
    parser.add_argument("--fdr-threshold", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments.output_dir, arguments.equivalence_bound, arguments.fdr_threshold)
