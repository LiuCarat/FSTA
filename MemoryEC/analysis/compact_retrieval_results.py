from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


RELATIONS = ("00_null", "10_forward", "01_reverse", "11_reciprocal")
KEYS = ["seed", "fold", "network", "split"]


def entropy(probabilities: np.ndarray) -> np.ndarray:
    return -(probabilities * np.log(np.maximum(probabilities, 1e-300))).sum(axis=-1)


def save_table(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, float_format="%.7g")


def directory_bytes(path: Path) -> int:
    return sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())


def aggregate_checkpoint(path: Path, slots: int) -> tuple[dict, dict]:
    frame = pd.read_csv(path)
    probabilities = frame[[f"prob_{relation}" for relation in RELATIONS]].to_numpy()
    overall = frame[[f"overall_slot_{slot:02d}" for slot in range(1, slots + 1)]].to_numpy()
    branches = np.stack(
        [
            frame[
                [f"weight_{relation}_slot_{slot:02d}" for slot in range(1, slots + 1)]
            ].to_numpy()
            for relation in RELATIONS
        ],
        axis=1,
    )
    targets = frame["true_relation_index"].to_numpy(dtype=int)
    reconstructed = np.einsum("pc,pcs->ps", probabilities, branches)
    errors = {
        "probability_sum": float(np.abs(probabilities.sum(axis=-1) - 1).max()),
        "branch_sum": float(np.abs(branches.sum(axis=-1) - 1).max()),
        "overall_sum": float(np.abs(overall.sum(axis=-1) - 1).max()),
        "weighted_reconstruction": float(np.abs(reconstructed - overall).max()),
    }
    if max(errors.values()) > 1e-6:
        raise ValueError(f"Invalid retrieval probabilities in {path}: {errors}")
    expected_targets = frame["true_forward_edge"] + 2 * frame["true_reverse_edge"]
    if not np.array_equal(targets, expected_targets):
        raise ValueError(f"Invalid direction labels in {path}")
    if not (frame["source_roi"] < frame["target_roi"]).all():
        raise ValueError(f"Invalid unordered pair mask in {path}")
    identifiers = KEYS + ["scene", "subject", "pair_id", "source_roi", "target_roi"]
    if frame.duplicated(identifiers).any():
        raise ValueError(f"Duplicate pair identifiers in {path}")

    rows = {"true_candidate": [], "sharing": [], "distribution": []}
    normalized_entropy = entropy(overall) / np.log(slots)
    maximum_weight = overall.max(axis=-1)
    for network, network_frame in frame.groupby("network", sort=True):
        indices = network_frame.index.to_numpy()
        common = {key: network_frame.iloc[0][key] for key in KEYS}
        for true_index in (-1, 0, 1, 2, 3):
            selected = indices if true_index == -1 else indices[targets[indices] == true_index]
            relation = "all" if true_index == -1 else RELATIONS[true_index]
            count = len(selected)
            common_group = {**common, "relation": relation, "sample_count": count}
            values = normalized_entropy[selected]
            peaks = maximum_weight[selected]
            rows["distribution"].append(
                {
                    **common_group,
                    "retrieval_entropy_mean": float(values.mean()) if count else np.nan,
                    "retrieval_entropy_std": float(values.std()) if count else np.nan,
                    "max_slot_weight_mean": float(peaks.mean()) if count else np.nan,
                    "max_slot_weight_std": float(peaks.std()) if count else np.nan,
                }
            )
            if true_index != -1:
                for candidate_index, candidate in enumerate(RELATIONS):
                    branch = branches[selected, candidate_index]
                    mass = probabilities[selected, candidate_index]
                    raw = branch.mean(axis=0) if count else np.full(slots, np.nan)
                    contribution = (mass[:, None] * branch).mean(axis=0) if count else raw
                    normalized = (
                        (mass[:, None] * branch).sum(axis=0) / mass.sum()
                        if count and mass.sum() > 0
                        else np.full(slots, np.nan)
                    )
                    for slot_index in range(slots):
                        rows["true_candidate"].append(
                            {
                                **common_group,
                                "candidate_relation": candidate,
                                "slot_id": slot_index + 1,
                                "mean_prediction_probability": float(mass.mean()) if count else np.nan,
                                "mean_raw_retrieval_weight": float(raw[slot_index]),
                                "mean_probability_weighted_contribution": float(contribution[slot_index]),
                                "normalized_probability_weighted_retrieval_weight": float(normalized[slot_index]),
                            }
                        )
            for first, second in itertools.combinations(range(4), 2):
                first_weights = branches[selected, first]
                second_weights = branches[selected, second]
                overlap = np.minimum(first_weights, second_weights).sum(axis=-1)
                midpoint = (first_weights + second_weights) / 2
                divergence = (
                    entropy(midpoint) - (entropy(first_weights) + entropy(second_weights)) / 2
                ) / np.log(2)
                rows["sharing"].append(
                    {
                        **common_group,
                        "candidate_a": RELATIONS[first],
                        "candidate_b": RELATIONS[second],
                        "overlap_mean": float(overlap.mean()) if count else np.nan,
                        "overlap_std": float(overlap.std()) if count else np.nan,
                        "js_divergence_mean": float(divergence.mean()) if count else np.nan,
                        "js_divergence_std": float(divergence.std()) if count else np.nan,
                    }
                )

    subject_keys = KEYS + ["scene", "subject"]
    subject_values = frame[subject_keys].copy()
    for slot_index in range(slots):
        subject_values[f"slot_{slot_index + 1:02d}"] = overall[:, slot_index]
    subject_values["retrieval_entropy_mean"] = normalized_entropy
    subject_values["max_slot_weight_mean"] = maximum_weight
    grouped = subject_values.groupby(subject_keys, sort=True)
    subject_summary = grouped.mean().reset_index()
    subject_summary["pair_count"] = grouped.size().to_numpy()
    rows["subjects"] = subject_summary
    rows["recomputed_network"] = frame[KEYS].assign(
        **{f"slot_{slot_index + 1:02d}": overall[:, slot_index] for slot_index in range(slots)}
    ).groupby(KEYS, sort=True).mean().reset_index()
    return rows, {"pair_rows": len(frame), **errors}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compact existing retrieval data without inference.")
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path("MemoryEC/analysis/results/all_checkpoints_retrieval"),
    )
    args = parser.parse_args()
    source = args.results_dir.resolve()
    backup = source.with_name(source.name + "_full_backup")
    staging = source.with_name(source.name + "_compact_build")
    if backup.exists() or staging.exists():
        raise FileExistsError("Backup or staging directory exists; refusing to overwrite it")
    manifest = json.loads((source / "manifest.json").read_text())
    raw_files = sorted(source.glob("seed_*/fold_*/pair_retrieval_data.csv.gz"))
    expected_models = {(entry["seed"], entry["fold"]) for entry in manifest["checkpoints"]}
    if len(raw_files) != 27 or len(expected_models) != 27:
        raise ValueError("Expected 27 distinct checkpoint outputs")
    slots = {entry["memory_slots"] for entry in manifest["checkpoints"]}
    if slots != {16}:
        raise ValueError(f"Expected the original 16-slot experiments, found {slots}")
    original_size = directory_bytes(source)
    compact = staging / "combined"
    compact.mkdir(parents=True)
    for path in sorted((source / "combined").glob("*.csv")):
        table = pd.read_csv(path)
        table = table.drop(columns=["checkpoint"], errors="ignore")
        save_table(table, compact / path.name)

    accumulated = {key: [] for key in ("true_candidate", "sharing", "distribution", "subjects", "recomputed_network")}
    validation = []
    for index, path in enumerate(raw_files, start=1):
        print(f"[{index:02d}/27] Summarizing {path.parent.parent.name}/{path.parent.name}", flush=True)
        rows, check = aggregate_checkpoint(path, 16)
        for key in accumulated:
            accumulated[key].append(rows[key])
        validation.append({"path": str(path.relative_to(source)), **check})

    filenames = {
        "true_candidate": "true_relation_candidate_retrieval_all.csv",
        "sharing": "candidate_sharing_summary_all.csv",
        "distribution": "retrieval_distribution_summary_all.csv",
        "subjects": "subject_retrieval_summary_all.csv",
    }
    for key, name in filenames.items():
        table = (
            pd.concat(accumulated[key], ignore_index=True)
            if key == "subjects" else pd.DataFrame(sum(accumulated[key], []))
        )
        save_table(table, compact / name)

    original_network = pd.read_csv(source / "combined/network_retrieval_weights_all.csv")
    recomputed = pd.concat(accumulated["recomputed_network"], ignore_index=True)
    measured = recomputed.melt(id_vars=KEYS, var_name="slot", value_name="recomputed_weight")
    measured["slot_id"] = measured["slot"].str.removeprefix("slot_").astype(int)
    merged = original_network.merge(measured, on=KEYS + ["slot_id"], validate="one_to_one")
    if len(merged) != len(original_network):
        raise ValueError("Checkpoint/network/slot coverage mismatch")
    network_error = float(
        np.abs(merged["mean_overall_retrieval_weight"] - merged["recomputed_weight"]).max()
    )
    if network_error > 1e-6:
        raise ValueError(f"Raw data does not match original summaries: {network_error}")

    checkpoint_rows = []
    for entry in manifest["checkpoints"]:
        checkpoint_rows.append(
            {key: entry[key] for key in (
                "seed", "fold", "checkpoint", "checkpoint_epoch", "checkpoint_val_loss",
                "memory_slots", "model_frozen", "model_training_mode",
            )}
        )
    save_table(pd.DataFrame(checkpoint_rows), staging / "checkpoint_index.csv")
    compact_manifest = {
        key: manifest[key] for key in ("checkpoint_count", "seeds", "folds", "device", "scenes")
    }
    compact_manifest.update(
        memory_slots=16,
        storage="compact CSV summaries, no pair-level files",
        float_precision="7 significant digits; small values retained in scientific notation",
        total_pair_records=sum(check["pair_rows"] for check in validation),
        raw_data_backup=str(backup),
        validation={
            "raw_vs_original_network_max_error": network_error,
            **{key + "_max_error": max(check[key] for check in validation) for key in (
                "probability_sum", "branch_sum", "overall_sum", "weighted_reconstruction",
            )},
        },
        files={path.name: len(pd.read_csv(path)) for path in sorted(compact.glob("*.csv"))},
    )
    (staging / "manifest.json").write_text(json.dumps(compact_manifest, indent=2), encoding="utf-8")
    (staging / "README.md").write_text(README, encoding="utf-8")

    archive = staging / "memory_analysis_upload.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for path in sorted(staging.rglob("*")):
            if path.is_file() and path != archive:
                bundle.write(path, path.relative_to(staging))
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Upload archive failed CRC validation")
    report = {
        "original_bytes": original_size,
        "compact_directory_bytes": directory_bytes(staging),
        "upload_zip_bytes": archive.stat().st_size,
        "upload_zip_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "backup": str(backup),
    }
    (staging / "compression_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    source.rename(backup)
    try:
        staging.rename(source)
    except OSError:
        backup.rename(source)
        raise
    print(json.dumps(report, indent=2))


README = """# Compact Memory Retrieval Analysis

## Scope

All 27 existing checkpoints: seeds 42, 1234, 2024; nine folds; 16 slots;
18 simulation scenes grouped into nine networks. No training or inference was
performed during compaction. No slots or checkpoints were filtered or aligned.
Read checkpoint_index.csv for the actual checkpoint provenance.

## Recommended analysis

1. Memory Organization: relation_assignment_all.csv contains all 16 x 3 soft
   weights for every checkpoint. Compute normalized assignment entropy using
   -sum(p*log(p))/log(3). Inspect preferences without forcing hard slot classes.
2. Adaptive Retrieval: candidate_relation_retrieval_weights_all.csv contains
   raw and probability-weighted branch usage. true_relation_retrieval_weights_all.csv
   groups integrated usage and the corresponding branch by actual relation.
   true_relation_candidate_retrieval_all.csv additionally includes ALL four
   candidate branches conditioned on each true relation (including off-target branches).
3. Cross-network Reuse: compare Train, Validation and Test networks WITHIN THE
   SAME checkpoint, using the same slot indices and relation-conditioned tables.
   Account for true-relation frequencies using true_relation_counts_all.csv.
4. Cross-relation Sharing: candidate_sharing_summary_all.csv gives mean and
   population SD of overlap and Jensen-Shannon divergence BETWEEN BRANCHES FOR
   THE SAME PAIR, then averages within network/true relation. relation=all means
   all valid pairs. Overlap=sum(min(w_a,w_b)): 1=identical, 0=disjoint. JS is
   normalized by log(2): 0=identical, 1=disjoint. These are RAW branch retrieval
   similarities, not posterior utilization or proof of shared causal knowledge.
   Always interpret them alongside the predicted branch probabilities and
   probability-weighted contributions, including branches with low probability.
5. Uncertainty: subject_retrieval_summary_all.csv retains the integrated slot
   distribution for every scene/subject, pair counts, mean normalized entropy,
   and mean maximum slot weight. retrieval_distribution_summary_all.csv contains
   pair-level entropy/peak mean and population SD per network/true relation.

## Direction, normalization and fields

Only upper-triangular unordered pairs (source_roi < target_roi) are used;
self-connections are excluded. Forward=A[source,target]; reverse=A[target,source].
True state index=forward+2*reverse: 00_null,10_forward,01_reverse,11_reciprocal.
10 and 01 are index-orientation states, not anatomical direction categories.

Integrated retrieval=sum_c p_c*w_c. Raw candidate mean=mean(w_c).
Weighted contribution=mean(p_c*w_c), whose slot sum equals mean(p_c).
Normalized weighted retrieval=sum(p_c*w_c)/sum(p_c), whose slot sum is one.
The same definitions apply AFTER conditioning on true relations in the new table.
Corresponding-branch statistics use the branch matching the true state, only for
post-hoc analysis; actual inference retrieved all four branches without labels.

relation=all is not a fifth connection state; do not sum it with individual states.
For sample_count=0, the old tables retain their legacy zeros; these are UNDEFINED
means, not evidence of no retrieval. New tables use empty cells for these means.
Slots retain local IDs 1..16. Do not average slot 1 across different checkpoints.
Checkpoint is the experimental unit; pairs/subjects from different checkpoints
reuse the same observations and must not be treated as independent replications.
Networks can have different ROI counts and scene counts. Aggregation weights each
valid scene/subject/pair equally within a network, matching the original analysis.

## Storage and precision

combined/ preserves all five original merged summary tables and adds four small
analysis tables. Repeated checkpoint paths were removed from rows and retained
once in checkpoint_index.csv. Floats use seven significant digits, not a cutoff;
small weights remain in scientific notation. No weakly preferred/shared slot was removed.

The local sibling directory all_checkpoints_retrieval_full_backup contains the
unchanged original directory, including every pair-level CSV.GZ and per-fold CSV.
Do NOT upload that backup. This compact package supports the stated aggregate
memory analyses, but cannot reconstruct individual pair retrieval vectors.
Return to the backup for new pair-specific or true-relation-conditioned subject
bootstrap analyses. No model accuracy/generalization improvement is established
merely by visual similarity or reuse of retrieval weights.

Upload memory_analysis_upload.zip, or the individual CSVs under combined/.
"""


if __name__ == "__main__":
    main()
