"""Export network-level Chord data and directional BrainNet Viewer files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from MemoryEC.caseStudy.common import DEFAULT_OUTPUT_DIR, read_csv, write_csv


def _float(value: str) -> float:
    return float(value) if value not in ("", None) else float("nan")


def export_chord(output_dir: Path) -> None:
    rows = read_csv(output_dir / "statistics" / "significant_roi_pairs.csv")
    network_pairs: dict[tuple[str, str], int] = {}
    network_totals: dict[str, int] = {}
    for row in rows:
        left, right = sorted((row["network_i"], row["network_j"]))
        network_pairs[(left, right)] = network_pairs.get((left, right), 0) + 1
        network_totals[left] = network_totals.get(left, 0) + 1
        network_totals[right] = network_totals.get(right, 0) + 1
    total_edges = len(rows)
    chord_dir = output_dir / "chord" / "primary"
    chord_dir.mkdir(parents=True, exist_ok=True)
    pair_rows = [
        {
            "network_i": left,
            "network_j": right,
            "connection_count": count,
            "normalized_proportion_of_significant_pairs": count / total_edges if total_edges else 0.0,
            "significant_pair_count_total": total_edges,
        }
        for (left, right), count in sorted(network_pairs.items())
    ]
    write_csv(
        chord_dir / "network_pair_connections.csv",
        pair_rows,
        ["network_i", "network_j", "connection_count", "normalized_proportion_of_significant_pairs", "significant_pair_count_total"],
    )
    node_rows = [
        {
            "network": network,
            "incident_significant_pair_count": count,
            "normalized_incident_proportion": count / (2 * total_edges) if total_edges else 0.0,
        }
        for network, count in sorted(network_totals.items())
    ]
    write_csv(chord_dir / "network_totals.csv", node_rows)
    (chord_dir / "README.md").write_text(
        "Network labels are transparent AAL90 anatomical groupings defined in `MemoryEC/caseStudy/common.py`. "
        "They are not a claim that AAL regions constitute canonical Yeo networks. Counts include only rows in "
        "`significant_roi_pairs.csv`; an empty file therefore correctly yields zero connections.\n",
        encoding="utf-8",
    )


def _write_node(path: Path, roi_metadata: list[dict], sign: str = "neutral") -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in roi_metadata:
            color = 0
            size = 1
            handle.write(
                f"{float(row['mni_x']):.6f} {float(row['mni_y']):.6f} {float(row['mni_z']):.6f} "
                f"{color} {size} {row['roi_label']}\n"
            )


def _write_edge(path: Path, matrix: np.ndarray) -> None:
    np.savetxt(path, matrix, fmt="%.8g", delimiter=" ")


def export_brainnet(output_dir: Path, top_k: int = 20) -> None:
    roi_metadata = read_csv(output_dir / "raw_data" / "roi_metadata.csv")
    significant_rows = read_csv(output_dir / "statistics" / "significant_roi_pairs.csv")
    ec = np.load(output_dir / "raw_data" / "ec_matrices.npy")
    labels = np.asarray([int(row["label_asd"]) for row in read_csv(output_dir / "raw_data" / "subject_metadata.csv")])
    asd, hc = labels == 1, labels == 0
    asd_mean = ec[asd].mean(axis=0)
    hc_mean = ec[hc].mean(axis=0)
    delta = asd_mean - hc_mean
    brainnet_dir = output_dir / "brainnet" / "primary"
    brainnet_dir.mkdir(parents=True, exist_ok=True)
    _write_node(brainnet_dir / "aal90.node", roi_metadata)
    _write_edge(brainnet_dir / "asd_mean_ec.edge", asd_mean)
    _write_edge(brainnet_dir / "hc_mean_ec.edge", hc_mean)
    _write_edge(brainnet_dir / "delta_ec_asd_minus_hc.edge", delta)
    _write_edge(brainnet_dir / "delta_ec_abs.edge", np.abs(delta))

    ranked = sorted(
        significant_rows,
        key=lambda row: abs(_float(row["asymmetry_adjusted_standardized_effect"])),
        reverse=True,
    )[:top_k]
    # Keep only selected significant edges in the compact matrices, while preserving direction.
    compact_delta = np.zeros((90, 90), dtype=float)
    compact_asd = np.zeros((90, 90), dtype=float)
    compact_hc = np.zeros((90, 90), dtype=float)
    compact_rows = []
    for rank, row in enumerate(ranked, start=1):
        i, j = int(row["roi_i"]), int(row["roi_j"])
        compact_delta[i, j] = delta[i, j]
        compact_delta[j, i] = delta[j, i]
        compact_asd[i, j] = asd_mean[i, j]
        compact_asd[j, i] = asd_mean[j, i]
        compact_hc[i, j] = hc_mean[i, j]
        compact_hc[j, i] = hc_mean[j, i]
        compact_rows.append({"rank": rank, **row})
    compact_dir = brainnet_dir / f"top_{top_k}"
    compact_dir.mkdir(exist_ok=True)
    _write_node(compact_dir / "aal90.node", roi_metadata)
    _write_edge(compact_dir / "asd_mean_ec.edge", compact_asd)
    _write_edge(compact_dir / "hc_mean_ec.edge", compact_hc)
    _write_edge(compact_dir / "delta_ec_asd_minus_hc.edge", compact_delta)
    write_csv(compact_dir / "selected_edges.csv", compact_rows)
    write_csv(
        brainnet_dir / "edge_legend.csv",
        [
            {"file": "delta_ec_asd_minus_hc.edge", "meaning": "signed ASD mean EC minus HC mean EC; positive red/increase, negative blue/decrease in a diverging renderer"},
            {"file": "asd_mean_ec.edge", "meaning": "raw continuous ASD EC marginal probabilities"},
            {"file": "hc_mean_ec.edge", "meaning": "raw continuous HC EC marginal probabilities"},
            {"file": "delta_ec_abs.edge", "meaning": "absolute magnitude of ASD-HC EC difference"},
        ],
    )
    (brainnet_dir / "README.md").write_text(
        "`aal90.node` contains center-of-mass MNI coordinates computed from the repository's "
        "`AAL116_MNI152NLin6Asym.nii.gz` label image. Edge files preserve E[i,j] = i→j. "
        "The signed delta edge file is intended for a red/blue diverging color scale: positive values "
        "are ASD-increased and negative values ASD-decreased. Empty compact files are expected when no "
        "jointly significant pairs pass the pre-registered threshold.\n",
        encoding="utf-8",
    )


def run(output_dir: Path, top_k: int = 20) -> None:
    export_chord(output_dir)
    export_brainnet(output_dir, top_k=top_k)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments.output_dir, arguments.top_k)
