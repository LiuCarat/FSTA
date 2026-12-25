"""Run the independent ABIDE-I MemoryEC directional-connectivity case study."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from MemoryEC.caseStudy.common import DEFAULT_CHECKPOINT, DEFAULT_OUTPUT_DIR, save_json


ROOT = Path(__file__).resolve().parents[2]


def execute(module: str, arguments: list[str]) -> None:
    command = [sys.executable, "-m", module, *arguments]
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-subjects", type=int)
    parser.add_argument("--equivalence-bound", type=float, default=0.10)
    parser.add_argument("--fdr-threshold", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    extract_args = ["--output-dir", str(args.output_dir), "--checkpoint", str(args.checkpoint), "--device", args.device, "--batch-size", str(args.batch_size)]
    if args.max_subjects is not None:
        extract_args.extend(["--max-subjects", str(args.max_subjects)])
    execute("MemoryEC.caseStudy.extract_features", extract_args)
    execute("MemoryEC.caseStudy.statistical_analysis", ["--output-dir", str(args.output_dir), "--equivalence-bound", str(args.equivalence_bound), "--fdr-threshold", str(args.fdr_threshold)])
    execute("MemoryEC.caseStudy.export_visualization", ["--output-dir", str(args.output_dir), "--top-k", str(args.top_k)])
    save_json(args.output_dir / "statistics" / "run_config.json", {
        "checkpoint": str(args.checkpoint.resolve()),
        "device": args.device, "batch_size": args.batch_size, "max_subjects": args.max_subjects,
        "equivalence_bound": args.equivalence_bound, "sensitivity_bounds": [0.05, 0.10, 0.15],
        "fdr_threshold": args.fdr_threshold, "top_k": args.top_k,
    })
    write_summary(args.output_dir)


def write_summary(output_dir: Path) -> None:
    def rows(name: str) -> list[dict[str, str]]:
        with name.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    metadata = rows(output_dir / "raw_data" / "subject_metadata.csv")
    significant = rows(output_dir / "statistics" / "significant_roi_pairs.csv")
    representatives = rows(output_dir / "representative_pairs" / "primary_roi_pairs.csv")
    run_config_path = output_dir / "statistics" / "run_config.json"
    run_config = {}
    if run_config_path.exists():
        run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    top_k = run_config.get("top_k", 20)
    representative_text = "\n".join(
        f"- {row['representative_rank']}. {row['roi_i_label']} → {row['roi_j_label']}; "
        f"FC equivalent={row['fc_equivalent']}; adjusted asymmetry effect="
        f"{float(row['asymmetry_adjusted_standardized_effect']):.4g}; q_joint={float(row['q_joint']):.4g}; "
        f"flip={row['direction_preference_flip']}"
        for row in representatives
    ) or "- None passed the joint FC-equivalence plus FDR threshold."
    summary = f"""# ASD-related Directional Connectivity Alterations Beyond Functional Correlation

## Configuration

- Dataset: ABIDE-I C-PAC `filt_noglobal`, first 90 columns of the repository AAL116 time series (AAL90 cortical/subcortical subset).
- Subjects: {len(metadata)} total; ASD={sum(row['diagnosis'] == 'ASD' for row in metadata)}, HC={sum(row['diagnosis'] == 'HC' for row in metadata)}.
- Atlas/coordinates: `dataset/atlas/AAL116_MNI152NLin6Asym.nii.gz`; ROI order and labels were checked against the input header.
- EC: raw continuous MemoryEC marginal relation probabilities from the existing seed-42 best checkpoint; no thresholding or re-training.
- Direction: `E[i,j]` means source ROI `i` → target ROI `j`; for an unordered pair, asymmetry is `E[i,j] - E[j,i]`.

## Statistics

- Pearson FC was Fisher-z transformed and tested by TOST with equivalence bounds ±0.05, ±0.10, and ±0.15; the active bound is ±0.10.
- Directional asymmetry and each directed EC orientation were tested with complete-case covariate-adjusted regression including age, sex, mean FD, and site indicators when available.
- `p_joint = max(p_equivalence, p_asymmetry)` and BH-FDR were applied over all {90 * 89 // 2} unordered ROI pairs. The primary cutoff is q < 0.05.
- Jointly significant pairs: {len(significant)}. Representative pairs: {len(representatives)}.

## Representative pairs

{representative_text}

## Outputs

- `raw_data/` contains subject/ROI metadata and FC/EC matrices.
- `statistics/` contains all-pair and significant-pair inference tables.
- `representative_pairs/` contains selected ROI-pair summaries and subject-level data.
- `brainnet/primary/` contains full and top-{top_k} directional `.node/.edge` files; `chord/primary/` contains network-pair counts and normalized proportions.

## Limitations

This is an exploratory ABIDE-I analysis. ABIDE-I does not provide ground-truth causal connectivity, so EC differences are interpreted as ASD-related differences in estimated effective connectivity, not proven causal mechanisms. The network labels used for Chord aggregation are transparent AAL-based groupings, not independently validated canonical functional-network assignments. No independent validation cohort was supplied. Missing covariates lead to complete-case exclusion for adjusted directional models; the exact counts are recorded in `statistics/analysis_design.txt`.
"""
    (output_dir / "analysis_summary.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()
