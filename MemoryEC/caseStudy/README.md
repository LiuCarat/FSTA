# MemoryEC ABIDE-I Case Study

This package contains the reproducible code for the directional-connectivity
case study. It reuses the Seed 42, Epoch 158 checkpoint; it does not change the
model or training configuration. Running the extraction or relation-pattern
step performs inference, so do not run those commands when only inspecting the
archived results.

## Workflow

Run commands from the repository root:

```bash
python -m MemoryEC.caseStudy.extract_features --device cpu --batch-size 16
python -m MemoryEC.caseStudy.statistical_analysis
python -m MemoryEC.caseStudy.export_visualization --top-k 20
python -m MemoryEC.caseStudy.extended_analysis
python -m MemoryEC.caseStudy.relation_pattern_analysis --device cpu --batch-size 16
```

`extract_features` writes subject metadata, ROI metadata, Pearson FC and raw
continuous EC matrices to `MemoryEC/outputs/case_study/raw_data/`.
`statistical_analysis` reads those files and writes the all-pair and primary
significant-pair tables. `export_visualization` exports the primary BrainNet
and Chord input data. `extended_analysis` performs the existing centered-EC
robustness post-processing and exports its tables. The final command extracts
the four relation probabilities and analyzes Reciprocal probabilities. Each
module also supports `--help` for input/output overrides.

## Definitions

- Input: ABIDE-I C-PAC `filt_noglobal`, first 90 AAL columns.
- FC: subject-level Pearson correlation; Fisher-z is used for equivalence tests.
- EC: raw continuous MemoryEC marginal relation probabilities, not thresholded.
- Direction: `E[i,j]` means source ROI `i` to target ROI `j`.
- Pair asymmetry: `E[i,j] - E[j,i]`, with pair indices `i < j`.
- Primary joint criterion: TOST bound ±0.10, `p_joint = max(p_equivalence,
  p_asymmetry)`, and BH-FDR `q < 0.05`; ±0.05 and ±0.15 are sensitivity bounds.
- AAL network groupings are explicitly defined anatomical groupings, not
  canonical Yeo networks. ABIDE-I provides no causal ground truth; results are
  estimated EC associations and remain exploratory without independent
  validation.

See `MemoryEC/outputs/case_study/README.md` for the archived output map and
which files to use for plotting.
