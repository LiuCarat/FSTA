# ABIDE-I Classification Transfer

`abide_main.py` trains MemoryEC on the complete simulation set, freezes that
checkpoint, converts each ABIDE-I scan into a continuous directed EC feature
vector, and evaluates an SVM classifier with nested site-grouped cross-validation.
The ABIDE-I time series are never smoothed, and MemoryEC outputs are not
thresholded or binarized.

The current `cpac/filt_noglobal/*_rois_aal.1D` files contain 116 ROI columns.
Feature extraction uses only the first 90 columns and ignores the trailing 26
ROIs. Variable time-series lengths are handled by batching scans with matching
lengths.

Subject IDs are matched from the filename to `SUB_ID` in
`Phenotypic_Processing.csv`. `DX_GROUP=1` is ASD and `DX_GROUP=2` is Control.
The outer and inner `StratifiedGroupKFold` splits hold out acquisition sites,
reducing site leakage. Each outer test fold is predicted once. The classifier is
fixed to RBF SVM with `gamma="scale"`; inner-fold AUROC selects
`C = [0.1, 1, 5, 10]`. Per-fold metrics and the selected kernel, `C`, and gamma
are saved. The console reports
the five-fold mean and sample SD; no pooled OOF metric is reported. With
`--checkpoint-selection best`, the simulation checkpoint is selected
by the all-simulation training loss, matching `MemoryEC/real_main.py` (there is
no separate simulation validation set in this full-data pretraining stage).

Example:

```bash
/data/users/liulin/miniconda3/envs/default/bin/python \
  MemoryEC/classification/abide_main.py \
  --seeds 42 1234 2024
```

Useful options include `--no-use-temporal-smoothing`, `--inference-batch-size`,
`--outer-folds` and `--inner-folds`. Smoothing only
affects simulation pretraining. Results are written to a uniquely named folder
under `MemoryEC/outputs/classification`; existing runs are not
overwritten. Repeating the same command automatically creates `_run02`,
`_run03`, and subsequent numbered output directories.

## ADHD200 Classification Transfer

`adhd200_main.py` follows the same simulation pretraining, frozen EC extraction,
and nested site-grouped SVM evaluation workflow. It reads
`dataset/ADHD200/cpac/filt_noglobal` and matches subject IDs against `ScanDir ID`
in `dataset/ADHD200/Phenotypic_Processing.csv`. `DX=0` is Control; `DX=1/2/3`
are combined into ADHD (positive class). Groups come from `Site`.

The first two numeric columns in these files are time and frame index, not
brain regions. They are excluded before selecting the first 90 of 116 AAL ROIs.
The resulting feature vector has 8,010 non-diagonal directed EC probabilities.
Real scans receive no random augmentation. The classifier uses RBF SVM,
`gamma="scale"`, and inner-CV search over `C=[0.1, 1, 5, 10]`.

```bash
/data/users/liulin/miniconda3/envs/default/bin/python \
  MemoryEC/classification/adhd200_main.py --seeds 42
```

Training and inference options match the ABIDE entry point. Results, per-fold
best SVM parameters, and subject predictions are saved under
`MemoryEC/outputs/classification/MemoryEC_ADHD200_C-PAC_*`, with numbered run
directories when repeating a configuration. No pooled OOF metrics are computed.
