# ABIDE-I zero-shot transfer

`run_memoryec_abide.py` reuses the all-subject MTLnet pretraining implementation:
18 scenes, all 1080 simulation subjects, RNNENC/RNNDEC, original unsupervised
NLL + diffusion objective, 400 epochs, no early stopping, complete-epoch
subject-weighted training-loss checkpoint selection. Default seed is 42.
No ABIDE BOLD or diagnosis is used in pretraining or EC model selection.

Frozen inference reuses MemoryEC's subject selection and first 90 AAL columns,
checks column labels across subjects, and uses full-length per-subject/ROI
normalization with MemoryEC's standard-deviation floor 1e-6. Unlike MemoryEC's
full-sequence encoder, Diff-prior retains its 49/24 sliding windows with a
terminal-aligned window. Refined class-1 probabilities are averaged across
windows; diagonals are zero, scores are not thresholded or clipped. Features
are all 8010 off-diagonal directed entries in the same row-major order.
The official internal denoised-logit clip is unchanged.

The public evaluate_grouped_svm and print_fold_summary are called unchanged:
outer 5-fold and inner 3-fold site-grouped splits, RBF SVM, fold-local scaling,
original C search, six metrics, Mean ± sample SD (ddof=1), percentages with
two decimal places. Classifier training is supervised as in MemoryEC;
only EC estimation is frozen zero-shot. No final test labels select the EC
checkpoint or classifier hyperparameters.

```bash
# GPU smoke: limited simulation training, two actual ABIDE subjects, all-cohort split checks.
python MemoryEC/baseline/Diffprior/run_memoryec_abide.py --smoke-test --device cuda --gpu-id 0

# Reuse the completed all-subject MTLnet checkpoint (no retraining).
python MemoryEC/baseline/Diffprior/run_memoryec_abide.py --seeds 42 --device cuda --gpu-id 0 --checkpoint MemoryEC/baseline/Diffprior/outputs/mtlnet_all_subjects/seed_42/best.pt

# Or pretrain independently on simulations before ABIDE inference/classification.
python MemoryEC/baseline/Diffprior/run_memoryec_abide.py --seeds 42 --device cuda --gpu-id 0 --epochs 400 --log-every 100
```

Default inference batch size is 1. All files stay in outputs/abide_i/experiment/seed_42;
smoke uses outputs/abide_i/smoke/seed_42. Existing outputs require --resume with
the same arguments, or a new --output-dir. Resume reuses a completed best.pt
and per-subject inference caches; interrupted pretraining restarts from scratch,
not from its last optimizer step. The same external checkpoint must remain
unchanged for resume. Random RNN edge ordering is seeded per subject so skipped
cached subjects do not change the remaining subjects' RNG sequence.

Outputs: config.json, run.json (actual checkpoint arguments, ROI order and CV
indices), ec_continuous.npz ([871,90,90], IDs, labels, sites, ROI names and
features), classification_metrics.csv, subject_predictions.csv, summary.csv.
Internally trained best.pt is retained for safe recovery. Per-subject temporary
caches are removed only after aggregate outputs and classification succeed.
Smoke does not run classification on its two-subject subset and is not an
experimental result. Full experiments are not launched during adaptation.
