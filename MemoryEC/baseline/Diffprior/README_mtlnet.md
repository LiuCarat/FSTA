# MTLnet zero-shot transfer

Run `run_memoryec_mtlnet.py`. Pretraining uses all 18 simulation scenes and
all 1080 subjects, without a training/validation subject split. MTLnet is never used for training
or checkpoint selection. This is not the simulation nine-fold evaluation.

The model, unsupervised objective and default 400-epoch budget are reused from
the simulation entry. Default seed: 42. Each seed trains one model
shared across node counts. Early stopping is disabled; nonzero patience is rejected.
Checkpoint selection uses the complete epoch's subject-weighted mean unsupervised
training total loss (NLL + lambda_diff * diffusion), before gradient loss scaling.
Each subject contributes exactly one sampled window per epoch. Partial batches
are weighted by their actual subject counts, not equally with full batches.

MemoryEC's exact normalize_per_roi function (population std, minimum 1e-6)
is used on each complete subject sequence before windowing. 49-frame windows with stride 24 and a
terminal-aligned window are applied to simulations and MTLnet. Valid lengths
are respected. Training draws one uniform window per subject per epoch.
Inference averages refined P(type=1) over all windows, then over subjects.
Output direction is EC[source,target]; diagonals are zero, no thresholding
or probability clipping is applied. Internal official diffusion refinement
and its denoised-logit stability clip remain unchanged.

```bash
# Small real-data training and inference smoke test, not an experiment.
python MemoryEC/baseline/Diffprior/run_memoryec_mtlnet.py --smoke-test --seeds 42 --device cuda --gpu-id 0

# Formal experiment: all simulations -> frozen inference on 23 subjects per side.
python MemoryEC/baseline/Diffprior/run_memoryec_mtlnet.py --seeds 42 --epochs 400 --patience 0 --device cuda --gpu-id 0 --save-checkpoint --log-every 100

# Inference only using a compatible saved checkpoint; architecture comes from checkpoint.
python MemoryEC/baseline/Diffprior/run_memoryec_mtlnet.py --seeds 42 --device cuda --checkpoint MemoryEC/baseline/Diffprior/outputs/mtlnet_all_subjects/seed_42/best.pt --output-dir MemoryEC/baseline/Diffprior/outputs/mtlnet_reinference
```

Outputs default to `outputs/mtlnet_all_subjects/seed_SEED/`: config.json, run.json,
scene_metrics.csv, ec_continuous.npz, left_ec_continuous.npy and
right_ec_continuous.npy. Optional best.pt is retained with --save-checkpoint.
NPZ includes group/subject continuous matrices, subject IDs and ROI names.
run.json records ROI order, per-scene subject counts, best epoch/training loss,
elapsed time and CUDA peak memory if available. Existing nonempty seed
directories are refused, never overwritten. Temporary best checkpoints are
removed only after outputs save. Smoke outputs use a separate smoke/ subfolder.

MTLnet reference adjacency is used only for final off-diagonal AUROC/AUPRC,
not for loss, model selection or thresholds. These metrics compare against
the provided reference graph, not an independently established causal truth.

CPU smoke validation passed with real simulation training examples
of two node counts and two MTLnet subjects per hemisphere. A smoke-trained
checkpoint is only for functional checks, not valid experimental results.
Full training has not been started. GPU timing/memory must be checked locally.
