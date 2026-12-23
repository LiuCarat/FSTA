# Computational Efficiency Analysis

`main_efficiency.py` profiles the existing simulation experiments without changing any model, training objective, split, or baseline output. All new records and temporary training artifacts stay under `MemoryEC/efficiency/outputs/`.

## Metrics and timing boundaries

- `Offline Training (s/fold)` is recorded for cross-network methods only. Existing training summaries are reused when they contain an elapsed time; if a usable checkpoint or a matching timing record is unavailable, the adapter trains into an isolated `profile_artifacts/` directory.
- `Target Time (s/scene)` ends after continuous subject-level predictions have been aggregated into a scene EC matrix. Within-network fitting is included in this time; its offline-training value is `N/A`.
- Peak allocated CUDA memory is reset and measured around target estimation. CPU runs and unavailable measurements are `N/A`.
- Parameter counts include the trainable components of the complete model, even for frozen inference. A single-observation standard deviation is `N/A`, not zero.
- Independent seeds are reported as repeated observations, not added together as if they formed one ensemble inference.

## Commands

Fast, synthetic bookkeeping check:

```bash
python MemoryEC/efficiency/main_efficiency.py --smoke-test
```

Profile one target scene with seed 42 (the selected cross-network fold is inferred from the nine-fold split):

```bash
python MemoryEC/efficiency/main_efficiency.py --methods MemoryEC --seeds 42 --scene Network1_amp --device cuda --gpu-id 0 --output-dir MemoryEC/efficiency/outputs/test_memoryec
python MemoryEC/efficiency/main_efficiency.py --methods FSTA-EC --seeds 42 --scene Network1_amp --device cuda --gpu-id 0 --output-dir MemoryEC/efficiency/outputs/test_fsta
```

Run one fold (cross-network methods estimate all held-out scenes in that fold):

```bash
python MemoryEC/efficiency/main_efficiency.py --methods Transformer ProtoNet ACD 'Diff-prior (MPM)' --seeds 42 --mode single --fold 1 --device cuda --gpu-id 0 --output-dir MemoryEC/efficiency/outputs/test_cross_fold01
```

Run all 18 target scenes for a within-network method, or all nine cross-network folds:

```bash
python MemoryEC/efficiency/main_efficiency.py --methods CR-VAE FSTA-EC F-SRNGC --mode full --seeds 42 1234 2024 --device cuda --gpu-id 0 --resume
python MemoryEC/efficiency/main_efficiency.py --methods Transformer ProtoNet ACD 'Diff-prior (MPM)' MemoryEC --mode full --seeds 42 1234 2024 --device cuda --gpu-id 0 --resume
```

Use a new `--output-dir` when changing the selected scene, fold, seeds, or timing setup; the tool rejects a conflicting config rather than mixing results. `--resume` skips completed scene records. For a real run, use the same machine, GPU, and environment across methods.

## Outputs

The selected output directory contains `config.json`, `fold_results.csv`, `scene_results.csv`, `network_results.csv`, and `overall_summary.csv`. `profile_artifacts/` contains only checkpoints and training profiles created when a compatible original record/checkpoint could not be reused. Existing baseline outputs are read-only from this tool.

## Total-time summary

`total_time.py` produces the paper-facing seed-level summary without retraining:

```bash
python MemoryEC/efficiency/total_time.py --source-efficiency MemoryEC/efficiency/outputs/simulation --output-dir MemoryEC/efficiency/outputs/total_time_existing
```

For Within-network methods, the existing scene timer must contain all 18 scenes for a seed before `Total Time` is marked complete. Its target timer includes target-specific fitting/model selection and EC extraction; because the old timer does not split these components, `training_seconds` and `inference_seconds` remain `N/A` while the combined total is used when complete. F-SRNGC `runtime_seconds` logs are not accepted as formal RTX 5090 records unless hardware metadata is present.

The recommended two-stage formal run is:

```bash
python MemoryEC/efficiency/main_efficiency.py --methods CR-VAE FSTA-EC F-SRNGC --mode full --seeds 42 1234 2024 --device cuda --gpu-id 0 --resume --output-dir MemoryEC/efficiency/outputs/within_rtx5090
python MemoryEC/efficiency/total_time.py --source-efficiency MemoryEC/efficiency/outputs/within_rtx5090 --output-dir MemoryEC/efficiency/outputs/total_time_rtx5090
```

The first command is the expensive formal GPU run and is intentionally not started by the agent. The second command can be rerun safely after interruption; it preserves `N/A` for incomplete seed-method combinations. Cross-network totals can be generated from the existing complete `outputs/simulation` records immediately.

## FSTA-EC timing audit

The FSTA-EC adapter now places its baseline run artifacts under the selected efficiency `--output-dir` and rejects a completed baseline artifact that has no matching efficiency row. This prevents a baseline-internal resume from being mistaken for fresh training.

Run the requested seed-42 audit from fresh initialization, externally timed with GNU `time`:

```bash
/usr/bin/time -v python MemoryEC/efficiency/fsta_audit.py \
  --seed 42 --gpu-id 0 \
  --scenes Network1_amp Network4_amp Network9_amp_amp \
  --output-dir MemoryEC/efficiency/outputs/fsta_audit_rtx5090_seed42
```

The audit requires an RTX 5090 and a new/empty output directory. It verifies 301 epoch rows and counts actual optimizer steps (expected 602 per scene: two subject batches per epoch at batch size 32). `run_scene_seconds_including_postprocess` is the synchronized internal duration for the unchanged baseline training call; `total_runtime_internal_seconds` also includes per-scene data loading and setup. EC post-processing is separately instrumented for epoch-wise aggregation, thresholding, and metrics. FSTA-EC computes attention during each training forward pass, so that inseparable model-forward and device-to-host score-copy time remains in training rather than being falsely labeled as a standalone inference stage. `/usr/bin/time -v` reports whole-process wall time, which additionally includes interpreter startup/imports and cross-scene setup/teardown.
