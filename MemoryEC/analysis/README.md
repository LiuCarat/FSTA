# MemoryEC Analysis

This directory contains post-hoc analysis scripts and generated analysis results.
The scripts share device and data-split helpers in `scripts/common.py`.

## Structure

- `scripts/relation_assignment.py`: extract relation-assignment weights and entropy summaries.
- `scripts/dataset_retrieval.py`: analyze retrieval for one selected checkpoint.
- `scripts/all_checkpoints_retrieval.py`: analyze retrieval across all checkpoints.
- `scripts/compact_retrieval_results.py`: compact existing all-checkpoint outputs without rerunning inference.
- `results/relation_assignment/`: relation-assignment statistics and preview figures.
- `results/all_checkpoints_retrieval/`: compact all-checkpoint retrieval summaries.

Run scripts from the repository root so their default input and output paths resolve correctly.
The single-checkpoint and all-checkpoint retrieval scripts are intentionally separate: one
supports focused inspection, while the other produces comparable summaries across seeds and
folds. Compaction is a separate post-processing step and does not rerun the models.

## Final Sim-to-Real Statistics

`final_transfer_statistics.py` loads the final frozen real-transfer checkpoint and exports
MTLnet effective-connectivity tables, subject/pair Memory recruitment tensors, relation
assignment, source-simulation retrieval summaries, and left/right 3×3 Sim-to-Real retrieval
overlap matrices. It does not train a model or create figures. The source simulation results
are explicitly labeled as checkpoint-training data because all 18 scenes trained the final
transfer model.

```bash
/data/users/liulin/miniconda3/envs/default/bin/python \
  MemoryEC/analysis/final_transfer_statistics.py
```

Repeated runs create `_run02`, `_run03`, and later directories rather than overwriting prior
results. Large per-subject CSV tables are gzip-compressed, while complete numeric tensors are
also retained as `.npy` files for direct downstream plotting.
