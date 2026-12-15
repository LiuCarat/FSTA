"""Reusable grouped SVM classification and evaluation utilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


METRIC_ORDER = ("accuracy", "precision", "recall", "f1", "auroc", "auprc")
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 score",
    "auroc": "AUROC",
    "auprc": "AUPRC",
}


@dataclass(frozen=True)
class GroupedSVMConfig:
    outer_folds: int = 5
    inner_folds: int = 3
    c_values: tuple[float, ...] = (1, 5, 10)
    probability_threshold: float = 0.5


DEFAULT_CLASSIFIER_CONFIG = GroupedSVMConfig()


def grouped_stratified_cv(seed: int, folds: int) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)


def classification_metrics(
    y_true: np.ndarray,
    score: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
    }


def evaluate_grouped_svm(
    features: np.ndarray,
    labels: Sequence[int] | np.ndarray,
    groups: Sequence[object] | np.ndarray,
    seed: int,
    config: GroupedSVMConfig = DEFAULT_CLASSIFIER_CONFIG,
    positive_label: int = 1,
    sample_ids: Sequence[object] | None = None,
    class_names: dict[int, str] | None = None,
    verbose: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Run nested site/group-held-out RBF-SVM evaluation.

    Input features are expected to be already extracted by the caller. This function
    has no dependency on a dataset, a particular feature extractor, or MemoryEC.
    """
    features = np.asarray(features)
    labels = np.asarray(labels, dtype=np.int8)
    groups = np.asarray(groups)
    sample_ids = list(range(len(labels))) if sample_ids is None else list(sample_ids)
    class_names = class_names or {0: "0", 1: "1"}
    scores = np.full(len(labels), np.nan, dtype=np.float64)
    predictions = np.full(len(labels), -1, dtype=np.int8)
    fold_ids = np.full(len(labels), -1, dtype=np.int16)
    fold_rows = []

    outer_cv = grouped_stratified_cv(seed, config.outer_folds)
    for fold, (train_index, test_index) in enumerate(
        outer_cv.split(features, labels, groups), start=1
    ):
        if verbose:
            print(
                f"SVM seed={seed}: outer fold {fold}/{config.outer_folds} "
                f"train={len(train_index)} test={len(test_index)}",
                flush=True,
            )
        inner_cv = grouped_stratified_cv(seed + fold, config.inner_folds)
        pipeline = make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=seed,
            ),
        )
        search = GridSearchCV(
            pipeline,
            {"svc__C": list(config.c_values)},
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(features[train_index], labels[train_index], groups=groups[train_index])
        positive_index = int(np.flatnonzero(search.classes_ == positive_label)[0])
        fold_score = search.predict_proba(features[test_index])[:, positive_index]
        fold_prediction = (fold_score >= config.probability_threshold).astype(np.int8)
        scores[test_index] = fold_score
        predictions[test_index] = fold_prediction
        fold_ids[test_index] = fold
        metrics = classification_metrics(labels[test_index], fold_score, fold_prediction)
        best_c = float(search.best_params_["svc__C"])
        fold_rows.append({
            "seed": seed,
            "fold": fold,
            "train_samples": len(train_index),
            "test_samples": len(test_index),
            "train_groups": len(set(groups[train_index])),
            "test_groups": len(set(groups[test_index])),
            "best_kernel": "rbf",
            "best_c": best_c,
            "best_gamma": "scale",
            **metrics,
        })
        if verbose:
            rendered = " | ".join(
                f"{METRIC_LABELS[key]} {100 * metrics[key]:.2f}"
                for key in METRIC_ORDER
            )
            print(f"Fold {fold:02d} best model: C={best_c:g} |{rendered}", flush=True)

    prediction_rows = [
        {
            "seed": seed,
            "fold": int(fold_ids[index]),
            "sample_id": sample_ids[index],
            "group": groups[index],
            "true_label": int(labels[index]),
            "true_class": class_names[int(labels[index])],
            "positive_probability": float(scores[index]),
            "prediction": int(predictions[index]),
            "predicted_class": class_names[int(predictions[index])],
        }
        for index in range(len(labels))
    ]
    return fold_rows, prediction_rows


def print_fold_summary(seed: int, fold_rows: list[dict]) -> None:
    print(f"\n{len(fold_rows)}-fold classification summary — seed {seed}", flush=True)
    print(
        "Metric       | " + " | ".join(f"{METRIC_LABELS[key]:>9}" for key in METRIC_ORDER),
        flush=True,
    )
    means = [np.mean([row[key] for row in fold_rows]) * 100 for key in METRIC_ORDER]
    standard_deviations = [
        np.std([row[key] for row in fold_rows], ddof=1) * 100 for key in METRIC_ORDER
    ]
    print(
        "Mean ± SD    | "
        + " | ".join(
            f"{mean:.2f} ± {standard_deviation:.2f}"
            for mean, standard_deviation in zip(means, standard_deviations)
        ),
        flush=True,
    )
