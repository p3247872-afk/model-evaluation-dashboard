"""Metric computation, ROC data, cross-validation and model selection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             fbeta_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate

from data import RANDOM_STATE

METRIC_COLUMNS = ["Precision", "Recall", "F1", "F2", "ROC-AUC", "PR-AUC"]


@dataclass
class ModelResult:
    """Everything the dashboard needs for one fitted model."""
    name: str
    y_true: np.ndarray
    y_score: np.ndarray
    y_pred: np.ndarray
    metrics: dict[str, float]
    confusion: np.ndarray  # [[TN, FP], [FN, TP]]
    fpr: np.ndarray
    tpr: np.ndarray


def compute_metrics(y_true, y_pred, y_score) -> dict[str, float]:
    """Positive class = 1 (the minority). zero_division=0 avoids warnings."""
    return {
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "F2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
        "PR-AUC": average_precision_score(y_true, y_score),
    }


def evaluate_model(name, model, x_test, y_test, threshold: float = 0.5) -> ModelResult:
    """Evaluate a fitted model on held-out data at a decision threshold."""
    y_true = np.asarray(y_test)
    y_score = model.predict_proba(x_test)[:, 1]
    y_pred = (y_score >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return ModelResult(
        name=name, y_true=y_true, y_score=y_score, y_pred=y_pred,
        metrics=compute_metrics(y_true, y_pred, y_score),
        confusion=confusion_matrix(y_true, y_pred, labels=[0, 1]),
        fpr=fpr, tpr=tpr,
    )


def metrics_table(results: list[ModelResult]) -> pd.DataFrame:
    """Metrics comparison table (one row per model)."""
    table = pd.DataFrame({r.name: r.metrics for r in results}).T[METRIC_COLUMNS]
    table.index.name = "Model"
    return table.round(3)


def cross_validate_models(models: dict, x, y, folds: int = 5) -> pd.DataFrame:
    """Stratified k-fold mean/std; the test split alone has very few positives."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"Precision": "precision", "Recall": "recall", "F1": "f1", "ROC-AUC": "roc_auc"}
    rows = {}
    for name, model in models.items():
        scores = cross_validate(model, x, y, cv=cv, scoring=scoring)
        rows[name] = {
            f"{metric} (mean ± std)":
                f"{scores[f'test_{metric}'].mean():.3f} ± {scores[f'test_{metric}'].std():.3f}"
            for metric in scoring
        }
    table = pd.DataFrame(rows).T
    table.index.name = "Model"
    return table


def pick_preferred_model(results: list[ModelResult]) -> ModelResult:
    """Prefer highest F2 (recall-weighted: a missed cancer costs more than a
    false alarm); break ties with ROC-AUC."""
    return max(results, key=lambda r: (round(r.metrics["F2"], 6), r.metrics["ROC-AUC"]))
