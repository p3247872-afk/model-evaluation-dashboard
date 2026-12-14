"""Train two classifiers on an imbalanced real dataset and build the dashboard.

Usage: python main.py   (all outputs are written next to this file)
"""
from __future__ import annotations

import logging
from pathlib import Path

from sklearn.model_selection import train_test_split

from dashboard import build_analysis, save_html_dashboard, save_png_dashboard
from data import RANDOM_STATE, load_imbalanced_breast_cancer
from evaluation import (ModelResult, cross_validate_models, evaluate_model,
                        metrics_table)
from models import build_models

OUT_DIR = Path(__file__).resolve().parent
LOG = logging.getLogger("dashboard")


def fit_and_evaluate(models: dict, x_train, y_train, x_test, y_test) -> list[ModelResult]:
    """Fit each model on the training split and evaluate on the test split."""
    results = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        results.append(evaluate_model(name, model, x_test, y_test))
    return results


def run_ablation(x_train, y_train, x_test, y_test):
    """Compare each model with and without class weighting (honest check)."""
    import pandas as pd
    rows = []
    for weighted in (False, True):
        results = fit_and_evaluate(build_models(weighted), x_train, y_train, x_test, y_test)
        for r in results:
            rows.append({"Model": r.name, "Class weights": weighted,
                         **{k: round(v, 3) for k, v in r.metrics.items()}})
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(OUT_DIR / "run_log.txt", mode="w", encoding="utf-8")])

    x, y = load_imbalanced_breast_cancer()
    LOG.info("Dataset: %d samples, %d features, malignant=%d (%.1f%%), benign=%d",
             len(y), x.shape[1], y.sum(), 100 * y.mean(), (y == 0).sum())

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE)
    LOG.info("Train=%d (malignant %d) | Test=%d (malignant %d)",
             len(y_train), y_train.sum(), len(y_test), y_test.sum())

    results = fit_and_evaluate(build_models(True), x_train, y_train, x_test, y_test)
    table = metrics_table(results)
    LOG.info("\nTest-set metrics (threshold 0.5):\n%s", table.to_string())
    table.to_csv(OUT_DIR / "metrics.csv")

    cv_table = cross_validate_models(build_models(True), x, y)
    LOG.info("\n5-fold stratified CV:\n%s", cv_table.to_string())
    cv_table.to_csv(OUT_DIR / "cv_metrics.csv")

    ablation = run_ablation(x_train, y_train, x_test, y_test)
    LOG.info("\nAblation (with vs without class weights):\n%s", ablation.to_string(index=False))
    ablation.to_csv(OUT_DIR / "ablation.csv", index=False)

    analysis = build_analysis(results, len(y_test), int(y_test.sum()))
    LOG.info("\nAnalysis:\n%s", analysis)
    (OUT_DIR / "analysis.txt").write_text(analysis + "\n", encoding="utf-8")

    note = (f"Breast Cancer Wisconsin (real data), malignant down-sampled to "
            f"{100 * y.mean():.0f}% of {len(y)} samples. Test set: {len(y_test)} samples, "
            f"{int(y_test.sum())} malignant.")
    save_png_dashboard(results, OUT_DIR / "dashboard.png")
    save_html_dashboard(results, analysis, OUT_DIR / "dashboard.html", note)
    LOG.info("\nWrote dashboard.png, dashboard.html, metrics.csv, cv_metrics.csv, "
             "ablation.csv, analysis.txt, run_log.txt")


if __name__ == "__main__":
    main()
