"""Classifier definitions. Class imbalance is handled with class weights."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import RANDOM_STATE


def build_models(use_class_weight: bool = True) -> dict[str, Pipeline]:
    """Return unfitted models. ``use_class_weight=False`` is for the ablation study."""
    weight = "balanced" if use_class_weight else None
    return {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight=weight, max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample" if use_class_weight else None,
                random_state=RANDOM_STATE, n_jobs=1)),
        ]),
    }
