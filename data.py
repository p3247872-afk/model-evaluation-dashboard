"""Dataset loading: a real-world medical dataset made realistically imbalanced."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

RANDOM_STATE = 42
POSITIVE_LABEL = "malignant"


def load_imbalanced_breast_cancer(
    minority_fraction: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load Breast Cancer Wisconsin and down-sample malignant cases.

    The original data is ~37% malignant (mild imbalance). In screening, cancer is
    rare, so malignant (label 1, the positive class) is down-sampled to
    ``minority_fraction`` of the final dataset. Benign cases are all kept.
    """
    if not 0.0 < minority_fraction < 0.5:
        raise ValueError("minority_fraction must be in (0, 0.5)")

    raw = load_breast_cancer(as_frame=True)
    features = raw.data
    # sklearn encodes malignant=0, benign=1; flip so malignant is the positive class.
    target = 1 - raw.target

    majority_idx = target.index[target == 0]
    minority_idx = target.index[target == 1]
    n_minority = round(minority_fraction / (1 - minority_fraction) * len(majority_idx))
    n_minority = min(n_minority, len(minority_idx))

    rng = np.random.default_rng(random_state)
    kept_minority = rng.choice(minority_idx, size=n_minority, replace=False)
    keep = np.sort(np.concatenate([majority_idx.to_numpy(), kept_minority]))
    return features.loc[keep].reset_index(drop=True), target.loc[keep].reset_index(drop=True)
