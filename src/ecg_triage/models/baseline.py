"""Classical baseline: HRV/morphology features -> HistGradientBoosting.

Kept in sklearn (no extra deps) so `pip install -r requirements.txt` stays
light. Exposes the same predict_proba surface the pipeline expects.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ..config import BaselineConfig
from ..features.classical import extract_feature_matrix


class GBMBaseline:
    def __init__(self, cfg: BaselineConfig, fs: int):
        self.fs = fs
        self.model = HistGradientBoostingClassifier(
            max_iter=cfg.max_iter,
            learning_rate=cfg.learning_rate,
            max_depth=cfg.max_depth,
            class_weight="balanced",
            early_stopping=True,
            random_state=0,
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        feats = extract_feature_matrix(X, self.fs)
        self.model.fit(feats, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        feats = extract_feature_matrix(X, self.fs)
        return self.model.predict_proba(feats)[:, 1]
