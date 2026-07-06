"""Calibration diagnostics.

An alerting model that is over-confident on artifacts is dangerous even at good
AUC, so we report Expected Calibration Error and a reliability curve. Also
provides temperature scaling to recalibrate logits on a held-out val set.
"""
from __future__ import annotations

import numpy as np


def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15
) -> dict:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(probs, bins) - 1
    idx = np.clip(idx, 0, n_bins - 1)

    ece = 0.0
    curve = []
    n = len(y_true)
    for b in range(n_bins):
        mask = idx == b
        if not np.any(mask):
            continue
        conf = float(np.mean(probs[mask]))
        acc = float(np.mean(y_true[mask]))
        w = float(np.mean(mask))
        ece += w * abs(acc - conf)
        curve.append({"bin": b, "confidence": conf, "accuracy": acc,
                      "count": int(mask.sum())})
    return {"ece": float(ece), "reliability_curve": curve, "n": n}


def temperature_scale(logits: np.ndarray, y_true: np.ndarray,
                      iters: int = 200, lr: float = 0.01) -> float:
    """Fit a single temperature T that minimizes NLL of sigmoid(logits / T).

    Pure-numpy gradient descent to avoid a torch dependency in eval.
    """
    T = 1.0
    z = logits.astype(np.float64)
    y = y_true.astype(np.float64)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-z / T))
        # d NLL / d T
        grad = np.mean((p - y) * (z / (T ** 2)))
        T -= lr * grad
        T = max(T, 1e-2)
    return float(T)
