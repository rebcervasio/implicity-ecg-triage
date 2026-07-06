"""Evaluation metrics, centered on the alert-triage operating point.

The headline number, mirroring Implicity's published ILR ECG Analyzer result
("false positives reduced by 79% at 99% sensitivity"): with sensitivity for
actionable arrhythmia pinned at a target, how much does the two-stage system
cut false-positive alerts versus the Stage-1 detector alone?

All point estimates come with bootstrap confidence intervals, because on
imbalanced ECG data a single number without a CI is not a result.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


@dataclass
class OperatingPoint:
    threshold: float
    sensitivity: float          # recall on actionable class
    specificity: float
    fp_count: int               # false positive alerts
    fp_rate: float              # FP per non-actionable window
    tp_count: int
    n_positive: int
    n_negative: int


def threshold_for_sensitivity(
    y_true: np.ndarray, scores: np.ndarray, target_sensitivity: float
) -> float:
    """Highest threshold whose sensitivity >= target (fewest false alarms while
    still catching the required fraction of true events)."""
    pos_scores = np.sort(scores[y_true == 1])  # ascending
    n_pos = len(pos_scores)
    if n_pos == 0:
        return 0.5
    # Retain at least k highest-scoring positives so sensitivity >= target,
    # then pick the highest threshold that keeps exactly those k (fewest FPs).
    k = int(np.ceil(target_sensitivity * n_pos))
    k = min(max(k, 1), n_pos)
    thr = float(pos_scores[n_pos - k])       # smallest score among the retained k
    return np.nextafter(thr, -np.inf)        # nudge below to include the boundary


def operating_point(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> OperatingPoint:
    pred = (scores >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    sens = tp / max(n_pos, 1)
    spec = 1.0 - fp / max(n_neg, 1)
    return OperatingPoint(
        threshold=float(threshold), sensitivity=sens, specificity=spec,
        fp_count=fp, fp_rate=fp / max(n_neg, 1), tp_count=tp,
        n_positive=n_pos, n_negative=n_neg,
    )


def fp_reduction_at_sensitivity(
    y_true: np.ndarray,
    stage1_scores: np.ndarray,
    two_stage_scores: np.ndarray,
    target_sensitivity: float = 0.99,
) -> dict:
    """The headline result.

    Both systems are calibrated to the same target sensitivity on this set;
    we then compare their false-positive counts. `two_stage_scores` is the
    combined score (e.g. min/product of stage-1 and stage-2 keep-probabilities)
    on the same windows.
    """
    thr1 = threshold_for_sensitivity(y_true, stage1_scores, target_sensitivity)
    thr2 = threshold_for_sensitivity(y_true, two_stage_scores, target_sensitivity)
    op1 = operating_point(y_true, stage1_scores, thr1)
    op2 = operating_point(y_true, two_stage_scores, thr2)

    fp_reduction = (
        (op1.fp_count - op2.fp_count) / op1.fp_count if op1.fp_count > 0 else 0.0
    )
    return {
        "target_sensitivity": target_sensitivity,
        "stage1": asdict(op1),
        "two_stage": asdict(op2),
        "fp_reduction_pct": 100.0 * fp_reduction,
        "achieved_sensitivity_stage1": op1.sensitivity,
        "achieved_sensitivity_two_stage": op2.sensitivity,
    }


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    out = {}
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
        out["pr_auc"] = float(average_precision_score(y_true, scores))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def bootstrap_ci(
    metric_fn,
    y_true: np.ndarray,
    *score_arrays: np.ndarray,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict:
    """Patient-agnostic window bootstrap CI for a scalar metric.

    metric_fn(y_true, *scores) -> float. For metrics returning dicts, wrap to
    extract the scalar of interest before passing in.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(metric_fn(y_true[idx], *[s[idx] for s in score_arrays]))
        except Exception:
            continue
    vals = np.asarray(vals, dtype=float)
    lo = float(np.quantile(vals, (1 - ci) / 2))
    hi = float(np.quantile(vals, 1 - (1 - ci) / 2))
    return {"mean": float(np.mean(vals)), "lo": lo, "hi": hi, "ci": ci}
