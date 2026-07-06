"""Fast smoke tests for the non-deep spine (runs without torch/wfdb).

These validate data building, patient-level splitting (no leakage), classical
feature extraction, the GBM baseline, and the headline metric plumbing on
synthetic data. Deep-model tests are marked and skipped if torch is absent.

Run:  pytest -q
"""
import numpy as np
import pytest

from ecg_triage.config import Config
from ecg_triage.data import (
    load_train_and_ood, patient_level_split, assert_no_patient_leakage,
)
from ecg_triage.features import extract_feature_matrix, FEATURE_NAMES
from ecg_triage.models import GBMBaseline
from ecg_triage.evaluation import (
    fp_reduction_at_sensitivity, ranking_metrics, threshold_for_sensitivity,
    operating_point, expected_calibration_error, bootstrap_ci,
)


@pytest.fixture(scope="module")
def small_cfg():
    cfg = Config()
    cfg.data.synthetic_patients = 80
    cfg.data.max_train_patients = 80
    return cfg


@pytest.fixture(scope="module")
def data(small_cfg):
    return load_train_and_ood(small_cfg)


def test_train_ood_disjoint_patients(data):
    train, ood = data
    assert_no_patient_leakage(train, ood)
    assert len(train) > 0 and len(ood) > 0


def test_patient_level_split_no_leakage(data, small_cfg):
    train, _ = data
    tr, val = patient_level_split(train, small_cfg.data.val_fraction, seed=3)
    assert_no_patient_leakage(tr, val)
    # both splits should contain some positives under the stratified split
    assert tr.y.sum() > 0 and val.y.sum() > 0


def test_windows_have_expected_length(data, small_cfg):
    train, _ = data
    assert train.X.shape[1] == small_cfg.signal.window_samples


def test_feature_matrix_shape(data):
    train, _ = data
    feats = extract_feature_matrix(train.X[:16], 250)
    assert feats.shape == (16, len(FEATURE_NAMES))
    assert np.isfinite(feats).all()


def test_gbm_baseline_learns_something(data, small_cfg):
    train, ood = data
    tr, _ = patient_level_split(train, 0.2, seed=1)
    base = GBMBaseline(small_cfg.baseline, 250).fit(tr.X, tr.y)
    scores = base.predict_proba(ood.X)
    auc = ranking_metrics(ood.y, scores)["roc_auc"]
    assert auc > 0.7  # synthetic AF is separable; sanity floor


def test_threshold_meets_target_sensitivity(data):
    _, ood = data
    scores = np.random.default_rng(0).random(len(ood.y))
    thr = threshold_for_sensitivity(ood.y, scores, 0.99)
    op = operating_point(ood.y, scores, thr)
    assert op.sensitivity >= 0.99 - 1e-6


def test_fp_reduction_monotone_transform_is_zero(data):
    """A monotone transform of scores cannot change FP@sensitivity -> 0% reduction."""
    _, ood = data
    rng = np.random.default_rng(0)
    s = rng.random(len(ood.y))
    res = fp_reduction_at_sensitivity(ood.y, s, s ** 2, target_sensitivity=0.9)
    assert abs(res["fp_reduction_pct"]) < 1e-6


def test_calibration_and_bootstrap_run(data):
    _, ood = data
    s = np.clip(ood.y * 0.6 + np.random.default_rng(0).random(len(ood.y)) * 0.4, 0, 1)
    ece = expected_calibration_error(ood.y, s)["ece"]
    assert 0.0 <= ece <= 1.0
    ci = bootstrap_ci(lambda y, x: float(np.mean(x[y == 1])) if (y == 1).any() else 0.0,
                      ood.y, s, n_boot=50)
    assert ci["lo"] <= ci["mean"] <= ci["hi"]
