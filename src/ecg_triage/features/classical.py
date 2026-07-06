"""Classical ECG features for the gradient-boosting baseline.

Deliberately interpretable and cheap: R-peak detection (no external HR toolbox),
then heart-rate-variability statistics that clinicians actually reason about —
AF is characterized by irregular RR intervals and absent organized atrial
activity, so RMSSD / pNN50 / RR entropy carry most of the AF signal. This gives
the deep models an honest, non-trivial reference to beat.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

FEATURE_NAMES = [
    "rr_mean", "rr_std", "rr_cv", "rmssd", "pnn50",
    "rr_range", "rr_entropy", "hr_bpm",
    "amp_std", "spectral_entropy", "sample_range", "zero_cross_rate",
    "n_peaks", "quality",
]


def detect_rpeaks(window: np.ndarray, fs: int) -> np.ndarray:
    """Simple, robust R-peak detector: normalize, then find_peaks with a
    physiologic refractory distance (~200 ms) and prominence threshold."""
    x = window - np.median(window)
    denom = np.percentile(np.abs(x), 95) + 1e-6
    x = x / denom
    min_dist = int(0.2 * fs)  # 200 ms refractory
    peaks, _ = find_peaks(x, distance=min_dist, prominence=0.35)
    return peaks


def _entropy(values: np.ndarray, bins: int = 16) -> float:
    if len(values) < 2:
        return 0.0
    hist, _ = np.histogram(values, bins=bins, density=True)
    hist = hist[hist > 0]
    p = hist / hist.sum()
    return float(-np.sum(p * np.log(p + 1e-12)))


def _spectral_entropy(window: np.ndarray) -> float:
    spec = np.abs(np.fft.rfft(window)) ** 2
    spec = spec[spec > 0]
    if spec.size == 0:
        return 0.0
    p = spec / spec.sum()
    return float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p)))


def extract_features(window: np.ndarray, fs: int) -> np.ndarray:
    """Return a fixed-length feature vector for one window."""
    w = np.asarray(window, dtype=np.float32)
    peaks = detect_rpeaks(w, fs)

    if len(peaks) >= 3:
        rr = np.diff(peaks) / fs  # seconds
        rr_mean = float(np.mean(rr))
        rr_std = float(np.std(rr))
        rr_cv = rr_std / (rr_mean + 1e-6)
        diff_rr = np.diff(rr)
        rmssd = float(np.sqrt(np.mean(diff_rr ** 2))) if len(diff_rr) else 0.0
        pnn50 = float(np.mean(np.abs(diff_rr) > 0.05)) if len(diff_rr) else 0.0
        rr_range = float(np.ptp(rr))
        rr_entropy = _entropy(rr)
        hr_bpm = 60.0 / (rr_mean + 1e-6)
    else:
        rr_mean = rr_std = rr_cv = rmssd = pnn50 = rr_range = rr_entropy = 0.0
        hr_bpm = 0.0

    amp_std = float(np.std(w))
    spec_ent = _spectral_entropy(w)
    sample_range = float(np.ptp(w))
    zero_cross = float(np.mean(np.abs(np.diff(np.sign(w))) > 0))
    n_peaks = float(len(peaks))
    quality = float(np.mean(np.abs((w - w.mean()) / (w.std() + 1e-6)) < 4.0))

    return np.array([
        rr_mean, rr_std, rr_cv, rmssd, pnn50,
        rr_range, rr_entropy, hr_bpm,
        amp_std, spec_ent, sample_range, zero_cross,
        n_peaks, quality,
    ], dtype=np.float32)


def extract_feature_matrix(X: np.ndarray, fs: int) -> np.ndarray:
    """Vectorized-ish feature extraction over a batch of windows."""
    return np.stack([extract_features(w, fs) for w in X]).astype(np.float32)
