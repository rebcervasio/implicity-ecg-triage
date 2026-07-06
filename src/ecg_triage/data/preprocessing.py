"""Signal-level data treatment for single-lead ECG.

Everything a physiologist would expect before a model sees the trace:
baseline-wander removal + high-frequency noise suppression (band-pass),
resampling to a common rate so cross-dataset training is valid, fixed-length
windowing, and per-window normalization with artifact clipping.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

from ..config import SignalConfig


def bandpass(signal: np.ndarray, fs: int, cfg: SignalConfig) -> np.ndarray:
    """Zero-phase Butterworth band-pass. Removes baseline wander (<0.5 Hz)
    and high-frequency noise (>40 Hz) while preserving QRS morphology."""
    nyq = 0.5 * fs
    low = cfg.bandpass_low_hz / nyq
    high = min(cfg.bandpass_high_hz / nyq, 0.99)
    sos = butter(cfg.filter_order, [low, high], btype="band", output="sos")
    # filtfilt for zero phase distortion (important for morphology features).
    return sosfiltfilt(sos, signal).astype(np.float32)


def resample_to(signal: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    """Polyphase resampling to the target rate. No-op when rates match."""
    if fs_in == fs_out:
        return signal.astype(np.float32)
    # Reduce to a rational ratio for resample_poly.
    from math import gcd
    g = gcd(int(fs_in), int(fs_out))
    up, down = fs_out // g, fs_in // g
    return resample_poly(signal, up, down).astype(np.float32)


def normalize_window(w: np.ndarray, cfg: SignalConfig) -> np.ndarray:
    if cfg.normalize == "zscore":
        mu, sd = float(np.mean(w)), float(np.std(w) + 1e-6)
        w = (w - mu) / sd
        if cfg.clip_sigma:
            w = np.clip(w, -cfg.clip_sigma, cfg.clip_sigma)
    elif cfg.normalize == "minmax":
        lo, hi = float(np.min(w)), float(np.max(w))
        w = (w - lo) / (hi - lo + 1e-6)
    return w.astype(np.float32)


def preprocess_record(signal: np.ndarray, fs_in: int, cfg: SignalConfig) -> np.ndarray:
    """Full-record cleanup: resample then band-pass. Windowing happens later."""
    x = resample_to(np.asarray(signal, dtype=np.float32), fs_in, cfg.target_fs)
    x = bandpass(x, cfg.target_fs, cfg)
    return x


def window_signal(
    signal: np.ndarray,
    cfg: SignalConfig,
) -> np.ndarray:
    """Slice a (already-resampled) 1-D trace into fixed-length windows.

    Returns array of shape (n_windows, window_samples). Trailing remainder
    shorter than one window is dropped.
    """
    n = cfg.window_samples
    stride = int(round(cfg.window_stride_seconds * cfg.target_fs))
    if len(signal) < n:
        return np.empty((0, n), dtype=np.float32)
    starts = range(0, len(signal) - n + 1, stride)
    windows = np.stack([signal[s : s + n] for s in starts]).astype(np.float32)
    return windows


def quality_index(window: np.ndarray) -> float:
    """Cheap signal-quality heuristic in [0, 1] (higher = cleaner).

    Used for optional flat-line / saturation rejection and as a demo feature.
    Combines flat-line detection and a crude SNR-ish proxy.
    """
    w = np.asarray(window, dtype=np.float32)
    if np.std(w) < 1e-4:
        return 0.0
    # Fraction of samples within a plausible amplitude band after z-scoring.
    z = (w - w.mean()) / (w.std() + 1e-6)
    inliers = float(np.mean(np.abs(z) < 4.0))
    return inliers
