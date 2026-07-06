"""Synthetic single-lead ECG so the pipeline and demo run with zero downloads.

This is a *demo/smoke-test* generator, NOT a physiological simulator. It makes
plausible-looking traces with three regimes — normal sinus rhythm, AF-like
irregular RR with absent P-waves, and pure artifact/noise — so every code path
(preprocess -> two-stage -> metrics -> Streamlit) exercises end to end before
real data arrives. Real results come from Icentia11k / MIT-BIH (see datasets.py).
"""
from __future__ import annotations

import numpy as np

from .labels import Rhythm


def _beat_template(fs: int, kind: str = "normal") -> np.ndarray:
    """A single PQRST complex (~0.8 s) as a sum of Gaussians."""
    t = np.linspace(0, 0.8, int(0.8 * fs), endpoint=False)

    def g(center, amp, width):
        return amp * np.exp(-((t - center) ** 2) / (2 * width ** 2))

    p = g(0.15, 0.10, 0.020) if kind != "af" else 0.0   # AF: absent/chaotic P
    q = g(0.33, -0.08, 0.008)
    r = g(0.36, 1.00, 0.010)
    s = g(0.39, -0.20, 0.010)
    tw = g(0.55, 0.25, 0.030)
    return (p + q + r + s + tw).astype(np.float32)


def _synth_trace(rhythm: Rhythm, fs: int, seconds: float, rng: np.random.Generator) -> np.ndarray:
    n = int(seconds * fs)
    x = np.zeros(n, dtype=np.float32)

    if rhythm == Rhythm.ARTIFACT:
        # Motion/noise: wandering baseline + broadband noise + occasional spikes.
        base = np.cumsum(rng.normal(0, 0.03, n)).astype(np.float32)
        noise = rng.normal(0, 0.5, n).astype(np.float32)
        x = base + noise
        for _ in range(rng.integers(2, 6)):
            i = rng.integers(0, n)
            x[i : i + 3] += rng.normal(0, 3.0)
        return x

    # Rhythm regimes differ in RR-interval statistics.
    if rhythm == Rhythm.AF:
        mean_rr, rr_sd, kind = 0.62, 0.14, "af"      # fast, highly irregular
    elif rhythm == Rhythm.VT:
        mean_rr, rr_sd, kind = 0.34, 0.03, "vt"      # very fast, regular, wide
    else:  # NSR
        mean_rr, rr_sd, kind = 0.85, 0.03, "normal"  # regular

    beat = _beat_template(fs, kind="normal" if kind != "af" else "af")
    if kind == "vt":
        beat = np.interp(np.linspace(0, 1, int(len(beat) * 1.6)),
                         np.linspace(0, 1, len(beat)), beat).astype(np.float32)

    pos = 0
    while pos < n:
        rr = max(0.25, rng.normal(mean_rr, rr_sd))
        step = int(rr * fs)
        end = min(pos + len(beat), n)
        x[pos:end] += beat[: end - pos]
        pos += step

    # Light baseline wander + measurement noise on every physiologic trace.
    t = np.arange(n) / fs
    x += 0.05 * np.sin(2 * np.pi * 0.25 * t).astype(np.float32)
    x += rng.normal(0, 0.02, n).astype(np.float32)
    return x


def make_synthetic_dataset(
    n_patients: int,
    fs: int,
    seconds_per_record: float = 120.0,
    seed: int = 0,
):
    """Yield (patient_id, signal, fs, rhythm_label_int) records.

    Each synthetic patient is assigned a dominant rhythm; the trace is a mix of
    that rhythm plus interspersed artifact segments, mirroring real ambulatory
    data where noise is the dominant source of false alerts.
    """
    rng = np.random.default_rng(seed)
    # Prevalence roughly mirrors ambulatory monitoring: mostly NSR + noise,
    # a minority AF, rare VT. Imbalance is the whole point of the problem.
    rhythm_choices = (
        [Rhythm.NSR] * 5 + [Rhythm.AF] * 2 + [Rhythm.ARTIFACT] * 2 + [Rhythm.VT] * 1
    )
    for pid in range(n_patients):
        dominant = rng.choice(rhythm_choices)
        # Build the record as a sequence of ~10 s segments.
        seg_len = 10.0
        n_segs = int(seconds_per_record / seg_len)
        segs, labels = [], []
        for _ in range(n_segs):
            # 25% of segments are artifact regardless of dominant rhythm.
            r = Rhythm.ARTIFACT if rng.random() < 0.25 else dominant
            segs.append(_synth_trace(r, fs, seg_len, rng))
            labels.append(int(r))
        signal = np.concatenate(segs).astype(np.float32)
        yield (f"synthetic_{pid:05d}", signal, fs, labels, seg_len)
