"""Unified label schema and cross-dataset harmonization.

Different PhysioNet sources use different annotation vocabularies. We map all
of them onto one small, clinically meaningful schema, then derive the binary
"actionable arrhythmia" target that the alerting pipeline is optimized for.

Design choice: the positive (actionable) class is the AF family (AF/AFL) plus
sustained ventricular arrhythmia. Everything else — normal sinus rhythm and,
crucially, artifact/noise — is a negative. This mirrors the real alert-triage
problem: the device over-flags, and most flags are non-actionable.
"""
from __future__ import annotations

from enum import IntEnum


class Rhythm(IntEnum):
    """Fine-grained rhythm classes used internally."""
    NSR = 0          # normal sinus rhythm
    AF = 1           # atrial fibrillation / flutter (AF family)
    VT = 2           # ventricular tachycardia / sustained ventricular arrhythmia
    OTHER = 3        # other non-actionable rhythms (e.g. isolated ectopy runs)
    ARTIFACT = 4     # noise / motion / non-physiologic


# Actionable = an alert a clinician would want to see and act on.
ACTIONABLE = {Rhythm.AF, Rhythm.VT}


def is_actionable(rhythm: int) -> int:
    """Binary target used by the two-stage alerting pipeline."""
    return int(rhythm in ACTIONABLE)


# ---- Source-specific annotation maps ----------------------------------------
# Keys are the raw rhythm-annotation strings each dataset emits.

_MITBIH_AFDB = {
    "(N": Rhythm.NSR,
    "(AFIB": Rhythm.AF,
    "(AFL": Rhythm.AF,
    "(J": Rhythm.OTHER,     # AV junctional rhythm
    "N": Rhythm.NSR,
    "AFIB": Rhythm.AF,
    "AFL": Rhythm.AF,
    "J": Rhythm.OTHER,
}

_ICENTIA11K = {
    # Icentia11k rhythm labels: N (normal sinus), AFIB, AFL.
    "N": Rhythm.NSR,
    "NSR": Rhythm.NSR,
    "AFIB": Rhythm.AF,
    "AFL": Rhythm.AF,
    "Q": Rhythm.ARTIFACT,   # undefined / noisy
    "noise": Rhythm.ARTIFACT,
}

_LTAFDB = {
    "(N": Rhythm.NSR,
    "(AFIB": Rhythm.AF,
    "(AFL": Rhythm.AF,
    "(T": Rhythm.VT,        # ventricular tachy episodes where annotated
    "N": Rhythm.NSR,
    "AFIB": Rhythm.AF,
    "AFL": Rhythm.AF,
}

_SOURCE_MAPS = {
    "mitbih_afdb": _MITBIH_AFDB,
    "icentia11k": _ICENTIA11K,
    "ltafdb": _LTAFDB,
    "synthetic": None,       # synthetic generator emits Rhythm ints directly
}


def map_annotation(source: str, raw_label: str) -> Rhythm:
    """Map a raw dataset annotation string to a unified Rhythm class.

    Unknown labels fall back to ARTIFACT rather than silently becoming NSR,
    so mislabeled/unmapped segments never masquerade as clean negatives.
    """
    table = _SOURCE_MAPS.get(source)
    if table is None:
        raise ValueError(f"Source {source!r} emits Rhythm ints directly.")
    return table.get(raw_label, Rhythm.ARTIFACT)


CLASS_NAMES = [r.name for r in Rhythm]
