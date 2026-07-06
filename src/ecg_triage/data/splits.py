"""Patient-level splitting.

The single most common way ECG papers inflate their numbers is by letting
windows from the same patient land in both train and test. Here every split is
made over *patient ids*, never windows, so the reported OOD numbers reflect
generalization to unseen patients — which is what deployment actually requires.
"""
from __future__ import annotations

import numpy as np

from .datasets import WindowedDataset


def patient_level_split(
    ds: WindowedDataset,
    val_fraction: float,
    seed: int = 1337,
) -> tuple[WindowedDataset, WindowedDataset]:
    """Split a dataset into (train, val) with disjoint patients.

    Stratifies the *patient* assignment by whether a patient has any actionable
    windows, so both splits contain positives even under heavy imbalance.
    """
    rng = np.random.default_rng(seed)
    patients = np.unique(ds.patient_id)

    # Label each patient positive if they have >=1 actionable window.
    has_pos = {
        p: bool(ds.y[ds.patient_id == p].max()) for p in patients
    }
    pos_patients = np.array([p for p in patients if has_pos[p]])
    neg_patients = np.array([p for p in patients if not has_pos[p]])

    def take_val(arr):
        arr = arr.copy()
        rng.shuffle(arr)
        k = max(1, int(round(len(arr) * val_fraction))) if len(arr) else 0
        return set(arr[:k].tolist())

    val_ids = take_val(pos_patients) | take_val(neg_patients)

    val_mask = np.isin(ds.patient_id, list(val_ids))
    train = ds.subset(np.where(~val_mask)[0])
    val = ds.subset(np.where(val_mask)[0])
    return train, val


def assert_no_patient_leakage(a: WindowedDataset, b: WindowedDataset) -> None:
    overlap = set(np.unique(a.patient_id)) & set(np.unique(b.patient_id))
    if overlap:
        raise AssertionError(
            f"Patient leakage across splits: {sorted(overlap)[:5]}..."
        )
