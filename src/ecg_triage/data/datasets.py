"""Unified windowed-sample builder across sources.

Every source (Icentia11k, MIT-BIH AFDB, LTAFDB, synthetic) is reduced to the
same schema so cross-dataset train/OOD-test is a one-line config change:

    WindowedDataset:
        X          float32 (n, window_samples)   preprocessed windows
        rhythm     int     (n,)                   fine-grained Rhythm class
        y          int     (n,)                   binary actionable target
        patient_id str     (n,)                   for patient-level splitting
        source     str     (n,)                   provenance

Real PhysioNet reading uses `wfdb`. If the data isn't present on disk and
`use_synthetic_if_missing` is set, we transparently fall back to synthetic data
so the whole pipeline + demo run out of the box.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Config, SignalConfig
from .labels import Rhythm, is_actionable, map_annotation
from .preprocessing import preprocess_record, window_signal
from .synthetic import make_synthetic_dataset


@dataclass
class WindowedDataset:
    X: np.ndarray
    rhythm: np.ndarray
    y: np.ndarray
    patient_id: np.ndarray
    source: np.ndarray

    def __len__(self) -> int:
        return len(self.X)

    def subset(self, idx: np.ndarray) -> "WindowedDataset":
        return WindowedDataset(
            self.X[idx], self.rhythm[idx], self.y[idx],
            self.patient_id[idx], self.source[idx],
        )

    @staticmethod
    def concat(parts: list["WindowedDataset"]) -> "WindowedDataset":
        return WindowedDataset(
            np.concatenate([p.X for p in parts]),
            np.concatenate([p.rhythm for p in parts]),
            np.concatenate([p.y for p in parts]),
            np.concatenate([p.patient_id for p in parts]),
            np.concatenate([p.source for p in parts]),
        )

    def summary(self) -> dict:
        uniq, counts = np.unique(self.rhythm, return_counts=True)
        by_rhythm = {Rhythm(int(u)).name: int(c) for u, c in zip(uniq, counts)}
        return {
            "n_windows": len(self),
            "n_patients": int(len(np.unique(self.patient_id))),
            "actionable_rate": float(np.mean(self.y)),
            "by_rhythm": by_rhythm,
            "sources": sorted(set(self.source.tolist())),
        }


# ---------------------------------------------------------------------------
def _windows_from_segments(signal, fs, seg_labels, seg_len, cfg: SignalConfig):
    """Turn a labeled-segment record into windowed samples.

    A window inherits the label of the segment it overlaps most. Windows that
    straddle a rhythm transition take the majority segment — a deliberate,
    documented simplification for fixed-length windowing.
    """
    clean = preprocess_record(signal, fs, cfg)
    wins = window_signal(clean, cfg)
    if len(wins) == 0:
        return wins, np.empty(0, dtype=int)

    # Map each window centre to a segment index.
    seg_samples = int(seg_len * cfg.target_fs)
    labels = []
    for k in range(len(wins)):
        centre = int((k * cfg.window_stride_seconds + cfg.window_seconds / 2)
                     * cfg.target_fs)
        seg_idx = min(centre // max(seg_samples, 1), len(seg_labels) - 1)
        labels.append(int(seg_labels[seg_idx]))
    return wins, np.asarray(labels, dtype=int)


def _build_from_iterable(records, source_name, cfg: Config) -> WindowedDataset:
    X, rhythm, pid, src = [], [], [], []
    for (patient_id, signal, fs, seg_labels, seg_len) in records:
        wins, labels = _windows_from_segments(signal, fs, seg_labels, seg_len, cfg.signal)
        if len(wins) == 0:
            continue
        X.append(wins)
        rhythm.append(labels)
        pid.append(np.array([patient_id] * len(wins)))
        src.append(np.array([source_name] * len(wins)))
    if not X:
        return WindowedDataset(*(np.empty(0) for _ in range(5)))
    X = np.concatenate(X)
    rhythm = np.concatenate(rhythm)
    y = np.array([is_actionable(r) for r in rhythm], dtype=int)
    return WindowedDataset(X, rhythm, y,
                           np.concatenate(pid), np.concatenate(src))


# ---- Real PhysioNet readers (used when data is on disk) --------------------
def _read_wfdb_source(source: str, cfg: Config):
    """Yield records from a wfdb-format PhysioNet database on disk.

    Expects data under `<data.root>/<source>/` containing wfdb records with
    rhythm annotations (`.atr` / `.ecg` depending on the database). Yields the
    same (patient_id, signal, fs, seg_labels, seg_len) tuples as synthetic.
    """
    import wfdb  # imported lazily; only needed for real data

    root = Path(cfg.data.root) / source
    records_file = root / "RECORDS"
    if records_file.exists():
        record_ids = records_file.read_text().split()
    else:
        record_ids = sorted({p.stem for p in root.glob("*.hea")})

    if cfg.data.max_records_per_source:
        record_ids = record_ids[: cfg.data.max_records_per_source]

    seg_len = 10.0  # segment granularity for rhythm labels
    for rid in record_ids:
        rec_path = str(root / rid)
        rec = wfdb.rdrecord(rec_path)
        fs = int(rec.fs)
        signal = rec.p_signal[:, 0].astype(np.float32)  # single lead
        try:
            ann = wfdb.rdann(rec_path, "atr")
        except Exception:
            continue
        # Convert rhythm annotations (aux_note) into per-segment labels.
        seg_labels = _annotations_to_segments(
            ann, len(signal), fs, seg_len, source
        )
        yield (f"{source}_{rid}", signal, fs, seg_labels, seg_len)


def _annotations_to_segments(ann, n_samples, fs, seg_len, source):
    """Expand sparse rhythm annotations to a dense per-segment label array."""
    seg_samples = int(seg_len * fs)
    n_segs = max(1, n_samples // seg_samples)
    labels = np.full(n_segs, int(Rhythm.NSR), dtype=int)

    # aux_note holds rhythm strings like '(AFIB'; sample holds their onset.
    notes = [(s, a.strip()) for s, a in zip(ann.sample, ann.aux_note) if a.strip()]
    current = Rhythm.NSR
    note_ptr = 0
    for seg in range(n_segs):
        seg_start = seg * seg_samples
        while note_ptr < len(notes) and notes[note_ptr][0] <= seg_start:
            current = map_annotation(source, notes[note_ptr][1])
            note_ptr += 1
        labels[seg] = int(current)
    return labels


def _source_available(source: str, cfg: Config) -> bool:
    root = Path(cfg.data.root) / source
    return root.exists() and (
        any(root.glob("*.hea")) or (root / "RECORDS").exists()
    )


def load_source(source: str, cfg: Config) -> WindowedDataset:
    """Load one source as a WindowedDataset, falling back to synthetic."""
    if source == "synthetic" or (
        not _source_available(source, cfg) and cfg.data.use_synthetic_if_missing
    ):
        n = cfg.data.synthetic_patients
        # Salt the seed and patient-id namespace by source so a synthetic
        # train-fallback and a synthetic OOD-fallback are genuinely disjoint
        # (no shared patient ids, no identical distributions).
        import zlib
        salt = zlib.crc32(source.encode()) % 9973
        recs = make_synthetic_dataset(n, cfg.signal.target_fs, seed=cfg.data.seed + salt)
        recs = ((f"{source}__{pid}", sig, fs, labels, seg_len)
                for (pid, sig, fs, labels, seg_len) in recs)
        ds = _build_from_iterable(recs, f"synthetic:{source}", cfg)
        return ds

    recs = _read_wfdb_source(source, cfg)
    ds = _build_from_iterable(recs, source, cfg)
    return ds


def load_train_and_ood(cfg: Config) -> tuple[WindowedDataset, WindowedDataset]:
    """Build the combined training pool and the OOD test pool per config."""
    train_parts = [load_source(s, cfg) for s in cfg.data.train_sources]
    train = WindowedDataset.concat([p for p in train_parts if len(p) > 0])

    # Cap patients for a laptop-friendly weekend run.
    if cfg.data.max_train_patients:
        keep = np.unique(train.patient_id)[: cfg.data.max_train_patients]
        mask = np.isin(train.patient_id, keep)
        train = train.subset(np.where(mask)[0])

    ood_parts = [load_source(s, cfg) for s in cfg.data.ood_test_sources]
    ood = WindowedDataset.concat([p for p in ood_parts if len(p) > 0])
    return train, ood
