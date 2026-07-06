"""The two-stage alert-triage pipeline — the core of the Implicity-style design.

Stage 1 (detector): a high-sensitivity 'device-like' screen. Tuned to catch
    essentially every actionable arrhythmia, which necessarily over-flags and
    produces many false-positive alerts (this is the raw-monitor behavior).

Stage 2 (FP-reducer): a stronger CNN+Transformer that only re-examines Stage-1
    alerts and suppresses the non-actionable ones (noise, artifact, borderline
    ectopy) while preserving true events.

Combined score: for a window to remain an alert it must pass Stage 1 AND be
    kept by Stage 2, so we combine as the product of the two keep-probabilities.
    Windows Stage 1 never flags get a combined score of 0. This lets us pin the
    two-stage system to the same target sensitivity and compare false positives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import Config
from ..data.datasets import WindowedDataset
from ..data.splits import patient_level_split, assert_no_patient_leakage
from ..models import build_detector, build_fp_reducer, GBMBaseline
from ..training.trainer import train_binary, predict_scores, predict_logits
from ..evaluation.metrics import threshold_for_sensitivity
from ..evaluation.calibration import temperature_scale


@dataclass
class TwoStageArtifacts:
    detector: object = None
    fp_reducer: object = None
    baseline: object = None
    stage1_threshold: float = 0.5
    stage1_temperature: float = 1.0
    stage2_temperature: float = 1.0
    history: dict = field(default_factory=dict)


class TwoStagePipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = cfg.resolve_device()
        self.art = TwoStageArtifacts()

    # ---- training -------------------------------------------------------
    def fit(self, train: WindowedDataset, verbose: bool = True) -> "TwoStagePipeline":
        cfg = self.cfg
        tr, val = patient_level_split(train, cfg.data.val_fraction, cfg.data.seed)
        assert_no_patient_leakage(tr, val)
        if verbose:
            print(f"[fit] train windows={len(tr)}  val windows={len(val)}")
            print(f"[fit] train actionable rate={tr.y.mean():.4f}")

        # --- Stage 1: high-sensitivity detector on all windows -----------
        detector = build_detector(cfg.detector)
        res1 = train_binary(
            detector, tr.X, tr.y, val.X, val.y,
            epochs=cfg.detector.epochs, lr=cfg.detector.lr,
            weight_decay=cfg.detector.weight_decay,
            batch_size=cfg.detector.batch_size, device=self.device,
        )
        self.art.detector = detector
        self.art.stage1_temperature = temperature_scale(res1.val_logits, res1.val_y)
        # Threshold pinned to target sensitivity on the validation set.
        self.art.stage1_threshold = threshold_for_sensitivity(
            res1.val_y, res1.val_scores, cfg.detector.target_sensitivity
        )
        if verbose:
            print(f"[stage1] threshold@sens={cfg.detector.target_sensitivity}: "
                  f"{self.art.stage1_threshold:.4f}  T={self.art.stage1_temperature:.3f}")

        # --- Stage 2: FP-reducer trained on Stage-1 alerts ---------------
        s1_tr = predict_scores(detector, tr.X, self.device)
        alert_mask = s1_tr >= self.art.stage1_threshold
        if verbose:
            print(f"[stage2] stage-1 alerts in train: {alert_mask.sum()} "
                  f"({alert_mask.mean():.2%} of windows)")

        # Train Stage 2 on the alerted subset to discriminate true vs false.
        Xa, ya = tr.X[alert_mask], tr.y[alert_mask]
        # Patient-level val subset for stage 2, reusing the same val patients.
        s1_val = predict_scores(detector, val.X, self.device)
        val_alert = s1_val >= self.art.stage1_threshold
        Xva, yva = val.X[val_alert], val.y[val_alert]

        if len(np.unique(ya)) < 2 or len(Xva) == 0:
            # Degenerate (e.g. tiny synthetic run): skip stage 2 gracefully.
            if verbose:
                print("[stage2] insufficient alert diversity; skipping FP-reducer.")
            self.art.fp_reducer = None
        else:
            fp_reducer = build_fp_reducer(cfg.fp_reducer)
            res2 = train_binary(
                fp_reducer, Xa, ya, Xva, yva,
                epochs=cfg.fp_reducer.epochs, lr=cfg.fp_reducer.lr,
                weight_decay=cfg.fp_reducer.weight_decay,
                batch_size=cfg.fp_reducer.batch_size, device=self.device,
            )
            self.art.fp_reducer = fp_reducer
            self.art.stage2_temperature = temperature_scale(res2.val_logits, res2.val_y)
            if verbose:
                print(f"[stage2] T={self.art.stage2_temperature:.3f}")

        # --- Classical baseline for reference ----------------------------
        baseline = GBMBaseline(cfg.baseline, cfg.signal.target_fs).fit(tr.X, tr.y)
        self.art.baseline = baseline

        self.art.history = {"stage1": res1.history}
        return self

    # ---- inference ------------------------------------------------------
    def stage1_scores(self, X: np.ndarray) -> np.ndarray:
        return predict_scores(self.art.detector, X, self.device)

    def two_stage_scores(self, X: np.ndarray) -> np.ndarray:
        """Combined keep-probability = P(stage1) * P(stage2 keep).

        Windows below the Stage-1 alert threshold are hard-zeroed: Stage 2 never
        sees them, so they cannot become alerts.
        """
        s1 = self.stage1_scores(X)
        combined = s1.copy()
        if self.art.fp_reducer is not None:
            s2 = predict_scores(self.art.fp_reducer, X, self.device)
            combined = s1 * s2
        # Hard gate: only Stage-1 alerts can survive.
        combined = np.where(s1 >= self.art.stage1_threshold, combined, 0.0)
        return combined

    def baseline_scores(self, X: np.ndarray) -> np.ndarray:
        return self.art.baseline.predict_proba(X)

    def explain(self, x: np.ndarray) -> dict:
        """Per-window decision trace for the demo / interpretability."""
        X = x[None, :] if x.ndim == 1 else x
        s1 = float(self.stage1_scores(X)[0])
        flagged = s1 >= self.art.stage1_threshold
        s2 = (float(predict_scores(self.art.fp_reducer, X, self.device)[0])
              if (flagged and self.art.fp_reducer is not None) else None)
        combined = float(self.two_stage_scores(X)[0])
        return {
            "stage1_score": s1,
            "stage1_threshold": self.art.stage1_threshold,
            "stage1_flagged": bool(flagged),
            "stage2_keep_prob": s2,
            "combined_score": combined,
            "final_alert": bool(combined >= self.art.stage1_threshold) if s2 is not None else bool(flagged),
        }

    # ---- persistence ----------------------------------------------------
    def save(self, path: str | Path) -> None:
        import torch
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.art.detector.state_dict(), path / "detector.pt")
        if self.art.fp_reducer is not None:
            torch.save(self.art.fp_reducer.state_dict(), path / "fp_reducer.pt")
        import pickle
        with open(path / "meta.pkl", "wb") as f:
            pickle.dump({
                "stage1_threshold": self.art.stage1_threshold,
                "stage1_temperature": self.art.stage1_temperature,
                "stage2_temperature": self.art.stage2_temperature,
                "has_fp_reducer": self.art.fp_reducer is not None,
                "baseline": self.art.baseline,
            }, f)

    def load(self, path: str | Path) -> "TwoStagePipeline":
        import torch, pickle
        path = Path(path)
        self.art.detector = build_detector(self.cfg.detector)
        self.art.detector.load_state_dict(torch.load(path / "detector.pt", map_location=self.device))
        with open(path / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
        self.art.stage1_threshold = meta["stage1_threshold"]
        self.art.stage1_temperature = meta["stage1_temperature"]
        self.art.stage2_temperature = meta["stage2_temperature"]
        self.art.baseline = meta["baseline"]
        if meta["has_fp_reducer"]:
            self.art.fp_reducer = build_fp_reducer(self.cfg.fp_reducer)
            self.art.fp_reducer.load_state_dict(torch.load(path / "fp_reducer.pt", map_location=self.device))
        return self
