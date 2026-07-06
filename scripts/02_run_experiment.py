#!/usr/bin/env python3
"""End-to-end experiment: build data, train the two-stage pipeline, evaluate on
the OOD test set, and write a metrics report + plots to the artifacts dir.

Usage:
    python scripts/02_run_experiment.py --config configs/default.yaml
    python scripts/02_run_experiment.py --config configs/default.yaml --quick

`--quick` shrinks epochs/patients for a fast synthetic smoke run.
"""
import argparse
from pathlib import Path

import numpy as np

from ecg_triage.config import Config
from ecg_triage.utils.seed import seed_everything
from ecg_triage.utils.io import save_json, ensure_dir
from ecg_triage.data import load_train_and_ood, assert_no_patient_leakage
from ecg_triage.pipeline import TwoStagePipeline
from ecg_triage.evaluation import (
    fp_reduction_at_sensitivity, ranking_metrics, bootstrap_ci,
    expected_calibration_error,
)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s) if len(np.unique(y)) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.quick:
        cfg.detector.epochs = 2
        cfg.fp_reducer.epochs = 2
        cfg.data.synthetic_patients = 80
        cfg.data.max_train_patients = 80
        cfg.eval.n_bootstrap = 100
    seed_everything(cfg.data.seed)

    out = ensure_dir(cfg.artifacts_dir)

    print("== Building datasets ==")
    train, ood = load_train_and_ood(cfg)
    assert_no_patient_leakage(train, ood)  # train vs OOD must be disjoint patients
    print("train:", train.summary())
    print("ood  :", ood.summary())

    print("\n== Training two-stage pipeline ==")
    pipe = TwoStagePipeline(cfg).fit(train)
    pipe.save(Path(out) / "model")

    print("\n== Evaluating on OOD test set ==")
    s1 = pipe.stage1_scores(ood.X)
    s2s = pipe.two_stage_scores(ood.X)
    base = pipe.baseline_scores(ood.X)

    headline = fp_reduction_at_sensitivity(
        ood.y, s1, s2s, target_sensitivity=cfg.eval.target_sensitivity
    )
    report = {
        "config": args.config,
        "data": {"train": train.summary(), "ood": ood.summary()},
        "headline_fp_reduction": headline,
        "ranking": {
            "stage1": ranking_metrics(ood.y, s1),
            "two_stage": ranking_metrics(ood.y, s2s),
            "baseline_gbm": ranking_metrics(ood.y, base),
        },
        "calibration_stage1": expected_calibration_error(ood.y, s1),
        "roc_auc_ci": {
            "stage1": bootstrap_ci(auc, ood.y, s1, n_boot=cfg.eval.n_bootstrap),
            "two_stage": bootstrap_ci(auc, ood.y, s2s, n_boot=cfg.eval.n_bootstrap),
        },
    }
    save_json(report, Path(out) / "report.json")

    print("\n================= HEADLINE =================")
    print(f"Target sensitivity: {headline['target_sensitivity']:.2f}")
    print(f"Stage-1 false positives:  {headline['stage1']['fp_count']}")
    print(f"Two-stage false positives: {headline['two_stage']['fp_count']}")
    print(f"FALSE-POSITIVE REDUCTION: {headline['fp_reduction_pct']:.1f}%")
    print(f"(sensitivity held at {headline['achieved_sensitivity_two_stage']:.3f})")
    print("===========================================")
    print(f"\nFull report -> {Path(out) / 'report.json'}")

    _plots(ood.y, s1, s2s, base, out)


def _plots(y, s1, s2s, base, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import precision_recall_curve, roc_curve
    except Exception:
        print("matplotlib not available; skipping plots.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, s in [("Stage-1 detector", s1), ("Two-stage", s2s), ("GBM baseline", base)]:
        if len(np.unique(y)) < 2:
            continue
        p, r, _ = precision_recall_curve(y, s)
        axes[0].plot(r, p, label=name)
        fpr, tpr, _ = roc_curve(y, s)
        axes[1].plot(fpr, tpr, label=name)
    axes[0].set(title="Precision-Recall (OOD)", xlabel="Recall", ylabel="Precision")
    axes[1].set(title="ROC (OOD)", xlabel="FPR", ylabel="TPR")
    for ax in axes:
        ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out) / "curves.png", dpi=130)
    print(f"Plots -> {Path(out) / 'curves.png'}")


if __name__ == "__main__":
    main()
