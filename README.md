# ECG Alert Triage — reducing false alarms at fixed sensitivity

A two-stage deep-learning pipeline for **single-lead long-term ECG** that cuts
false-positive arrhythmia alerts while holding sensitivity for actionable
arrhythmias at ~99%. It's a compact, reproducible case study built around the
problem Implicity's FDA-cleared **ILR ECG Analyzer** was designed to solve:
implantable/ambulatory monitors generate huge volumes of events, most of them
non-actionable, and clinician time is wasted reviewing false alarms.

> Design target, mirroring Implicity's published result on Medtronic ILRs:
> **large reduction in false positives at ~99% sensitivity.** This repo
> reproduces that *framing* — false-alarm reduction as an operating-point
> problem — end to end on public/synthetic data.

---

## Why this design

A single classifier optimized for accuracy is the wrong tool: in cardiology a
missed ventricular tachycardia or AF episode is far costlier than an extra
review, so the system must run at very high sensitivity — where a naive detector
drowns clinicians in false alarms. So the pipeline is split:

| Stage | Model | Role |
|------|-------|------|
| **1 — Detector** | 1-D ResNet on the raw waveform | Deliberately high-sensitivity "device-like" screen. Catches nearly every true event, over-flags noise/artifact. |
| **2 — FP-reducer** | CNN + Transformer encoder | Re-examines *only* Stage-1 alerts and suppresses the non-actionable ones, using long-range rhythm context. Preserves sensitivity. |

A window survives as an alert only if it passes Stage 1 **and** Stage 2, so both
systems can be pinned to the same target sensitivity and compared on false
positives. A classical **HRV + gradient-boosting** model is included as an
honest reference.

## What it demonstrates (for reviewers)

- **Statistics done right:** strictly **patient-level** train/val/OOD splits (no
  window leakage), severe class imbalance handled explicitly, operating-point
  selection at fixed sensitivity, **calibration** (ECE + temperature scaling),
  and **bootstrap confidence intervals** on every headline number.
- **Data treatment:** band-pass filtering (baseline-wander + HF-noise removal),
  cross-dataset resampling to a common rate, fixed-length windowing, per-window
  normalization + artifact clipping, and label harmonization across datasets.
- **Deep learning:** raw-waveform 1-D ResNet and a CNN+Transformer, trained with
  imbalance-aware loss and early stopping on val PR-AUC.
- **Generalization:** trained on one source, evaluated **out-of-distribution** on
  another — the property deployment actually requires.
- **Engineering:** config-driven, tested, `pip install -e .`, a Streamlit demo,
  and a synthetic fallback so everything runs before any data is downloaded.

## Data

Public PhysioNet databases (single-lead / long-term ECG with rhythm labels):

- **Icentia11k** — continuous single-lead ECG from 11,000 ambulatory patients
  (patch-recorded, ILR-like, noisy) with rhythm labels. Main training source.
- **MIT-BIH Atrial Fibrillation Database (AFDB)** — long-term AF recordings.
  Held-out **OOD** test set.
- **Long-Term AF Database (LTAFDB)** — optional additional source.

If none are downloaded, a **synthetic ECG generator** stands in so the pipeline
and demo run immediately. Real results come from the datasets above.

## Quickstart

```bash
# 1. Install (editable, with deep + data + app extras)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[deep,data,app,dev]"

# 2. (optional) Grab a small REAL dataset — MIT-BIH AFDB is tiny
python scripts/01_download_data.py --source mitbih_afdb

# 3. Fast synthetic smoke run of the whole pipeline
python scripts/02_run_experiment.py --quick

# 4. Full run (uses real data if present in ./data, else synthetic)
python scripts/02_run_experiment.py --config configs/default.yaml

# 5. Interactive demo
streamlit run app/streamlit_app.py

# tests
pytest -q
```

The experiment writes `artifacts/report.json` (headline FP-reduction, ranking
metrics, calibration, CIs) and `artifacts/curves.png` (PR + ROC on OOD).

## Configuration

Everything is in `configs/default.yaml` — signal params, which sources are
train vs OOD, model sizes, epochs, and the target sensitivity. Swap
`train_sources` / `ood_test_sources` to change the generalization test.

## Repo layout

```
src/ecg_triage/
  config.py            typed YAML config
  data/                loaders, preprocessing, labels, patient-level splits, synthetic
  features/            classical HRV/morphology features (GBM baseline)
  models/              ResNet1D, CNN+Transformer, GBM (lazy torch imports)
  pipeline/            two-stage orchestration + combined scoring
  evaluation/          FP@sensitivity, calibration, bootstrap CIs
scripts/               download + run-experiment
app/                   Streamlit demo
tests/                 fast smoke tests (torch-free)
```

## Caveats (stated honestly)

- Synthetic data is for wiring/demo only; don't read scientific meaning into
  synthetic numbers.
- Fixed-length windows inherit the majority overlapping rhythm label — a
  documented simplification vs. beat-level segmentation.
- VT is sparse in the public AF databases; the schema supports it but reported
  VT numbers depend on the sources you load.
- This is a research/portfolio artifact, **not** a medical device and not for
  clinical use.

## License

MIT (see `LICENSE`).
