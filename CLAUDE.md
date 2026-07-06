# CLAUDE.md

Context for Claude Code when working in this repo.

## What this is
A two-stage single-lead ECG **alert-triage** pipeline framed as a false-alarm
reduction problem: a high-sensitivity Stage-1 detector that deliberately
over-flags, followed by a Stage-2 CNN+Transformer that suppresses non-actionable
alerts (noise/artifact/borderline ectopy) **without lowering sensitivity**. The
headline metric is *false-positive reduction at a fixed target sensitivity
(~99%)*, evaluated on an out-of-distribution (different dataset) test set.

This mirrors the design intent of Implicity's FDA-cleared ILR ECG Analyzer.

## Layout
- `src/ecg_triage/config.py` — typed, YAML-backed config (single source of truth).
- `src/ecg_triage/data/` — dataset loaders, preprocessing, labels, patient-level splits, synthetic fallback.
- `src/ecg_triage/features/` — classical HRV/morphology features for the GBM baseline.
- `src/ecg_triage/models/` — ResNet1D (stage 1), CNN+Transformer (stage 2), GBM baseline. Torch imports are lazy.
- `src/ecg_triage/pipeline/two_stage.py` — orchestration + combined scoring + save/load.
- `src/ecg_triage/evaluation/` — metrics (headline `fp_reduction_at_sensitivity`), calibration, bootstrap CIs.
- `scripts/` — `01_download_data.py`, `02_run_experiment.py`.
- `app/streamlit_app.py` — interactive demo.
- `tests/` — fast smoke tests (run without torch).

## Conventions / invariants (do not break)
- **Never split by window; always split by `patient_id`.** Use `patient_level_split`
  and assert with `assert_no_patient_leakage`. Patient leakage silently inflates metrics.
- Windows are `window_seconds * target_fs` samples; all sources are resampled to
  `signal.target_fs` before windowing so cross-dataset training is valid.
- Unknown source annotations map to `ARTIFACT`, never silently to `NSR`.
- The positive (actionable) class = AF family + VT; negatives include artifact/noise.
- Synthetic data is a smoke/demo fallback only — real numbers come from PhysioNet.
- Keep torch imports lazy in `models/` so the classical path + tests run torch-free.

## Common commands
```bash
pip install -e ".[deep,data,app,dev]"     # editable install
pytest -q                                  # tests (torch-free spine)
python scripts/02_run_experiment.py --quick   # fast synthetic run
python scripts/01_download_data.py --source mitbih_afdb   # small real dataset
streamlit run app/streamlit_app.py         # demo
```

## Good next tasks
- Add real Icentia11k subset loading + a config that trains on it.
- Add saliency/attention visualization for the Stage-2 decisions.
- Add a `StratifiedGroupKFold` cross-validated version of the headline metric.
