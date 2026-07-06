"""Interactive demo for the two-stage ECG alert-triage pipeline.

Run:
    streamlit run app/streamlit_app.py

Works out of the box on synthetic ECG (no download, no trained model needed:
it will train a tiny pipeline on first launch if no artifacts are found). Point
it at a real trained model in `artifacts/model` to demo real results.

The demo shows, for a chosen ECG strip, exactly how the two stages decide:
Stage-1 (device-like) score and alert -> Stage-2 keep-probability -> final
alert, making the false-positive-reduction story tangible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Make `src/` importable when run via `streamlit run`.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from ecg_triage.config import Config  # noqa: E402
from ecg_triage.data import load_train_and_ood, Rhythm  # noqa: E402
from ecg_triage.pipeline import TwoStagePipeline  # noqa: E402


st.set_page_config(page_title="ECG Alert Triage — Implicity-style demo", layout="wide")


@st.cache_resource(show_spinner="Preparing pipeline…")
def get_pipeline_and_data():
    cfg = Config.from_yaml(str(ROOT / "configs" / "default.yaml"))
    # Keep the on-the-fly demo model tiny so first launch is fast.
    cfg.detector.epochs = 3
    cfg.fp_reducer.epochs = 3
    cfg.data.synthetic_patients = 120
    cfg.data.max_train_patients = 120

    train, ood = load_train_and_ood(cfg)
    pipe = TwoStagePipeline(cfg)
    model_dir = Path(cfg.artifacts_dir) / "model"
    if (model_dir / "detector.pt").exists():
        pipe.load(model_dir)
    else:
        pipe.fit(train, verbose=False)
    return cfg, pipe, ood


def plot_strip(sig, fs, title):
    t = np.arange(len(sig)) / fs
    fig, ax = plt.subplots(figsize=(10, 2.4))
    ax.plot(t, sig, lw=0.8)
    ax.set(xlabel="time (s)", title=title)
    ax.grid(alpha=0.3)
    return fig


st.title("🫀 ECG Alert Triage")
st.caption(
    "Two-stage single-lead ECG pipeline: a high-sensitivity detector that "
    "over-flags, followed by an AI false-positive reducer — reproducing the "
    "'cut false alarms while holding ~99% sensitivity' framing of Implicity's "
    "ILR ECG Analyzer, on public/synthetic data."
)

cfg, pipe, ood = get_pipeline_and_data()

with st.sidebar:
    st.header("Pick an ECG strip")
    rhythm_names = {int(r): r.name for r in Rhythm}
    present = sorted(set(ood.rhythm.tolist()))
    choice = st.selectbox(
        "True rhythm",
        options=present,
        format_func=lambda r: rhythm_names[int(r)],
    )
    idxs = np.where(ood.rhythm == choice)[0]
    k = st.slider("Strip index", 0, max(len(idxs) - 1, 0), 0)
    sample_idx = int(idxs[k]) if len(idxs) else 0
    st.metric("Windows of this rhythm", len(idxs))

sig = ood.X[sample_idx]
fs = cfg.signal.target_fs
true_rhythm = Rhythm(int(ood.rhythm[sample_idx])).name
actionable = bool(ood.y[sample_idx])

col1, col2 = st.columns([3, 2])
with col1:
    st.pyplot(plot_strip(sig, fs, f"Selected strip — true rhythm: {true_rhythm}"))

with col2:
    trace = pipe.explain(sig)
    st.subheader("Decision trace")
    st.write(f"**True label:** {'ACTIONABLE' if actionable else 'non-actionable'} ({true_rhythm})")
    st.progress(min(trace["stage1_score"], 1.0),
                text=f"Stage-1 score: {trace['stage1_score']:.3f} "
                     f"(threshold {trace['stage1_threshold']:.3f})")
    st.write("➡️ **Stage-1 flag:** " + ("🚨 ALERT" if trace["stage1_flagged"] else "✅ no alert"))
    if trace["stage2_keep_prob"] is not None:
        st.progress(min(trace["stage2_keep_prob"], 1.0),
                    text=f"Stage-2 keep-probability: {trace['stage2_keep_prob']:.3f}")
        st.write("➡️ **Stage-2 verdict:** "
                 + ("kept as alert" if trace["final_alert"] else "🔇 suppressed (false alarm removed)"))
    final = trace["final_alert"]
    correct = (final == actionable)
    st.markdown(
        f"### Final: {'🚨 ALERT' if final else '✅ NO ALERT'} "
        f"{'✔️ correct' if correct else '❌ mismatch'}"
    )

st.divider()
st.subheader("Why two stages?")
st.markdown(
    "- **Stage 1** is tuned for very high sensitivity, so it rarely misses a "
    "true arrhythmia — but it fires on a lot of noise and artifact too.\n"
    "- **Stage 2** only reviews Stage-1 alerts and learns to drop the "
    "non-actionable ones, cutting the false-alarm burden that drives clinician "
    "alert fatigue — without lowering sensitivity.\n"
    "- Run `python scripts/02_run_experiment.py` to compute the headline "
    "false-positive-reduction number at fixed sensitivity on the OOD test set."
)
