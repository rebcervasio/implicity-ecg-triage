"""Typed, YAML-backed configuration for the ECG triage pipeline.

A single source of truth for every hyperparameter so that experiments are
reproducible from a config file rather than scattered magic numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SignalConfig:
    target_fs: int = 250            # Hz. Icentia11k & MIT-BIH AFDB are natively 250 Hz.
    window_seconds: float = 30.0    # AF is a rhythm; 30 s strips match ILR episode snippets.
    window_stride_seconds: float = 30.0
    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 40.0
    filter_order: int = 4
    normalize: str = "zscore"       # {"zscore", "minmax", "none"}
    clip_sigma: float = 6.0         # clip after z-scoring to tame artifact spikes

    @property
    def window_samples(self) -> int:
        return int(round(self.window_seconds * self.target_fs))


@dataclass
class DataConfig:
    root: str = "data"
    # Which sources to use for train vs. out-of-distribution test.
    train_sources: list[str] = field(default_factory=lambda: ["icentia11k"])
    ood_test_sources: list[str] = field(default_factory=lambda: ["mitbih_afdb"])
    # For a weekend run, cap patients/records so it fits on a laptop.
    max_train_patients: int | None = 200
    max_records_per_source: int | None = None
    use_synthetic_if_missing: bool = True   # demo works before any download
    synthetic_patients: int = 120
    val_fraction: float = 0.2               # patient-level, carved out of train sources
    seed: int = 1337


@dataclass
class DetectorConfig:
    """Stage 1 — deliberately high-sensitivity 'device-like' screen."""
    kind: str = "resnet1d"          # {"resnet1d"}
    base_channels: int = 32
    n_blocks: int = 4
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 15
    batch_size: int = 128
    # Target operating sensitivity for actionable arrhythmia (miss almost nothing).
    target_sensitivity: float = 0.99


@dataclass
class FPReducerConfig:
    """Stage 2 — AI triage that suppresses non-actionable alerts."""
    kind: str = "cnn_transformer"   # {"cnn_transformer", "resnet1d"}
    base_channels: int = 32
    n_cnn_blocks: int = 3
    d_model: int = 128
    n_heads: int = 4
    n_transformer_layers: int = 2
    dropout: float = 0.2
    lr: float = 5e-4
    weight_decay: float = 1e-4
    epochs: int = 20
    batch_size: int = 128


@dataclass
class BaselineConfig:
    """Classical HRV/morphology features + gradient boosting reference."""
    kind: str = "hist_gbm"
    max_iter: int = 300
    learning_rate: float = 0.05
    max_depth: int | None = 6


@dataclass
class EvalConfig:
    target_sensitivity: float = 0.99
    n_bootstrap: int = 1000
    bootstrap_ci: float = 0.95


@dataclass
class Config:
    signal: SignalConfig = field(default_factory=SignalConfig)
    data: DataConfig = field(default_factory=DataConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    fp_reducer: FPReducerConfig = field(default_factory=FPReducerConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    device: str = "auto"            # {"auto", "cpu", "cuda"}
    artifacts_dir: str = "artifacts"

    # ---- (de)serialization helpers -------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        def sub(key, klass):
            return klass(**(raw.get(key) or {}))

        return cls(
            signal=sub("signal", SignalConfig),
            data=sub("data", DataConfig),
            detector=sub("detector", DetectorConfig),
            fp_reducer=sub("fp_reducer", FPReducerConfig),
            baseline=sub("baseline", BaselineConfig),
            eval=sub("eval", EvalConfig),
            device=raw.get("device", "auto"),
            artifacts_dir=raw.get("artifacts_dir", "artifacts"),
        )

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
