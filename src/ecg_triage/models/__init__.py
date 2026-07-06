"""Model builders.

Deep models (ResNet1D, CNNTransformer) import torch, so they are imported
lazily inside the builders. The classical GBM baseline (sklearn only) is
importable without torch installed, keeping the non-deep path dependency-light.
"""
from .baseline import GBMBaseline


def build_detector(cfg):
    """Build the Stage-1 detector from DetectorConfig."""
    if cfg.kind == "resnet1d":
        from .cnn import ResNet1D
        return ResNet1D(base_channels=cfg.base_channels, n_blocks=cfg.n_blocks,
                        dropout=cfg.dropout, n_classes=1)
    raise ValueError(f"Unknown detector kind: {cfg.kind}")


def build_fp_reducer(cfg):
    """Build the Stage-2 FP-reducer from FPReducerConfig."""
    if cfg.kind == "cnn_transformer":
        from .transformer import CNNTransformer
        return CNNTransformer(base_channels=cfg.base_channels,
                              n_cnn_blocks=cfg.n_cnn_blocks, d_model=cfg.d_model,
                              n_heads=cfg.n_heads, n_layers=cfg.n_transformer_layers,
                              dropout=cfg.dropout, n_classes=1)
    if cfg.kind == "resnet1d":
        from .cnn import ResNet1D
        return ResNet1D(base_channels=cfg.base_channels, n_blocks=3,
                        dropout=cfg.dropout, n_classes=1)
    raise ValueError(f"Unknown fp_reducer kind: {cfg.kind}")


def __getattr__(name):
    # Lazy attribute access for the torch models (PEP 562).
    if name == "ResNet1D":
        from .cnn import ResNet1D
        return ResNet1D
    if name == "CNNTransformer":
        from .transformer import CNNTransformer
        return CNNTransformer
    raise AttributeError(name)


__all__ = ["GBMBaseline", "build_detector", "build_fp_reducer",
           "ResNet1D", "CNNTransformer"]
