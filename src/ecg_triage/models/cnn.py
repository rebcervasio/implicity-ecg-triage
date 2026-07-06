"""1-D ResNet for raw single-lead ECG — the Stage-1 detector backbone.

A compact residual CNN operating directly on the waveform (no handcrafted
features, no explicit R-peak detection). This is the standard, strong baseline
architecture for ECG arrhythmia detection and is intentionally kept small so a
full run fits in a weekend on CPU/one GPU.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, dropout: float = 0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=7, stride=stride,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=7, stride=1,
                               padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU(inplace=True)
        self.down = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x):
        identity = self.down(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class ResNet1D(nn.Module):
    """Waveform -> logit. Returns a single actionable-arrhythmia logit."""

    def __init__(self, base_channels: int = 32, n_blocks: int = 4,
                 dropout: float = 0.2, n_classes: int = 1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        blocks = []
        ch = base_channels
        for i in range(n_blocks):
            out_ch = ch * 2 if i > 0 else ch
            blocks.append(ResidualBlock1D(ch, out_ch, stride=2, dropout=dropout))
            ch = out_ch
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(ch, n_classes)
        self.embed_dim = ch

    def features(self, x):
        # x: (B, L) -> (B, 1, L)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.stem(x)
        x = self.blocks(x)
        return self.pool(x).squeeze(-1)  # (B, ch)

    def forward(self, x):
        z = self.features(x)
        return self.head(z).squeeze(-1)  # (B,) logits
