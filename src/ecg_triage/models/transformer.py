"""CNN + Transformer encoder — the Stage-2 false-positive reducer.

Stage 2 only sees windows Stage 1 already flagged, so it can afford a stronger
model that captures long-range rhythm context: a CNN front end tokenizes the
waveform into a short sequence, then a Transformer encoder models dependencies
across the whole strip to separate true actionable arrhythmia from the noise /
artifact / borderline-ectopy that drives false alerts.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):  # x: (B, T, d)
        return x + self.pe[:, : x.size(1)]


class _ConvStem(nn.Module):
    """Downsample the raw waveform into a compact token sequence."""

    def __init__(self, base_channels: int, n_blocks: int, d_model: int):
        super().__init__()
        layers = [
            nn.Conv1d(1, base_channels, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        ]
        ch = base_channels
        for _ in range(n_blocks):
            layers += [
                nn.Conv1d(ch, ch * 2, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm1d(ch * 2),
                nn.ReLU(inplace=True),
            ]
            ch *= 2
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Conv1d(ch, d_model, kernel_size=1)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.conv(x)
        x = self.proj(x)              # (B, d_model, T)
        return x.transpose(1, 2)      # (B, T, d_model)


class CNNTransformer(nn.Module):
    def __init__(self, base_channels: int = 32, n_cnn_blocks: int = 3,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 2,
                 dropout: float = 0.2, n_classes: int = 1):
        super().__init__()
        self.stem = _ConvStem(base_channels, n_cnn_blocks, d_model)
        self.pos = _PositionalEncoding(d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.embed_dim = d_model

    def features(self, x):
        tok = self.stem(x)                                   # (B, T, d)
        cls = self.cls.expand(tok.size(0), -1, -1)           # (B, 1, d)
        seq = torch.cat([cls, tok], dim=1)
        seq = self.pos(seq)
        enc = self.encoder(seq)
        return self.norm(enc[:, 0])                          # CLS token (B, d)

    def forward(self, x):
        z = self.features(x)
        return self.head(z).squeeze(-1)                      # (B,) logits
