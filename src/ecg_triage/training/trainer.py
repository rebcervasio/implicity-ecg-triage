"""A single reusable training loop for both deep stages.

Handles class imbalance via pos_weight in BCE, early stopping on val PR-AUC,
and returns raw logits for downstream calibration. Deliberately framework-light.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrainResult:
    val_scores: np.ndarray
    val_logits: np.ndarray
    val_y: np.ndarray
    history: list


def _make_loader(X, y, batch_size, shuffle, device):
    import torch
    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y, dtype=np.float32))
    ds = torch.utils.data.TensorDataset(X_t, y_t)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_binary(
    model,
    X_train, y_train,
    X_val, y_val,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    device: str = "cpu",
    patience: int = 4,
) -> TrainResult:
    import torch
    import torch.nn as nn
    from sklearn.metrics import average_precision_score

    model = model.to(device)

    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_loader = _make_loader(X_train, y_train, batch_size, True, device)
    val_loader = _make_loader(X_val, y_val, batch_size, False, device)

    best_ap, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            running += float(loss) * len(xb)
        train_loss = running / len(X_train)

        logits_val, y_val_arr = _infer_logits(model, val_loader, device)
        scores_val = 1.0 / (1.0 + np.exp(-logits_val))
        ap = (average_precision_score(y_val_arr, scores_val)
              if len(np.unique(y_val_arr)) > 1 else float("nan"))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_pr_auc": ap})

        if np.isnan(ap) or ap > best_ap:
            best_ap = ap if not np.isnan(ap) else best_ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    logits_val, y_val_arr = _infer_logits(model, val_loader, device)
    scores_val = 1.0 / (1.0 + np.exp(-logits_val))
    return TrainResult(val_scores=scores_val, val_logits=logits_val,
                       val_y=y_val_arr, history=history)


def _infer_logits(model, loader, device):
    import torch
    model.eval()
    logits_all, y_all = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits_all.append(model(xb).cpu().numpy())
            y_all.append(yb.numpy())
    return np.concatenate(logits_all), np.concatenate(y_all)


def predict_scores(model, X, device="cpu", batch_size=256) -> np.ndarray:
    import torch
    model = model.to(device).eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.asarray(X[i:i + batch_size], dtype=np.float32)).to(device)
            logits = model(xb).cpu().numpy()
            scores.append(1.0 / (1.0 + np.exp(-logits)))
    return np.concatenate(scores)


def predict_logits(model, X, device="cpu", batch_size=256) -> np.ndarray:
    import torch
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.asarray(X[i:i + batch_size], dtype=np.float32)).to(device)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out)
