"""Global seeding for reproducibility across numpy / torch / python."""
from __future__ import annotations
import os
import random
import numpy as np


def seed_everything(seed: int = 1337) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Deterministic-ish; keep cudnn benchmark off for reproducibility.
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
