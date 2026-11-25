"""
Shared experimental utilities for Assessment 1 (Ex 1 & 2).

Ensures controlled parity and reproducibility across models:
Fixed random seeding and deterministic CUDA behaviour
Stratified 80/20 train/validation split persisted to JSON
Leakage-free RGB channel standardisation computed strictly on the training subset
Automated verification of the exact trainable-layer count constraint
Consistent training, validation-loss checkpointing, evaluation, and plotting
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device() -> torch.device:
    """Select CUDA GPU if available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")