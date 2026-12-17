"""Small helpers shared by training and evaluation."""
import random

import numpy as np
import torch


def get_device() -> torch.device:
    """Pick the best available device.

    - "cuda": NVIDIA GPU (your RTX 4060 laptop)
    - "mps":  Apple Silicon GPU (your MacBook Air M4)
    - "cpu":  fallback
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Make runs repeatable (same weights init, same data shuffling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
