"""Sanity check: run this first on each machine (Mac and RTX laptop)."""
import torch

from mvtec_ad.utils import get_device

print(f"PyTorch {torch.__version__}")
device = get_device()
print(f"Using device: {device}")
x = torch.randn(1024, 1024, device=device)
print(f"Matmul OK, result mean = {(x @ x).mean().item():.4f}")
