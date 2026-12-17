"""Convolutional autoencoder baseline (Milestone 2).

Idea: train only on good images to reconstruct the input. At test time,
the per-pixel reconstruction error is the anomaly map.
"""
import torch.nn as nn


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_channels: int = 64):
        super().__init__()
        # TODO(M2): encoder (Conv2d + stride to downsample), decoder (ConvTranspose2d to upsample)
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError
