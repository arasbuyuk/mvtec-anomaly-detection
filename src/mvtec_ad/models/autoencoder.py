"""Convolutional autoencoder baseline (Milestone 2).

Idea: train only on good images to reconstruct the input. At test time,
the per-pixel reconstruction error is the anomaly map.
"""
import torch.nn as nn


def down(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2)
    )

def up(in_ch, out_ch):
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2),
    )

class ConvAutoencoder(nn.Module):
    def __init__(self, latent_channels: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            down(3, 32),
            down(32, 64),
            down(64, 128),
            down(128, latent_channels),
        )
        self.decoder = nn.Sequential(
            up(latent_channels, 128),
            up(128, 64),
            up(64, 32),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1)
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)
