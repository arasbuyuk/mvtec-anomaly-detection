from pathlib import Path

import matplotlib.pyplot as plt
import torch

from mvtec_ad.datasets import IMAGENET_MEAN, IMAGENET_STD, MVTecDataset

CATEGORY = "carpet"
ds = MVTecDataset("data/mvtec_ad",  CATEGORY, split="test")

mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

def denormalize(x):
    return x * std + mean

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
indices = torch.linspace(0, len(ds) -1, 8).long()

for ax, idx in zip(axes.flat, indices):
    image, label, mask = ds[idx]
    img = denormalize(image).permute(1, 2, 0).clamp(0, 1)
    ax.imshow(img)
    ax.imshow(mask[0], cmap="Reds", alpha=0.4 * mask[0])
    defect = ds.samples[idx][0].parent.name
    ax.set_title(f"{defect} (label={label})")
    ax.axis("off")

out = Path("results/figures") / f"{CATEGORY}_samples.png"    
out.parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(out, dpi=120)
print(f"Saved {out}")