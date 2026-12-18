from pathlib import Path

import matplotlib.pyplot as plt
import torch

from mvtec_ad.datasets import IMAGENET_MEAN, IMAGENET_STD, MVTecDataset
from mvtec_ad.evaluate import ae_anomaly_maps, smooth_maps
from mvtec_ad.models.autoencoder import ConvAutoencoder
from mvtec_ad.utils import get_device


CATEGORY = "bottle"
device = get_device()
ckpt = torch.load(f"checkpoints/ae_{CATEGORY}.pt", map_location=device)
model = ConvAutoencoder().to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

ds = MVTecDataset("data/mvtec_ad", CATEGORY, "test")
mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
show = lambda x:  (x.cpu() * std + mean).permute(1, 2, 0).clamp(0, 1)

indices = torch.linspace(0, len(ds) - 1, 6).long()  
fig, axes = plt.subplots(len(indices), 4, figsize=(12, 3 * len(indices)))
for row, idx in zip(axes, indices):
    image, label, mask = ds[idx]
    x = image.unsqueeze(0).to(device)                  
    with torch.no_grad():
        recon = model(x)[0]
    amap = smooth_maps(ae_anomaly_maps(model, x))[0].cpu()

    row[0].imshow(show(image));  row[0].set_title(f"{ds.samples[idx][0].parent.name}")
    row[1].imshow(show(recon));  row[1].set_title("reconstruction")
    row[2].imshow(amap, cmap="jet", vmin=0, vmax=4 if label else None)
    row[2].set_title(f"error map (max {amap.max():.2f})")
    row[3].imshow(mask[0], cmap="gray"); row[3].set_title("ground truth")
    for ax in row:
        ax.axis("off")

out = Path(f"results/figures/ae_{CATEGORY}_maps.png")
plt.tight_layout(); plt.savefig(out, dpi=100)
print(f"Saved {out}")