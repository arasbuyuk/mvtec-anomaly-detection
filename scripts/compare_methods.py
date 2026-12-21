"""Side-by-side anomaly maps: AE vs PatchCore, one defective test image per category."""
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from mvtec_ad.datasets import IMAGENET_MEAN, IMAGENET_STD, MVTecDataset
from mvtec_ad.evaluate import ae_anomaly_maps
from mvtec_ad.models.autoencoder import ConvAutoencoder
from mvtec_ad.models.patchcore import PatchCore
from mvtec_ad.utils import get_device, set_seed

CATEGORIES = ["bottle", "carpet", "metal_nut", "screw"]

set_seed(42)
device = get_device()
mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
show = lambda x: (x.cpu() * std + mean).permute(1, 2, 0).clamp(0, 1)

def normalize(m):
    """Scale a map to 0..1 so maps from different methods can share one colour scale."""
    return (m - m.min()) / (m.max() - m.min() + 1e-8)

fig, axes = plt.subplots(len(CATEGORIES), 4, figsize=(13, 3.3 * len(CATEGORIES)))
for row, cat in zip(axes, CATEGORIES):
    # load both models for this category
    ckpt = torch.load(f"checkpoints/ae_{cat}.pt", map_location=device)
    ae = ConvAutoencoder(ckpt["config"].get("latent_channels", 128)).to(device)
    ae.load_state_dict(ckpt["model_state"])
    ae.eval()
    pc = PatchCore(device)
    pc.load(f"checkpoints/patchcore_coreset_{cat}.pt")

    # pick a defective test image from the middle of the defect samples
    ds = MVTecDataset("data/mvtec_ad", cat, "test")
    defect_idx = [i for i, (_, label, _) in enumerate(ds.samples) if label == 1]
    idx = defect_idx[len(defect_idx) // 2]
    image, _, mask = ds[idx]
    x = image.unsqueeze(0).to(device)

    ae_map = normalize(ae_anomaly_maps(ae, x)[0].cpu())
    pc_map = normalize(pc.predict(x)[0])
    defect_type = ds.samples[idx][0].parent.name

    row[0].imshow(show(image));                          row[0].set_title(f"{cat} ({defect_type})")
    row[1].imshow(mask[0], cmap="gray");                 row[1].set_title("ground truth")
    row[2].imshow(show(image)); row[2].imshow(ae_map, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    row[2].set_title("Autoencoder")
    row[3].imshow(show(image)); row[3].imshow(pc_map, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    row[3].set_title("PatchCore")
    for ax in row:
        ax.axis("off")

out = Path("results/figures/ae_vs_patchcore.png")
out.parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(out, dpi=110)
print(f"Saved {out}")