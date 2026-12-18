"""Evaluate a method on the test split (Milestone 4).

Metrics:
    image AUROC: can we tell good vs defective images apart?
    pixel AUROC: does the anomaly map light up on the right pixels?
"""
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision.transforms.functional import gaussian_blur


from mvtec_ad.datasets import MVTecDataset
from mvtec_ad.models.autoencoder import ConvAutoencoder
from mvtec_ad.utils import get_device


@torch.no_grad
def ae_anomaly_maps(model, images):
    """images [B,3,H,W] -> anomaly maps [B,H,W]"""
    recon = model(images)
    return ((images - recon) ** 2).mean(dim=1)

def smooth_maps(maps, sigma=4):
    """[B,H,W] -> [B,H,W], Gaussian-blurred"""
    return gaussian_blur(maps.unsqueeze(1), kernel_size=33, sigma=sigma).squeeze(1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--sigma", type=float, default=0, help="Gaussian blur on maps, 0 = off")
    parser.add_argument("--latent-channels", type=int, help="override bottleneck size")
    parser.add_argument("--name", default="ae", help="run name, used for the checkpoint file")    
    args = parser.parse_args()

    device = get_device()
    ckpt = torch.load(f"checkpoints/{args.name}_{args.category}.pt", map_location=device)
    cfg = ckpt["config"]

    model = ConvAutoencoder(cfg.get("latent_channels", 128)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    test_ds = MVTecDataset(cfg["data_root"], args.category, "test", cfg["image_size"])
    loader = DataLoader(test_ds, cfg["batch_size"], shuffle=False, num_workers=2)

    all_maps, all_masks, all_labels = [], [], []
    for images, labels, masks in loader:
        maps = ae_anomaly_maps(model, images.to(device)).cpu()
        all_maps.append(maps)
        all_masks.append(masks[:, 0])
        all_labels.append(labels)

    maps = torch.cat(all_maps)
    if args.sigma > 0:
        maps = smooth_maps(maps, sigma=args.sigma)    
    masks = torch.cat(all_masks)
    labels = torch.cat(all_labels)

    scores = maps.flatten(start_dim=1).amax(dim=1)
    image_auroc = roc_auc_score(labels.numpy(), scores.numpy())
    pixel_auroc = roc_auc_score(masks.flatten().int().numpy(), maps.flatten().numpy())

    print(f"{args.category} (sigma={args.sigma}): image AUROC {image_auroc:.3f} | pixel AUROC {pixel_auroc:.3f}")


if __name__ == "__main__":
    main()
