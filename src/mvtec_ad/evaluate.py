"""Evaluate a method on the test split (Milestone 4).

Metrics:
    image AUROC: can we tell good vs defective images apart?
    pixel AUROC: does the anomaly map light up on the right pixels?
"""
import argparse

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision.transforms.functional import gaussian_blur
from pathlib import Path

from mvtec_ad.datasets import MVTecDataset
from mvtec_ad.models.autoencoder import ConvAutoencoder
from mvtec_ad.utils import get_device, set_seed
from mvtec_ad.models.patchcore import PatchCore



@torch.no_grad
def ae_anomaly_maps(model, images):
    """images [B,3,H,W] -> anomaly maps [B,H,W]"""
    recon = model(images)
    return ((images - recon) ** 2).mean(dim=1)

def smooth_maps(maps, sigma=4):
    """[B,H,W] -> [B,H,W], Gaussian-blurred"""
    return gaussian_blur(maps.unsqueeze(1), kernel_size=33, sigma=sigma).squeeze(1)


def run_evaluation(category, method="ae", name="ae", sigma=0, sampling="coreset", refit=False):
    """Returns (image_auroc, pixel_auroc)."""
    set_seed(42)
    device = get_device()
    if method == "patchcore":
        cfg = yaml.safe_load(open("configs/patchcore.yaml"))
        pc = PatchCore(device, sampling_ratio=cfg["coreset_ratio"], method=sampling)
        train_ds = MVTecDataset(cfg["data_root"], category, "train", cfg["image_size"])
        bank_path = Path("checkpoints") / f"patchcore_{sampling}_{category}.pt"
        if bank_path.exists() and not refit:
            pc.load(bank_path) #FAST
        else:
            pc.fit(DataLoader(train_ds, batch_size=8, num_workers=2)) # build mem bank SLOW
            bank_path.parent.mkdir(exist_ok=True)
            pc.save(bank_path)
        get_maps = pc.predict
    else:
        ckpt = torch.load(f"checkpoints/{name}_{category}.pt", map_location=device)
        cfg = ckpt["config"]
        model = ConvAutoencoder(cfg.get("latent_channels", 128)).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        get_maps = lambda imgs: ae_anomaly_maps(model, imgs.to(device)).cpu()

    test_ds = MVTecDataset(cfg["data_root"], category, "test", cfg["image_size"])
    loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=2)

    all_maps, all_masks, all_labels = [], [], []
    for images, labels, masks in loader:
        maps = get_maps(images)
        all_maps.append(maps)
        all_masks.append(masks[:, 0])
        all_labels.append(labels)    

    maps = torch.cat(all_maps)
    if sigma > 0:
        maps = smooth_maps(maps, sigma=sigma)    
    masks = torch.cat(all_masks)
    labels = torch.cat(all_labels)

    scores = maps.flatten(start_dim=1).amax(dim=1)
    image_auroc = roc_auc_score(labels.numpy(), scores.numpy())
    pixel_auroc = roc_auc_score(masks.flatten().int().numpy(), maps.flatten().numpy())

    return image_auroc, pixel_auroc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--sigma", type=float, default=0, help="Gaussian blur on maps, 0 = off")
    parser.add_argument("--name", default="ae", help="run name, used for the checkpoint file")   
    parser.add_argument("--method", choices=["ae", "patchcore"], default="ae") 
    parser.add_argument("--sampling", choices=["coreset", "random"], default="coreset")        
    parser.add_argument("--refit", action="store_true", help="rebuild the memory bank even if saved")
    args = parser.parse_args()

    img, pix = run_evaluation(args.category, args.method, args.name, args.sigma, args.sampling, args.refit)
    print(f"{args.category} [{args.method}]: image AUROC {img:.3f} | pixel AUROC {pix:.3f}")


if __name__ == "__main__":
    main()
