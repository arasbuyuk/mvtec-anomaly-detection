"""Train the autoencoder baseline (Milestone 2).

Usage: python -m mvtec_ad.train --config configs/autoencoder.yaml
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from mvtec_ad.datasets import MVTecDataset
from mvtec_ad.models.autoencoder import ConvAutoencoder
from mvtec_ad.utils import get_device, set_seed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/autoencoder.yaml")
    parser.add_argument("--category", help="override the category in the config")
    parser.add_argument("--epochs", type=int, help="override the epochs in the config")
    parser.add_argument("--latent-channels", type=int, help="override bottleneck size")
    parser.add_argument("--name", default="ae", help="run name, used for the checkpoint file")    
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.category:
        cfg["category"] = args.category
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.latent_channels:
        cfg["latent_channels"] = args.latent_channels        

    set_seed(cfg["seed"])
    device = get_device()
    print(f"Training on {cfg['category']} | device={device}")

    full_ds = MVTecDataset(cfg["data_root"], cfg["category"], "train", cfg["image_size"])
    n_val = int(len(full_ds) * cfg["val_ratio"])
    train_ds, val_ds = random_split(
        full_ds, [len(full_ds) - n_val, n_val],
        generator=torch.Generator().manual_seed(cfg["seed"])
    )
    print(f"train: {len(train_ds)} images | val: {len(val_ds)} images")
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=2, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=2, persistent_workers=True)

    model = ConvAutoencoder(cfg.get("latent_channels", 128)).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    ckpt = Path("checkpoints") / f"{args.name}_{cfg['category']}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    best_val = float("inf")

    for epoch in range(cfg["epochs"]):
        # train
        model.train()
        total_loss = 0.0
        for images, _, _ in tqdm(train_loader, desc=f"epoch {epoch + 1}", leave=False):
            images = images.to(device)

            optimizer.zero_grad()
            preds = model(images)
            loss = loss_fn(preds, images)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
        train_loss = total_loss / len(train_ds)

        # validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, _, _ in val_loader:
                images = images.to(device)
                preds = model(images)
                val_loss += loss_fn(preds, images).item() * images.size(0)
        val_loss = val_loss / len(val_ds)

        # log + save best
        lr = optimizer.param_groups[0]["lr"]
        msg = f"epoch {epoch + 1:3d}/{cfg['epochs']}  train {train_loss:.4f}  val {val_loss:.4f}  lr {lr:.2e}"
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val_loss": best_val,
                "config": cfg,
            }, ckpt)
            msg += "  * saved"
        print(msg)

        scheduler.step()

    print(f"Best val loss {best_val:.4f} -> {ckpt}")


if __name__ == "__main__":
    main()
