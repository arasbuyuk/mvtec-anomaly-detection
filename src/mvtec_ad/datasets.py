"""MVTec AD dataset (Milestone 1: we write this together).

Each item should return:
    image: float tensor [3, H, W], resized and normalized
    label: 0 = good, 1 = defective
    mask:  float tensor [1, H, W], 1 where the defect is (all zeros for good images)
"""

import torch
from PIL import Image


from pathlib import Path

from torch.utils.data import Dataset
from torchvision import transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class MVTecDataset(Dataset):
    def __init__(self, root: str | Path, category: str, split: str = "train", image_size: int = 256):
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.samples = self._collect_samples()
        self.image_transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.mask_transform = T.Compose([
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor(),
        ])


    def _collect_samples(self):
        split_dir = self.root / self.category / self.split
        gt_dir = self.root / self.category / "ground_truth"
        samples = []

        for defect_dir in sorted(split_dir.iterdir()):
            if not defect_dir.is_dir():
                continue
            defect_type = defect_dir.name

            for img_path in sorted(defect_dir.glob("*.png")):
                if defect_type == "good":
                    label = 0
                    mask_path = None
                else:
                    label = 1
                    mask_path = gt_dir / defect_type / f"{img_path.stem}_mask.png"
                samples.append((img_path, label, mask_path))

        return samples
        

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label, mask_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB")
        image = self.image_transform(image)

        if mask_path is None:
            mask = torch.zeros(1, self.image_size, self.image_size)
        else:
            mask = Image.open(mask_path).convert("L")
            mask = (self.mask_transform(mask) > 0.5).float()
        return image, label, mask
        
