"""MVTec AD dataset (Milestone 1: we write this together).

Each item should return:
    image: float tensor [3, H, W], resized and normalized
    label: 0 = good, 1 = defective
    mask:  float tensor [1, H, W], 1 where the defect is (all zeros for good images)
"""
from pathlib import Path

from torch.utils.data import Dataset


class MVTecDataset(Dataset):
    def __init__(self, root: str | Path, category: str, split: str = "train", image_size: int = 256):
        # TODO(M1): collect (image_path, label, mask_path) tuples for this category/split
        # TODO(M1): build image and mask transforms
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int):
        raise NotImplementedError
