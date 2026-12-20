"""PatchCore (Milestone 3).

Idea: pretrained CNN features of good-image patches go into a memory bank.
A test patch's anomaly score is its distance to the nearest patch in the bank.
Paper: Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022.
"""
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.transforms.functional import gaussian_blur


class FeatureExtractor(torch.nn.Module):
    """Image [B,3,256,256] -> patch features [B, 1536, 32, 32]"""

    def __init__(self):
        super().__init__()
        backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.body = create_feature_extractor(backbone, return_nodes={"layer2": "layer2", "layer3": "layer3"})
        self.body.eval()
        for p in self.body.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x):
        feats = self.body(x)
        f2, f3 = feats["layer2"], feats["layer3"] # [B,512,32,32], [B,1024,16,16]

        f2 = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)

        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)

        return torch.cat([f2, f3], dim=1)



class PatchCore:
    def __init__(self, device, sampling_ratio=0.1, method="coreset"):
        self.device = device
        self.sampling_ratio = sampling_ratio
        self.method = method
        self.extractor = FeatureExtractor().to(device)
        self.memory_bank = None

    def _patch_vectors(self, images):
        """[B,3,H,W] -> [B, 1024, 1536]: one row per patch"""
        feats = self.extractor(images.to(self.device))
        B, C, _, _ = feats.shape
        return feats.permute(0, 2, 3, 1).reshape(B, -1, C)

    def fit(self, loader):
        bank = []
        for images, _, _ in loader:
            bank.append(self._patch_vectors(images).reshape(-1, 1536).cpu())
        bank = torch.cat(bank).to(self.device)
        n_keep = int(len(bank) * self.sampling_ratio)
        if self.method == "coreset":
            idx = greedy_coreset(bank, n_keep)
        else:
            idx = torch.randperm(len(bank))[:n_keep]
        self.memory_bank = bank[idx]
        print(f"memory bank ({self.method}): {len(bank)} patches -> kept {n_keep}")

    def save(self, path):
        torch.save({
            "memory_bank": self.memory_bank.cpu(),
            "method": self.method,
            "sampling_ratio": self.sampling_ratio,
        }, path)

    def load(self, path):
        state = torch.load(path, map_location="cpu")
        self.memory_bank = state["memory_bank"].to(self.device)
        self.method = state["method"]
        print(f"loaded memory bank ({self.method}): {len(self.memory_bank)} patches from {path}")

    @torch.no_grad()
    def predict(self, images, image_size=256):
        """[B,3,H,W] -> anomaly maps [B,H,W]"""
        patches = self._patch_vectors(images) # [B,1024,1536]
        maps = []
        for p in patches:
            dists = torch.cdist(p, self.memory_bank) # [1024, n_bank]: all pairwise distances
            nn_dist = dists.amin(dim=1) # for each patch, the distance to its NEAREST bank entry -> [1024]
            maps.append(nn_dist.reshape(32, 32))
        maps = torch.stack(maps).unsqueeze(1) # [B,1,32,32]
        maps = F.interpolate(maps, size=image_size, mode="bilinear", align_corners=False)
        maps = gaussian_blur(maps, kernel_size=33, sigma=4)
        return maps[:, 0].cpu() # [B,H,W]

def greedy_coreset(bank, n_keep, proj_dim=128):
    """bank [N,D] -> indices [n_keep] of patches chosen by k-center greedy."""  
    N, D = bank.shape
    proj = torch.randn(D, proj_dim, device=bank.device) / proj_dim ** 0.5
    x = bank @ proj                                     # [N,128], cheaper distances

    selected = [torch.randint(N, (1,)).item()]          # 1. start with a random patch
    min_dist = torch.cdist(x, x[selected]).squeeze(1)   # 2. [N] distance to closest 

    for _ in tqdm(range(n_keep - 1), desc="coreset", leave=False):
        idx = min_dist.argmax().item()
        selected.append(idx)
        new_dist = torch.cdist(x, x[idx:idx + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, new_dist)

    return torch.tensor(selected)

