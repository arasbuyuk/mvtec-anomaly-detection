# Unsupervised Defect Detection on MVTec AD (PyTorch)

Detect and localize manufacturing defects **without ever training on defective examples**.
Both models learn only what *normal* products look like and flag anything that deviates,
producing an image-level anomaly score and a pixel-level heatmap.

Two approaches are implemented from scratch and compared on all 15 MVTec AD categories:

| Method | Idea | Mean image AUROC | Mean pixel AUROC |
|---|---|---|---|
| Convolutional autoencoder | Reconstruct good images; reconstruction error = anomaly map | 0.698 | 0.743 |
| **PatchCore** | Memory bank of pretrained patch features; nearest-neighbour distance = anomaly map | **0.985** | **0.982** |

For reference, the PatchCore paper reports 0.990 / 0.981 for the same backbone and a 10% coreset.

![AE vs PatchCore anomaly maps](results/figures/ae_vs_patchcore.png)

*One defective test image per category (fixed choice: the middle defective sample, not hand-picked).
Each map is min-max normalized per image, so the colours show* where *each method looks, not how
confident it is. On screw, the stretched scale also makes the plain background look warm because the
defect is tiny.*

## How it works

**Autoencoder (baseline).** A 4-level convolutional encoder compresses a 3×256×256 image to a
128×16×16 code, and a mirrored transposed-convolution decoder reconstructs it. It is trained with MSE on
good images only (100 epochs, Adam, cosine LR schedule, best checkpoint by validation loss). At test time
the per-pixel squared error is the anomaly map and its maximum is the image score. No skip connections,
on purpose: they would let defects bypass the bottleneck.

**PatchCore** ([Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265)).
1. A frozen ImageNet-pretrained WideResNet-50 turns each image into a 32×32 grid of patch features:
   `layer2` (512 ch) and `layer3` (1024 ch, upsampled), each 3×3 average-pooled, concatenated to 1536-d.
2. All patches of all good training images form a memory bank, reduced to 10% with **greedy k-center
   coreset** selection (on a 128-d random projection), so rare-but-normal patches are kept.
3. A test patch's anomaly score is its distance to the nearest patch in the bank. The 32×32 map is
   upsampled to 256×256 and Gaussian-smoothed (σ=4); the maximum is the image score.

No training loop and no gradients: the only "fitting" is building the memory bank, which is cached to disk.

## Results

Image-level and pixel-level AUROC on the MVTec AD test set, one model per category.

| Category | AE image | AE pixel | PatchCore image | PatchCore pixel |
|---|---|---|---|---|
| bottle | 0.897 | 0.725 | 1.000 | 0.987 |
| cable | 0.334 | 0.517 | 0.997 | 0.989 |
| capsule | 0.668 | 0.838 | 0.993 | 0.990 |
| carpet | 0.372 | 0.565 | 0.987 | 0.990 |
| grid | 0.767 | 0.699 | 0.986 | 0.980 |
| hazelnut | 0.952 | 0.941 | 1.000 | 0.988 |
| leather | 0.845 | 0.792 | 1.000 | 0.993 |
| metal_nut | 0.428 | 0.721 | 0.998 | 0.989 |
| pill | 0.518 | 0.874 | 0.949 | 0.981 |
| screw | 0.754 | 0.904 | 0.955 | 0.990 |
| tile | 0.801 | 0.677 | 1.000 | 0.962 |
| toothbrush | 0.781 | 0.866 | 0.928 | 0.989 |
| transistor | 0.669 | 0.569 | 1.000 | 0.980 |
| wood | 0.903 | 0.749 | 0.990 | 0.938 |
| zipper | 0.782 | 0.702 | 0.987 | 0.986 |
| **mean** | **0.698** | **0.743** | **0.985** | **0.982** |

**Where each method struggles**
- The **autoencoder scores below 0.5 on cable, carpet and metal_nut**, i.e. worse than random.
  On carpet it cannot reproduce fine texture even for good images, so defects drown in background
  error. metal_nut includes `flip` and `color` defects, which still look like perfectly normal nuts to
  reconstruct. Cable varies so much between good samples that they reconstruct poorly too.
  It does best on simple, consistent objects: hazelnut (0.95), wood (0.90), bottle (0.90).
- **PatchCore's weakest categories are toothbrush (0.93), pill (0.95) and screw (0.95).** Toothbrush has
  only 60 training images; pill and screw have small, subtle defects, and screws appear at every angle.
  Its lowest pixel scores are on the natural textures wood (0.94) and tile (0.96).

### Ablations

**Autoencoder (bottle)**

| Variant | Image AUROC | Pixel AUROC |
|---|---|---|
| AE, latent 128, raw error map | 0.894 | 0.725 |
| AE + Gaussian blur on the map (σ=4) | 0.798 | 0.753 |
| AE, smaller bottleneck (latent 32) | 0.844 | 0.735 |

- **Blurring** helps localization slightly but hurts detection: defect errors are thin and sparse and
  get averaged away, while the dense reconstruction error along the bottle rim survives.
- **A smaller bottleneck** makes it harder to copy defects through, but also blurs normal details
  (val loss 0.0102 vs 0.0090), creating more false alarms on good bottles. This is the core trade-off of
  reconstruction-based methods: too much capacity reconstructs defects, too little reconstructs normal
  parts poorly. Pixel error alone cannot separate the two, which motivates comparing features instead.

**PatchCore memory-bank subsampling (screw, 10% of patches kept)**

| Subsampling | Image AUROC | Pixel AUROC |
|---|---|---|
| Random | 0.903 | 0.989 |
| Greedy k-center coreset | **0.958** | **0.990** |

Random sampling keeps patches in proportion to how common they are and tends to drop rare normal patches
(e.g. a thread seen at an unusual angle), which then cause false alarms on good screws. The coreset picks
for coverage and keeps them. Random sampling was also unstable: changing only the seed moved image AUROC
from 0.884 to 0.903.

### Evaluation protocol

- MVTec AD has no validation split. For the autoencoder, 10% of the good training images are held out for
  checkpoint selection. The test set is used only for final evaluation; no hyperparameter was tuned on it.
- AUROC is threshold-free: image AUROC ranks images by score against their labels, pixel AUROC ranks all
  test pixels against the ground-truth masks.
- Ablations were run on a MacBook Air M4 (MPS); the full benchmark on an RTX 4060 laptop (CUDA).
  GPU training is not bit-for-bit reproducible across hardware, so the bottle AE scores 0.894 in the
  ablation run and 0.897 in the full run, and the screw coreset scores 0.958 vs 0.955.
- Simplifications vs. the paper: images are resized to 256×256 without center-cropping, features are not
  reduced to 1024-d, and the image score is the plain map maximum (no re-weighting).

## Setup

```bash
git clone https://github.com/arasbuyuk/mvtec-anomaly-detection.git
cd mvtec-anomaly-detection
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # for NVIDIA GPUs, install the CUDA build of PyTorch first (pytorch.org)
pip install -e .
python scripts/check_env.py                           # prints cuda / mps / cpu
```

Then download the dataset as described in [data/README.md](data/README.md).

## Usage

```bash
# Full benchmark: trains missing AEs, builds missing PatchCore banks, writes results/results.csv
python scripts/run_all.py

# Single category
python -m mvtec_ad.train --category bottle                                   # autoencoder
python -m mvtec_ad.evaluate --category bottle --method ae
python -m mvtec_ad.evaluate --category bottle --method patchcore             # greedy coreset (default)
python -m mvtec_ad.evaluate --category bottle --method patchcore --sampling random

# Ablations
python -m mvtec_ad.evaluate --category bottle --sigma 4                      # blurred AE maps
python -m mvtec_ad.train --category bottle --latent-channels 32 --name ae_lat32
python -m mvtec_ad.evaluate --category bottle --name ae_lat32

# Figures
python scripts/visualize_samples.py    # dataset samples with masks
python scripts/visualize_ae.py         # AE input / reconstruction / error map
python scripts/compare_methods.py      # AE vs PatchCore (figure above)
```

Checkpoints and memory banks are written to `checkpoints/` (git-ignored) and reused on later runs;
pass `--refit` to rebuild a PatchCore bank.

## Project structure

```
configs/       YAML configs (autoencoder, patchcore)
data/          MVTec AD lives here locally (git-ignored)
docs/          Learning log
results/       results.csv, training logs, figures
scripts/       run_all.py, figure scripts, environment check
src/mvtec_ad/
  datasets.py              MVTec AD Dataset (images, labels, masks)
  models/autoencoder.py    convolutional autoencoder
  models/patchcore.py      feature extractor, greedy coreset, PatchCore
  train.py                 AE training (val split, cosine LR, best checkpoint)
  evaluate.py              anomaly maps + image/pixel AUROC for both methods
  utils.py                 device selection (cuda / mps / cpu), seeding
tests/         Unit tests (pytest)
```

## Dataset

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad): 15 object and texture categories,
5,354 high-resolution images. Training sets contain only defect-free images; test sets contain both, with
pixel-precise defect masks. The dataset is licensed CC BY-NC-SA 4.0 and is not included in this repository.

## References

- Bergmann et al., *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
- Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022.

## License

Code: MIT. Dataset: CC BY-NC-SA 4.0 (MVTec).
