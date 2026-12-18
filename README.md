# Unsupervised Defect Detection on MVTec AD (PyTorch)

Detect and localize manufacturing defects **without ever training on defective examples**.
The models learn what "normal" products look like and flag anything that deviates,
producing both an image-level anomaly score and a pixel-level heatmap.

> 🚧 Work in progress. Results below will be filled in as milestones are completed.

## Methods

| Method | Idea | Status |
|---|---|---|
| Convolutional autoencoder | Reconstruct good images; reconstruction error = anomaly map | ⏳ |
| PatchCore | Memory bank of pretrained patch features; nearest-neighbour distance = anomaly score | ⏳ |

## Results

Image-level and pixel-level AUROC on the MVTec AD test set.

| Category | AE image AUROC | AE pixel AUROC | PatchCore image AUROC | PatchCore pixel AUROC |
|---|---|---|---|---|
| bottle | – | – | – | – |
| ... | | | | |
| **mean (15)** | – | – | – | – |

### Autoencoder ablation (bottle)

| Variant | Image AUROC | Pixel AUROC |
|---|---|---|
| AE, raw error map | 0.894 | 0.725 |
| AE + Gaussian blur (σ=4) | 0.798 | 0.753 |

Blurring helps localization slightly but hurts detection: defect errors are thin and sparse
and get averaged away, while the dense reconstruction error along the bottle rim survives.

<!-- Add heatmap examples to results/figures/ and embed them here -->

## Setup

```bash
git clone https://github.com/<your-username>/mvtec-anomaly-detection.git
cd mvtec-anomaly-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/check_env.py   # prints cuda / mps / cpu
```

Then download the dataset as described in [data/README.md](data/README.md).

## Usage

```bash
python -m mvtec_ad.train --config configs/autoencoder.yaml
python -m mvtec_ad.evaluate --config configs/patchcore.yaml
```

## Project structure

```
configs/     YAML configs per experiment
data/        MVTec AD lives here locally (git-ignored)
docs/        Learning log and notes
notebooks/   Data exploration and result visualization
results/     Metrics tables and figures
scripts/     Utility scripts (environment check, ...)
src/mvtec_ad/
  datasets.py         MVTec AD Dataset class
  models/autoencoder.py
  models/patchcore.py
  train.py, evaluate.py, utils.py
tests/       Unit tests (pytest)
```

## Dataset

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad): 15 object and texture
categories, 5,354 high-resolution images. Training sets contain only defect-free images;
test sets contain both, with pixel-precise defect masks. The dataset is licensed
CC BY-NC-SA 4.0 and is not included in this repository.

## References

- Bergmann et al., *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
- Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022.

## License

Code: MIT. Dataset: CC BY-NC-SA 4.0 (MVTec).
