# Landslide-Susceptibility-Mapping

Landslide susceptibility mapping using an **Attention-Enhanced DeepLab v3+** (CBAM + ResNet-50 backbone) for semantic segmentation of landslide-prone regions from UAV and satellite imagery, trained on the Bijie and Moxitaidi (UAV-1m) datasets.

> **This is an upgraded version** of [waterybye/Semantic-segmentation-methods-for-landslide-detection](https://github.com/waterybye/Semantic-segmentation-methods-for-landslide-detection) with significant architectural and methodological improvements.

---

## Key Novel Contributions

| Novelty | Description |
|---|---|
| 🧠 **CBAM Attention Decoder** | Channel + Spatial attention at two decoder fusion points — helps the model focus on landslide-relevant features |
| 📉 **Focal-Tversky Loss** | Asymmetric loss ($\alpha=0.3, \beta=0.7$) that penalizes missed landslides more than false alarms, combined with CE |
| 🔀 **CutMix Augmentation** | Paste landslide patches across images to increase rare-class frequency during training |
| 📊 **Cohen's Kappa + MCC** | Bias-corrected evaluation metrics that account for extreme class imbalance |
| 🔄 **Test-Time Augmentation** | 4-flip ensemble averaging at inference for +1-3% IoU improvement with no model changes |

---

## Project Structure

- `src/models/attention_deeplabv3plus.py` — **CBAM-Enhanced DeepLab v3+** (novel architecture)
- `src/models/deeplab3plus.py` — Original DeepLab v3+ with Xception backbone
- `src/models/__init__.py` — Model registry and factory
- `src/losses.py` — **Focal-Tversky + Combined Loss** (novel)
- `src/metrics.py` — Comprehensive metrics (IoU, F1, Kappa, MCC)
- `src/augmentations.py` — Augmentation pipeline with **CutMix** (novel)
- `src/dataset.py` — Dataset loaders and preprocessing
- `src/utils.py` — Training loop with TTA, CutMix, early stopping
- `src/evaluate.py` — Evaluation with extended metrics
- `src/plot.py` — Visualization of predictions vs ground truth
- `src/main_withargu.py` — Main training and testing entry point
- `notebooks/BIJIE_final_deeplab_v3+.ipynb` — Bijie dataset workflow
- `notebooks/Moxitaidi_deeplab_v3+.ipynb` — Moxitaidi dataset workflow
- `results/` — Sample prediction outputs
- `data/Readme.md` — Dataset download instructions
- `requirements.txt` — Python dependencies

---

## Datasets

### Bijie Landslide Dataset
- 770 UAV images with pixel-level landslide annotations
- Image + Mask pairs in PNG format
- Source: [Bijie Dataset](http://gpcv.whu.edu.cn/data/Bijie_pages.html)

### Moxitaidi (UAV-1m) Dataset
- 483 UAV images at 1m resolution
- GeoTIFF format, converted to PNG for training
- Binary masks: 0 = background, 1 = landslide
- Split: 70% train / 15% val / 15% test (338 / 72 / 73 images)

Large dataset files and trained model checkpoints are not included in this repository. See `data/Readme.md` for download instructions.

---

## Model Architecture

### Attention-Enhanced DeepLab v3+ (Novel)

- **Backbone**: ResNet-50 (ImageNet pretrained)
- **ASPP**: Atrous Spatial Pyramid Pooling with dilations [1, 6, 12, 18]
- **CBAM Attention**: Applied at two fusion points in the decoder:
  1. After ASPP concatenation — refines high-level semantic features
  2. After low-level + high-level feature fusion — refines spatial detail
- **Output stride**: 16
- **Classes**: 2 (background, landslide)
- **Loss**: Combined Focal-Tversky + CrossEntropy
- **Optimizer**: Adam with ReduceLROnPlateau
- **Regularization**: Gradient clipping (norm=1.0), Dropout (0.5 + 0.1), Early stopping (patience=8)

---

## Changes from Reference Implementation

| Aspect | Reference (waterybye) | This Version |
|---|---|---|
| Architecture | Plain DeepLab v3+ (Xception) | **CBAM-enhanced DeepLab v3+** (ResNet-50) |
| Loss | CrossEntropyLoss | **Focal-Tversky + CE combo** |
| Augmentation | Standard (flip, rotate, blur) | Standard + **CutMix** |
| Metrics | PA, mPA, mIoU, P, R, F1 | + **Kappa, MCC** |
| Inference | Single-pass | **Test-Time Augmentation** |
| Training | No stopping, no clipping | **Early stopping** + **gradient clipping** |
| Code Quality | Hardcoded paths, broken imports | **Configurable**, clean, working |
| Models | 6 (most broken) | 2 (both working) |

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Training

```bash
cd src

# Train with all novel features enabled
python main_withargu.py \
  --mode train \
  --model attention_deeplabv3plus \
  --data_path /path/to/split_dataset \
  --max_epochs 40 \
  --lr 1e-4 \
  --class_weights 1.0 2.0 \
  --bs 4 \
  --cuda 0 \
  --use_cutmix
```

### Testing with TTA
```bash
python main_withargu.py \
  --mode test \
  --model attention_deeplabv3plus \
  --data_path /path/to/split_dataset \
  --bs 4 \
  --cuda 0 \
  --use_tta
```

### Evaluation and Visualization
```bash
python main_withargu.py --mode eval --model attention_deeplabv3plus --lr 1e-4 --class_weights 1.0 2.0 --bs 4
python main_withargu.py --mode plot --model attention_deeplabv3plus --lr 1e-4 --class_weights 1.0 2.0 --bs 4
```

### Full Pipeline (Train + Test + Eval + Plot)
```bash
python main_withargu.py \
  --mode all \
  --model attention_deeplabv3plus \
  --data_path /path/to/split_dataset \
  --max_epochs 40 \
  --lr 1e-4 \
  --class_weights 1.0 2.0 \
  --bs 4 \
  --cuda 0 \
  --use_cutmix \
  --use_tta
```

---

## References

- [DeepLab v3+: Encoder-Decoder with Atrous Separable Convolution](https://arxiv.org/abs/1802.02611)
- [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521)
- [Focal-Tversky Loss for Class-Imbalanced Segmentation](https://arxiv.org/abs/1810.07842)
- [CutMix: Regularization Strategy for Training](https://arxiv.org/abs/1905.04899)
- [Bijie Landslide Dataset](http://gpcv.whu.edu.cn/data/Bijie_pages.html)
- [Semantic Segmentation Methods for Landslide Detection](https://github.com/waterybye/Semantic-segmentation-methods-for-landslide-detection)