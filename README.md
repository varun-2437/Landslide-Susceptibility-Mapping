# Landslide-Susceptibility-Mapping

Landslide susceptibility mapping using DeepLab v3+ (Xception backbone) for semantic segmentation of landslide-prone regions from UAV and satellite imagery, trained on the Bijie and Moxitaidi (UAV-1m) datasets.

---

## Project Structure

- `notebooks/BIJIE_final_deeplab_v3+.ipynb` — Training and evaluation workflow on the Bijie Landslide Dataset
- `notebooks/Moxitaidi_deeplab_v3+.ipynb` — Training and evaluation workflow on the Moxitaidi (UAV-1m) Dataset
- `src/models/deeplab3plus.py` — DeepLab v3+ model architecture
- `src/models/deeplabv32.py` — DeepLab v3 model architecture
- `src/dataset.py` — Dataset loaders and preprocessing
- `src/utils.py` — Training loop, metrics, and helper functions
- `src/evaluate.py` — Evaluation and metric computation
- `src/plot.py` — Visualization of predictions vs ground truth
- `src/main_withargu.py` — Main training and testing entry point
- `results/bijie/` — Sample prediction outputs for Bijie dataset
- `results/moxitaidi/` — Sample prediction outputs for Moxitaidi dataset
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

## Model

**DeepLab v3+** with Xception backbone
- Pretrained Xception backbone (ImageNet)
- Output stride: 8
- Classes: 2 (background, landslide)
- Loss: CrossEntropyLoss with class weights
- Optimizer: Adam
- Early stopping on validation IoU (patience=8)

---

## Results

### Bijie Dataset
| Metric | Value |
|---|---|
| Best Val IoU (Landslide) | 0.59 |
| Best Val Accuracy | 96.8% |
| Landslide F1 | 0.72 |
| Training Time | 14m 45s (T4 GPU) |

### Moxitaidi (UAV-1m) Dataset
| Metric | Value |
|---|---|
| Best Val IoU (Landslide) | 0.47 |
| Best Val Accuracy | 90.47% |
| Landslide F1 | 0.64 |
| Training Time | 39m 19s (T4 GPU) |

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
python main_withargu.py \
  --mode train \
  --model deeplabv3plus \
  --max_epochs 40 \
  --lr 1e-4 \
  --class_weights 1.0 2.0 \
  --bs 4 \
  --cuda 0
```

For testing and visualization:
```bash
python main_withargu.py --mode test --model deeplabv3plus --max_epochs 40 --lr 1e-4 --class_weights 1.0 2.0 --bs 4 --cuda 0
python main_withargu.py --mode plot --model deeplabv3plus --max_epochs 40 --lr 1e-4 --class_weights 1.0 2.0 --bs 4 --cuda 0
```


## References

- [DeepLab v3+: Encoder-Decoder with Atrous Separable Convolution](https://arxiv.org/abs/1802.02611)
- [Bijie Landslide Dataset](http://gpcv.whu.edu.cn/data/Bijie_pages.html)
- [Semantic Segmentation Methods for Landslide Detection](https://github.com/waterybye/Semantic-segmentation-methods-for-landslide-detection)