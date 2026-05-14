# BIJIE & Moxitaidi Landslide Datasets

This folder lists the datasets used in the Landslide Susceptibility Mapping project and points to their download pages. Large dataset files are not included in this repository — download them separately and place them in this folder.

---

## Available Datasets

### Bijie Landslide Dataset
- 770 UAV images with pixel-level landslide annotations
- Format: PNG (image + mask pairs)
- Download (Baidu Pan): https://pan.baidu.com/s/1CN3H_6oROpf76sD1SQs1iA?pwd=5w6r
- Alternative: [WHU GPCV Page](http://gpcv.whu.edu.cn/data/Bijie_pages.html)

### Moxitaidi (UAV-1m) Dataset
- 483 UAV images at 1m resolution
- Format: GeoTIFF (converted to PNG for training)
- Binary masks: 0 = background, 1 = landslide

---

## Expected Folder Structure After Download

```
data/
├── Bijie-landslide-dataset/
│   ├── landslide/
│   │   ├── image/        ← RGB satellite images (.png)
│   │   ├── mask/         ← Binary segmentation masks (.png)
│   │   └── dem/          ← Elevation maps (.png)
│   └── non-landslide/
│       ├── image/
│       └── dem/
└── Moxitaidi (UAV-1m)/
    ├── img/              ← GeoTIFF images (.tif)
    └── mask/             ← GeoTIFF masks (.tif)
```

---

- Model checkpoints (`.pth` files) are also excluded from this repository due to size.
- All large files should be kept locally or stored separately via Google Drive / Git LFS.