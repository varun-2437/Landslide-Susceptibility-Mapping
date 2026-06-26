"""
Dataset classes for landslide semantic segmentation.

Provides training and test dataset loaders that handle:
- Image and mask loading from file paths
- Mask label conversion (255 -> 1 for binary segmentation)
- Region-of-interest cropping around landslide areas
- Integration with albumentations augmentation pipelines
"""

import os
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    """Training/validation dataset with augmentation support and smart cropping.
    
    Crops images around the landslide bounding box with random jitter to ensure
    the model sees the landslide region in different spatial contexts.
    
    Args:
        images: List of image file paths.
        annotations: List of mask file paths (same order as images).
        transform: Albumentations Compose transform pipeline (optional).
        input_size: Target (height, width) for resize fallback when no bbox found.
    """

    def __init__(self, images, annotations, transform=None, input_size=(256, 256)):
        self.images = images
        self.annotations = annotations
        self.transform = transform
        self.input_size = input_size

    def __getitem__(self, idx: int):
        x, y = self.images[idx], self.annotations[idx]

        # Load image as RGB
        x = np.array(Image.open(x).convert("RGB"))

        # Load mask
        y = np.array(Image.open(y))

        # Ensure mask is single channel
        if len(y.shape) == 3:
            y = y[:, :, 0]

        # Convert mask labels: 255 -> 1 (binary: 0=background, 1=landslide)
        y[y == 255] = 1

        # Smart crop around landslide bounding box (with random jitter)
        x, y = self._smart_crop(x, y)

        # Apply augmentations
        if self.transform is not None:
            augmented = self.transform(image=x, mask=y)
            x, y = augmented['image'], augmented['mask']

        # Convert to tensors
        filename = os.path.split(self.images[idx])[-1]
        x_tensor = torch.tensor(
            np.array(x).astype(np.float32).transpose([2, 0, 1])
        )
        y_tensor = torch.tensor(y.astype(np.int64)).long()

        return filename, x_tensor, y_tensor

    def _smart_crop(self, image, mask):
        """Crop around landslide bbox with random jitter. Falls back to full image."""
        img_pil = Image.fromarray(mask.astype('uint8')).convert('RGB')
        bbox = img_pil.getbbox()

        if bbox is None:
            # No landslide pixels — return full image (will be resized by transform)
            return image, mask

        height, width = mask.shape[:2]
        left, top, right, bottom = bbox

        # Random jitter: expand crop region randomly within image bounds
        k1 = int(random.random() * left)
        k2 = int(random.random() * top)
        k3 = int(random.random() * (width - right) + right)
        k4 = int(random.random() * (height - bottom) + bottom)

        # Ensure minimum crop size
        if (k3 - k1) < 32 or (k4 - k2) < 32:
            return image, mask

        return image[k2:k4, k1:k3], mask[k2:k4, k1:k3]

    def __len__(self):
        return len(self.images)


class TestDataset(Dataset):
    """Test dataset with deterministic resizing (no augmentation, no cropping).
    
    Args:
        images: List of image file paths.
        annotations: List of mask file paths.
        output_size: Target (height, width) for resizing.
    """

    def __init__(self, images, annotations, output_size=(256, 256)):
        self.images = images
        self.annotations = annotations
        self.output_size = output_size

    def __getitem__(self, idx: int):
        x, y = self.images[idx], self.annotations[idx]

        # Load image as RGB
        x = np.array(Image.open(x).convert("RGB"))

        # Load mask
        y = np.array(Image.open(y))

        # Ensure mask is single channel
        if len(y.shape) == 3:
            y = y[:, :, 0]

        # Convert mask labels
        y[y == 255] = 1

        # Resize to output size
        x = cv2.resize(x, self.output_size)
        y = cv2.resize(y, self.output_size, interpolation=cv2.INTER_NEAREST)

        # Convert to tensors
        filename = os.path.split(self.images[idx])[-1]
        x_tensor = torch.tensor(
            np.array(x).astype(np.float32).transpose([2, 0, 1])
        )
        y_tensor = torch.tensor(y.astype(np.int64)).long()

        return filename, x_tensor, y_tensor

    def __len__(self):
        return len(self.images)
