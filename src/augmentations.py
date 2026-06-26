"""
Data augmentation utilities for landslide segmentation.

Provides:
    - ``get_train_transforms``  — heavy augmentation pipeline for training.
    - ``get_val_transforms``    — minimal transforms for validation / test.
    - ``cutmix``                — CutMix mixing of two image-mask pairs.

All transform pipelines return an ``albumentations.Compose`` object that
operates on ``image`` (H, W, C) and ``mask`` (H, W) numpy arrays.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

import albumentations as A
from albumentations import (
    Blur,
    CLAHE,
    Compose,
    Emboss,
    GaussNoise,
    HorizontalFlip,
    HueSaturationValue,
    MedianBlur,
    MotionBlur,
    OneOf,
    OpticalDistortion,
    RandomBrightnessContrast,
    RandomRotate90,
    Resize,
    Sharpen,
    Transpose,
    VerticalFlip,
)


# ---------------------------------------------------------------------------
# Transform pipelines
# ---------------------------------------------------------------------------

def get_train_transforms(
    input_size: Tuple[int, int] = (256, 256),
) -> Compose:
    """Return a heavy augmentation pipeline for training.

    Includes geometric transforms (rotation, flips, transpose, optical
    distortion), photometric transforms (CLAHE, sharpen, emboss, brightness/
    contrast, hue/saturation), and noise/blur augmentations.  The pipeline
    finishes with a ``Resize`` to ``input_size``.

    Parameters
    ----------
    input_size : tuple of int
        Target ``(height, width)``.  Default ``(256, 256)``.

    Returns
    -------
    albumentations.Compose
    """
    return Compose(
        [
            RandomRotate90(),
            HorizontalFlip(p=0.5),
            VerticalFlip(p=0.5),
            Transpose(p=0.3),
            OneOf(
                [GaussNoise(), GaussNoise()],
                p=0.2,
            ),
            OneOf(
                [
                    MotionBlur(p=0.2),
                    MedianBlur(blur_limit=3, p=0.1),
                    Blur(blur_limit=3, p=0.1),
                ],
                p=0.2,
            ),
            OpticalDistortion(p=0.3),
            OneOf(
                [
                    CLAHE(clip_limit=2),
                    Sharpen(),
                    Emboss(),
                    RandomBrightnessContrast(),
                ],
                p=0.3,
            ),
            HueSaturationValue(p=0.3),
            Resize(input_size[0], input_size[1]),
        ]
    )


def get_val_transforms(
    input_size: Tuple[int, int] = (256, 256),
) -> Compose:
    """Return a minimal transform pipeline for validation / testing.

    Only resizes the image and mask to ``input_size``.

    Parameters
    ----------
    input_size : tuple of int
        Target ``(height, width)``.  Default ``(256, 256)``.

    Returns
    -------
    albumentations.Compose
    """
    return Compose([Resize(input_size[0], input_size[1])])


# ---------------------------------------------------------------------------
# CutMix
# ---------------------------------------------------------------------------

def cutmix(
    image1: np.ndarray,
    mask1: np.ndarray,
    image2: np.ndarray,
    mask2: np.ndarray,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply CutMix augmentation to two image-mask pairs.

    A random rectangular patch is sampled whose area ratio ``lam`` is
    drawn from ``Beta(alpha, alpha)``.  The patch region of
    ``(image2, mask2)`` replaces the corresponding region in copies of
    ``(image1, mask1)``.

    Parameters
    ----------
    image1 : np.ndarray
        First image, shape ``(H, W, C)`` or ``(H, W)``.
    mask1 : np.ndarray
        First mask, shape ``(H, W)``.
    image2 : np.ndarray
        Second image, same shape as *image1*.
    mask2 : np.ndarray
        Second mask, same shape as *mask1*.
    alpha : float
        Parameter for the symmetric Beta distribution used to sample the
        cut ratio.  Default ``1.0`` (uniform).

    Returns
    -------
    tuple of np.ndarray
        ``(mixed_image, mixed_mask)`` with the same shapes as the inputs.

    Raises
    ------
    ValueError
        If the spatial dimensions of the two image-mask pairs differ.
    """
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]
    if (h1, w1) != (h2, w2):
        raise ValueError(
            f"Spatial dimensions must match: image1 is ({h1}, {w1}) but "
            f"image2 is ({h2}, {w2})."
        )

    # Sample the cut ratio from Beta(alpha, alpha)
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 0.5

    # Compute the bounding box
    cut_h = int(h1 * np.sqrt(1.0 - lam))
    cut_w = int(w1 * np.sqrt(1.0 - lam))

    # Random centre
    cy = np.random.randint(0, h1)
    cx = np.random.randint(0, w1)

    # Clip to image boundaries
    y1 = int(np.clip(cy - cut_h // 2, 0, h1))
    y2 = int(np.clip(cy + cut_h // 2, 0, h1))
    x1 = int(np.clip(cx - cut_w // 2, 0, w1))
    x2 = int(np.clip(cx + cut_w // 2, 0, w1))

    # Mix
    mixed_image = image1.copy()
    mixed_mask = mask1.copy()

    mixed_image[y1:y2, x1:x2] = image2[y1:y2, x1:x2]
    mixed_mask[y1:y2, x1:x2] = mask2[y1:y2, x1:x2]

    return mixed_image, mixed_mask
