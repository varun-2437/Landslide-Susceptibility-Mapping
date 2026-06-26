"""
Visualization module for landslide segmentation results.

Generates prediction visualizations with:
- Original image with crop region outlined
- Ground truth segmentation map
- Predicted segmentation map
- Landslide probability heatmap
- CRF-refined prediction (optional, requires pydensecrf)
"""

import os

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm


def image_dcrf(unary: np.ndarray, image: np.ndarray,
               n_classes: int) -> np.ndarray:
    """Apply DenseCRF post-processing to refine segmentation boundaries.
    
    Args:
        unary: Normalized output probabilities, shape (H, W, C).
        image: RGB image, shape (H, W, 3), uint8.
        n_classes: Number of segmentation classes.
    
    Returns:
        Refined prediction map, shape (H, W).
    """
    try:
        from pydensecrf import densecrf as dcrf
    except ImportError:
        print("pydensecrf not installed, skipping CRF refinement.")
        return None

    unary = -np.log(unary + 1e-8)
    unary = unary.transpose(2, 1, 0)
    w, h, c = unary.shape
    unary = unary.transpose(2, 0, 1).reshape(n_classes, -1)
    unary = np.ascontiguousarray(unary)

    d = dcrf.DenseCRF2D(w, h, n_classes)
    d.setUnaryEnergy(unary)
    d.addPairwiseBilateral(
        sxy=10, srgb=13,
        rgbim=np.ascontiguousarray(image),
        compat=4
    )

    q = d.inference(5)
    return np.argmax(q, axis=0).reshape(w, h).transpose(1, 0)


def decode_segmap(seg_map: np.ndarray) -> Image.Image:
    """Convert a segmentation label map to a color-coded RGB image.
    
    Args:
        seg_map: Integer label map, shape (H, W).
    
    Returns:
        PIL Image with color-coded segmentation.
    """
    n_classes = seg_map.max() + 1
    h, w = seg_map.shape

    # Color palette: black=background, red=landslide
    colors = [
        np.array([0, 0, 0]),       # Background
        np.array([255, 0, 0]),     # Landslide
        np.array([0, 255, 0]),     # Extra class 1
        np.array([0, 0, 255]),     # Extra class 2
    ]

    decoded = np.zeros((h, w, 3), dtype=np.uint8)
    for label in range(min(n_classes, len(colors))):
        decoded[seg_map == label] = colors[label]

    return Image.fromarray(decoded, 'RGB')


def plot(model_name):
    """
    Generate visualization outputs for a trained model's predictions.
    
    Loads the saved .npz results and creates for each test image:
    - Original image with crop bounding box
    - Ground truth segmentation overlay
    - Predicted segmentation overlay
    - Landslide probability heatmap
    - CRF-refined prediction (if pydensecrf available)
    
    Args:
        model_name: Name stem for results file and output directory.
    """
    plot_save_dir = f'data/plots/results-{model_name}'
    if not os.path.exists(plot_save_dir):
        os.makedirs(plot_save_dir)

    results = np.load(f'data/results/{model_name}.npz')
    inputs, labels, outputs = results['inputs'], results['labels'], results['outputs']
    del results

    for idx, image in tqdm(enumerate(inputs), total=len(inputs), desc='Plotting'):
        image = image.transpose([1, 2, 0])  # CHW -> HWC
        output = outputs[idx]
        target = labels[idx]

        # Softmax normalization
        normalized_output = np.exp(output) / np.sum(np.exp(output), axis=0)

        # Convert to PIL for drawing
        image_clipped = np.clip(image, 0, 255).astype(np.uint8)
        image_pil = Image.fromarray(image_clipped, 'RGB')
        prediction = np.argmax(output, axis=0)
        landslide_prob = normalized_output[1]

        # Draw crop bounding box on image
        iw, ih, _ = np.array(image_pil).shape
        n_classes, tw, th = output.shape
        left = (iw - tw) / 2
        top = (ih - th) / 2
        right = (iw + tw) / 2
        bottom = (ih + th) / 2

        draw = ImageDraw.Draw(image_pil)
        draw.rectangle(
            [(left, top), (right, bottom)],
            outline=(255, 0, 0), width=2
        )
        del draw

        # Generate visualizations
        target_map = decode_segmap(target)
        prediction_map = decode_segmap(prediction)

        landslide_heatmap = np.stack(
            [landslide_prob * 255] * 3, axis=-1
        ).astype(np.uint8)
        landslide_pil = Image.fromarray(landslide_heatmap, 'RGB')

        # Save all outputs
        image_pil.save(os.path.join(plot_save_dir, f'{idx}-image.png'))
        target_map.save(os.path.join(plot_save_dir, f'{idx}-target.png'))
        prediction_map.save(os.path.join(plot_save_dir, f'{idx}-prediction.png'))
        landslide_pil.save(os.path.join(plot_save_dir, f'{idx}-landslide.png'))

        # CRF refinement (optional)
        try:
            crf_mask = image_dcrf(
                normalized_output,
                np.array(image_pil)[int(left):int(right), int(top):int(bottom)],
                n_classes
            )
            if crf_mask is not None:
                crf_map = decode_segmap(crf_mask)
                crf_map.save(
                    os.path.join(plot_save_dir, f'{idx}-crf.png')
                )
        except Exception:
            pass