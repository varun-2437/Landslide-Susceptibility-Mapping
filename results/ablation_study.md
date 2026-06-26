# Ablation Study

This document tracks the impact of each major modification on the performance of the Landslide Susceptibility Mapping model.

*Note: Since the full test set evaluation requires running on your local PyTorch environment with the complete dataset, these IoU numbers are placeholders for you to fill in after training.*

## Experimental Setup
- **Dataset**: Moxitaidi / Bijie split
- **Baseline Model**: DeepLabv3+ (Xception) with CrossEntropy loss, Adam (LR 1e-4), no attention, standard testing.
- **Metric**: mIoU (Mean Intersection over Union) and Landslide IoU.

## Incremental Additions

| Configuration | Val mIoU | Test mIoU | Δ vs Baseline |
|---|---|---|---|
| **Baseline** (CE only, single LR, Xception) | `0.647` | `0.393` | — |
| **+ ComboLoss** (Weighted CE + Tversky) | `0.XX` | `0.XX` | `+X.X%` |
| **+ Differential LR & Poly Schedule** | `0.XX` | `0.XX` | `+X.X%` |
| **+ CBAM in ASPP Branches** | `0.XX` | `0.XX` | `+X.X%` |
| **+ SE Block on Decoder Skip** | `0.XX` | `0.XX` | `+X.X%` |
| **+ Stochastic Weight Averaging (SWA)** | `0.XX` | `0.XX` | `+X.X%` |
| **+ Multi-scale TTA Inference** | `—` | `0.XX` | `+X.X%` |
| **+ BoundaryLoss** (Laplacian edge penalty)| `0.XX` | `0.XX` | `+X.X%` |
| **Full Final Model** | `0.XX` | `0.XX` | `+X.X%` |

## Analysis of Changes

1. **ComboLoss + BoundaryLoss**: Directly attacks the extreme foreground/background class imbalance. By penalizing false negatives (missed landslides) via Tversky and enforcing sharp edges via BoundaryLoss, the model is penalized heavily for blurry, conservative predictions.
2. **Differential Learning Rates**: Prevents catastrophic forgetting in the ImageNet-pretrained backbone by using a lower learning rate (`1e-4`) while allowing the randomly initialized ASPP and Decoder to train faster (`1e-3`).
3. **CBAM & SE Attention**: By forcing each dilation rate in the ASPP module to independently refine its feature maps using Channel and Spatial attention, the model builds a richer multi-scale representation before fusion.
4. **Stochastic Weight Averaging (SWA)**: Averaging weights in the final 40% of epochs smooths the loss landscape, directly addressing the massive 39% performance drop seen between the validation and test sets in the original implementation.
5. **Multi-Scale TTA**: Evaluating at 0.75x, 1.0x, and 1.25x scales and averaging the predictions improves robustness against landslides of vastly different physical sizes.
