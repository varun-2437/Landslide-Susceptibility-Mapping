"""
Loss functions for landslide segmentation.

Provides:
    - TverskyLoss: Asymmetric loss penalising false negatives (missed landslides).
    - BoundaryLoss: Edge-aware loss using a Laplacian kernel to enforce sharp boundaries.
    - ComboLoss: Weighted combination of CrossEntropyLoss, TverskyLoss, and BoundaryLoss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TverskyLoss(nn.Module):
    """
    Tversky Loss for binary segmentation.
    Penalizes false negatives (missed landslides) more heavily when alpha > beta.
    
    alpha: weight of false negatives (FN)
    beta: weight of false positives (FP)
    """
    def __init__(self, alpha=0.7, beta=0.3):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, pred, target):
        # pred: (B, C, H, W) logits
        # target: (B, H, W) class indices
        pred_prob = torch.softmax(pred, dim=1)[:, 1]  # Probabilities of class 1 (landslide)
        target_float = (target == 1).float()
        
        tp = (pred_prob * target_float).sum()
        fn = ((1 - pred_prob) * target_float).sum()
        fp = (pred_prob * (1 - target_float)).sum()
        
        tversky = (tp + 1e-5) / (tp + self.alpha * fn + self.beta * fp + 1e-5)
        return 1 - tversky


class BoundaryLoss(nn.Module):
    """
    Penalizes predictions that miss landslide boundaries.
    Uses a Laplacian kernel to detect edges in both prediction and ground truth.
    """
    def __init__(self):
        super().__init__()
        # Laplacian kernel to detect edges
        self.laplacian = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.laplacian.weight.data = torch.tensor(
            [[[[0, 1, 0], [1, -4, 1], [0, 1, 0]]]], dtype=torch.float32
        )
        self.laplacian.weight.requires_grad = False
        
    def forward(self, pred, target):
        # pred: (B, C, H, W) logits
        # target: (B, H, W) class indices
        pred_prob = torch.softmax(pred, dim=1)[:, 1:2]  # Keep channel dim (B, 1, H, W)
        target_float = (target == 1).unsqueeze(1).float()
        
        # Move laplacian weights to same device as input
        self.laplacian.weight.data = self.laplacian.weight.data.to(pred.device)
        
        # Extract boundaries
        pred_boundary = torch.abs(self.laplacian(pred_prob))
        target_boundary = torch.abs(self.laplacian(target_float))
        
        # Penalize boundary disagreement
        return F.mse_loss(pred_boundary, target_boundary)


class ComboLoss(nn.Module):
    """
    Combines Weighted CrossEntropy, TverskyLoss, and BoundaryLoss.
    L = ce_weight * CE + tversky_weight * TverskyLoss + boundary_weight * BoundaryLoss
    """
    def __init__(self, class_weights=None, alpha=0.7, beta=0.3, ce_weight=0.4, tversky_weight=0.4, boundary_weight=0.2):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.tversky = TverskyLoss(alpha=alpha, beta=beta)
        self.boundary = BoundaryLoss()
        
        self.ce_weight = ce_weight
        self.tversky_weight = tversky_weight
        self.boundary_weight = boundary_weight
        
    def forward(self, pred, target):
        # Move class weights to correct device if necessary
        if self.ce.weight is not None and self.ce.weight.device != pred.device:
            self.ce.weight = self.ce.weight.to(pred.device)
            
        ce_loss = self.ce(pred, target)
        tv_loss = self.tversky(pred, target)
        bd_loss = self.boundary(pred, target)
        
        return self.ce_weight * ce_loss + self.tversky_weight * tv_loss + self.boundary_weight * bd_loss
