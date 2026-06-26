"""
CBAM-Enhanced DeepLab V3+ for Landslide Semantic Segmentation.

Key Novel Contribution:
    This architecture augments the standard DeepLab V3+ decoder with
    Convolutional Block Attention Modules (CBAM) at TWO critical fusion
    points, enabling the network to learn *what* and *where* to attend
    when combining multi-scale features for landslide boundary delineation.

    Fusion Point 1 — Post-ASPP:
        After the ASPP branches are concatenated and reduced to 256 channels,
        CBAM re-calibrates the fused high-level semantics before upsampling.

    Fusion Point 2 — Post-Decoder Concat:
        After the upsampled ASPP features are concatenated with reduced
        low-level spatial features (304 channels), a second CBAM refines
        the combined representation before the classification head.

Architecture Overview:
    ResNet-50 backbone (ImageNet pretrained)
        ├── layer1 → low-level features (256 ch)
        └── layer4 → high-level features (2048 ch)
                         │
                    ASPP [1, 6, 12, 18] + Global AvgPool
                         │
                    Concat (1280 ch) → 1×1 Conv → 256 ch
                         │
                    ★ CBAM #1 (256 ch)   ← Fusion Point 1
                         │
                    Upsample 4×
                         │
            Concat with reduced low-level (48 ch) → 304 ch
                         │
                    ★ CBAM #2 (304 ch)   ← Fusion Point 2
                         │
                    Classification Head → n_classes
                         │
                    Upsample 4× → input size

References:
    - Chen et al., "Encoder-Decoder with Atrous Separable Convolution
      for Semantic Image Segmentation" (DeepLab V3+), ECCV 2018.
    - Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ---------------------------------------------------------------------------
# CBAM Components
# ---------------------------------------------------------------------------

class ChannelAttention(nn.Module):
    """Channel Attention sub-module of CBAM.

    Applies global max-pool and global avg-pool independently, feeds both
    through a shared two-layer MLP, and combines them with a sigmoid gate.

    Args:
        channels: Number of input channels.
        reduction: Channel reduction ratio for the bottleneck MLP.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // reduction, 1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            Channel-attended tensor: (B, C, H, W)
        """
        # (B, C, 1, 1)
        avg_out = self.shared_mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.shared_mlp(F.adaptive_max_pool2d(x, 1))
        # (B, C, 1, 1) → broadcast multiply
        scale = torch.sigmoid(avg_out + max_out)
        return x * scale


class SpatialAttention(nn.Module):
    """Spatial Attention sub-module of CBAM.

    Computes channel-wise max and mean over the channel dimension, concatenates
    them, and applies a 7×7 convolution followed by a sigmoid gate.

    Args:
        kernel_size: Convolution kernel size (default 7, must be odd).
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            Spatially-attended tensor: (B, C, H, W)
        """
        # (B, 1, H, W)
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True).values
        # (B, 2, H, W) → (B, 1, H, W)
        scale = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * scale


class CBAM(nn.Module):
    """Convolutional Block Attention Module.

    Sequentially applies channel attention then spatial attention
    (multiplicative gating at each step).

    Args:
        channels: Number of input/output channels.
        reduction: Reduction ratio for channel attention MLP.
        spatial_kernel_size: Kernel size for spatial attention conv.
    """

    def __init__(self, channels: int, reduction: int = 16,
                 spatial_kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention(spatial_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            Attention-refined tensor: (B, C, H, W) — same shape as input.
        """
        x = self.channel_attn(x)  # (B, C, H, W)
        x = self.spatial_attn(x)  # (B, C, H, W)
        return x


# ---------------------------------------------------------------------------
# ASPP (Atrous Spatial Pyramid Pooling)
# ---------------------------------------------------------------------------

class ASPPModule(nn.Module):
    """Single ASPP branch: atrous conv → BN → ReLU.

    For dilation=1 this becomes a standard 1×1 convolution.

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count.
        dilation: Atrous dilation rate.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 dilation: int) -> None:
        super().__init__()
        kernel_size = 1 if dilation == 1 else 3
        padding = 0 if dilation == 1 else dilation
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=kernel_size, stride=1,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling block.

    Four parallel atrous convolutions at the specified dilation rates plus a
    global-average-pooling branch, concatenated and projected back to
    ``out_channels``.

    Args:
        in_channels: Input channel count (e.g. 2048 from ResNet layer4).
        out_channels: Output channel count (typically 256).
        dilations: Sequence of four dilation rates.
    """

    def __init__(self, in_channels: int, out_channels: int = 256,
                 dilations: Tuple[int, ...] = (1, 6, 12, 18)) -> None:
        super().__init__()
        self.branches = nn.ModuleList([
            ASPPModule(in_channels, out_channels, d) for d in dilations
        ])
        # Image-level (global context) branch
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        # Fuse: 5 branches × out_channels → out_channels
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_channels, H, W)
        Returns:
            (B, out_channels, H, W)
        """
        branch_outs = [branch(x) for branch in self.branches]
        # Global pool branch — upsample to spatial size of other branches
        gp = self.global_pool(x)                         # (B, 256, 1, 1)
        gp = F.interpolate(gp, size=branch_outs[0].shape[2:],
                           mode='bilinear', align_corners=True)  # (B, 256, H, W)
        branch_outs.append(gp)
        # (B, 256*5, H, W) → (B, 256, H, W)
        return self.project(torch.cat(branch_outs, dim=1))


# ---------------------------------------------------------------------------
# AttentionDeepLabV3Plus
# ---------------------------------------------------------------------------

class AttentionDeepLabV3Plus(nn.Module):
    """CBAM-enhanced DeepLab V3+ with a ResNet-50 backbone.

    This model inserts Convolutional Block Attention Modules at two decoder
    fusion points to improve landslide segmentation accuracy:

    1. **Post-ASPP CBAM** — refines the 256-channel ASPP output before
       upsampling and concatenation with low-level features.
    2. **Post-Concat CBAM** — refines the 304-channel fused representation
       (256 upsampled ASPP + 48 reduced low-level) before the final
       classification head.

    Args:
        n_classes: Number of output semantic classes (default 2: background +
            landslide).
        output_stride: Backbone output stride, must be 16 (controls ASPP
            dilation rates).
        pretrained_backbone: If ``True``, initialise the ResNet-50 backbone
            with ImageNet weights.
    """

    def __init__(self, n_classes: int = 2, output_stride: int = 16,
                 pretrained_backbone: bool = True) -> None:
        super().__init__()

        if output_stride not in (8, 16):
            raise ValueError(f"output_stride must be 8 or 16, got {output_stride}")

        # ---- Backbone: ResNet-50 ----
        weights = models.ResNet50_Weights.DEFAULT if pretrained_backbone else None
        resnet = models.resnet50(weights=weights)

        # Stem: conv1 → bn1 → relu → maxpool
        self.stem = nn.Sequential(
            resnet.conv1,   # 3 → 64, stride 2
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,  # stride 2  →  /4
        )
        # Low-level features: 256 channels, /4 spatial resolution
        self.layer1 = resnet.layer1  # 64 → 256, /4
        # Intermediate layers
        self.layer2 = resnet.layer2  # 256 → 512, /8
        self.layer3 = resnet.layer3  # 512 → 1024, /16
        # High-level features: 2048 channels, /16 spatial resolution
        self.layer4 = resnet.layer4  # 1024 → 2048, /16

        # If output_stride == 8 we'd need to dilate layer3/4, but for the
        # default OS=16 the vanilla ResNet strides are already correct.

        # ---- ASPP ----
        if output_stride == 16:
            aspp_dilations = (1, 6, 12, 18)
        else:  # output_stride == 8
            aspp_dilations = (1, 12, 24, 36)

        self.aspp = ASPP(in_channels=2048, out_channels=256,
                         dilations=aspp_dilations)

        # ★ Fusion Point 1: CBAM after ASPP (256 channels)
        self.cbam_aspp = CBAM(channels=256, reduction=16)

        # ---- Decoder ----
        # Reduce low-level features: 256 → 48 (standard DeepLab V3+ choice)
        self.low_level_conv = nn.Sequential(
            nn.Conv2d(256, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        # ★ Fusion Point 2: CBAM after concat (256 + 48 = 304 channels)
        self.cbam_decoder = CBAM(channels=304, reduction=16)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, n_classes, kernel_size=1, stride=1),
        )

        self._init_decoder_weights()

    # ----- forward -----

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            Logits of shape (B, n_classes, H, W), same spatial size as input.
        """
        input_size = x.shape[2:]  # (H, W)

        # ---- Encoder ----
        x = self.stem(x)            # (B,  64, H/4,  W/4)
        low_level = self.layer1(x)  # (B, 256, H/4,  W/4)  ← low-level features
        x = self.layer2(low_level)  # (B, 512, H/8,  W/8)
        x = self.layer3(x)          # (B, 1024, H/16, W/16)
        x = self.layer4(x)          # (B, 2048, H/16, W/16) ← high-level features

        # ---- ASPP ----
        x = self.aspp(x)            # (B, 256, H/16, W/16)

        # ★ CBAM #1 — refine ASPP output
        x = self.cbam_aspp(x)       # (B, 256, H/16, W/16)

        # ---- Decoder ----
        # Upsample ASPP features to low-level resolution (/4)
        x = F.interpolate(x, size=low_level.shape[2:],
                          mode='bilinear', align_corners=True)  # (B, 256, H/4, W/4)

        # Reduce low-level features
        low_level = self.low_level_conv(low_level)              # (B, 48, H/4, W/4)

        # Concatenate
        x = torch.cat([x, low_level], dim=1)                   # (B, 304, H/4, W/4)

        # ★ CBAM #2 — refine fused decoder features
        x = self.cbam_decoder(x)                                # (B, 304, H/4, W/4)

        # Classification
        x = self.classifier(x)                                  # (B, n_classes, H/4, W/4)

        # Upsample to original input size
        x = F.interpolate(x, size=input_size,
                          mode='bilinear', align_corners=True)  # (B, n_classes, H, W)
        return x

    # ----- weight init -----

    def _init_decoder_weights(self) -> None:
        """Kaiming-initialise all decoder / ASPP / CBAM parameters.

        Backbone weights are left as-is (ImageNet pretrained).
        """
        decoder_modules = [
            self.aspp, self.cbam_aspp, self.low_level_conv,
            self.cbam_decoder, self.classifier,
        ]
        for module in decoder_modules:
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                           nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    # ----- utilities -----

    def get_backbone_params(self):
        """Yield backbone parameters (for lower learning rate)."""
        for module in [self.stem, self.layer1, self.layer2,
                       self.layer3, self.layer4]:
            yield from module.parameters()

    def get_decoder_params(self):
        """Yield decoder/ASPP/CBAM parameters (for higher learning rate)."""
        for module in [self.aspp, self.cbam_aspp, self.low_level_conv,
                       self.cbam_decoder, self.classifier]:
            yield from module.parameters()


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AttentionDeepLabV3Plus(n_classes=2, output_stride=16,
                                   pretrained_backbone=False).to(device)

    # Batch of 2, RGB, 256×256
    dummy = torch.randn(2, 3, 256, 256, device=device)
    out = model(dummy)

    print(f"Input  shape: {dummy.shape}")   # (2, 3, 256, 256)
    print(f"Output shape: {out.shape}")     # (2, 2, 256, 256)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters:   {n_params:.2f}M")

    assert out.shape == (2, 2, 256, 256), \
        f"Expected (2, 2, 256, 256), got {out.shape}"
    print("✓ Smoke test passed.")
