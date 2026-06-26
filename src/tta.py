import torch
import torch.nn.functional as F

def tta_inference(model, image, device):
    """
    Multi-scale + flip TTA for robust predictions.
    
    Args:
        model: The trained segmentation model.
        image: A single image tensor of shape (1, C, H, W) or batched (B, C, H, W).
        device: Torch device.
        
    Returns:
        Averaged prediction tensor of shape (B, num_classes, H, W)
    """
    model.eval()
    predictions = []
    
    with torch.no_grad():
        # 1. Original
        predictions.append(model(image.to(device)))
        
        # 2. Horizontal flip
        flipped = torch.flip(image, dims=[-1])
        pred_flip = model(flipped.to(device))
        predictions.append(torch.flip(pred_flip, dims=[-1]))
        
        # 3. Vertical flip
        vflipped = torch.flip(image, dims=[-2])
        pred_vflip = model(vflipped.to(device))
        predictions.append(torch.flip(pred_vflip, dims=[-2]))
        
        # 4. Multi-scale (0.75, 1.25)
        for scale in [0.75, 1.25]:
            h, w = image.shape[-2:]
            scaled = F.interpolate(image, scale_factor=scale, mode='bilinear', align_corners=True)
            pred_scaled = model(scaled.to(device))
            pred_resized = F.interpolate(pred_scaled, size=(h, w), mode='bilinear', align_corners=True)
            predictions.append(pred_resized)
    
    # Average all predictions
    return torch.stack(predictions).mean(dim=0)
