"""
Model registry for Landslide Susceptibility Mapping.

Available models:
    - ``attention_deeplabv3plus``: CBAM-enhanced DeepLab V3+ (ResNet-50 backbone)
    - ``deeplabv3plus``: Original DeepLab V3+ (Xception backbone)
"""

from models.attention_deeplabv3plus import AttentionDeepLabV3Plus
from models.deeplab3plus import DeepLabv3_plus


def get_model(model_name: str, n_classes: int = 2, **kwargs):
    """Factory function to get a model by name.

    Args:
        model_name: Key identifying the model architecture.
        n_classes: Number of output semantic classes.
        **kwargs: Additional keyword arguments forwarded to the model
            constructor.

    Returns:
        An instantiated ``nn.Module``.

    Raises:
        ValueError: If *model_name* is not in the registry.
    """
    models = {
        'attention_deeplabv3plus': AttentionDeepLabV3Plus,
        'deeplabv3plus': DeepLabv3_plus,
    }
    if model_name not in models:
        raise ValueError(
            f'Unknown model: {model_name}. Available: {list(models.keys())}'
        )
    return models[model_name](n_classes=n_classes, **kwargs)
