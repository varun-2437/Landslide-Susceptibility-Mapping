"""
Main entry point for landslide susceptibility mapping.

Supports training, testing (with optional TTA), evaluation, and visualization
of semantic segmentation models for landslide detection.

This version uses a YAML configuration file to define all hyper-parameters.
"""

import argparse
import os
import sys

import numpy as np
import torch
import yaml
from torch import nn, optim
from torch.optim.lr_scheduler import PolynomialLR

from evaluate import modeleval
from losses import ComboLoss
from models import get_model
from models.deeplab3plus import get_1x_lr_params, get_10x_lr_params
from plot import plot
from utils import train_model, test_model, test_model_tta, model_save, get_dataloaders


def do_train(model_ft, model_name, cfg, data_loaders, on_device):
    """Configure and run the training loop using config parameters."""
    
    # 1. Differential Learning Rates
    # 1x for backbone, 10x for ASPP/Decoder
    lr_backbone = float(cfg['training'].get('lr_backbone', 1e-4))
    lr_head = float(cfg['training'].get('lr_head', 1e-3))
    weight_decay = float(cfg['training'].get('weight_decay', 1e-4))
    n_epochs = int(cfg['training'].get('max_epochs', 40))
    
    # Try to use differential LR if the model supports it, else fallback
    try:
        optimizer_ft = optim.AdamW([
            {'params': get_1x_lr_params(model_ft), 'lr': lr_backbone},
            {'params': get_10x_lr_params(model_ft), 'lr': lr_head},
        ], weight_decay=weight_decay)
        print("Using Differential Learning Rates (AdamW).")
    except Exception as e:
        print(f"Differential LR failed ({e}). Using standard AdamW.")
        optimizer_ft = optim.AdamW(model_ft.parameters(), lr=lr_backbone, weight_decay=weight_decay)

    # 2. Polynomial LR Schedule
    scheduler = PolynomialLR(optimizer_ft, total_iters=n_epochs, power=0.9)

    # 3. ComboLoss (CE + Tversky + Boundary)
    cw = cfg['training'].get('class_weights', [1.0, 2.0])
    class_weights = torch.tensor(cw, dtype=torch.float32)
    
    criterion = ComboLoss(
        class_weights=class_weights,
        alpha=cfg['loss'].get('alpha', 0.7),
        beta=cfg['loss'].get('beta', 0.3),
        ce_weight=cfg['loss'].get('ce_weight', 0.4),
        tversky_weight=cfg['loss'].get('tversky_weight', 0.4),
        boundary_weight=cfg['loss'].get('boundary_weight', 0.2),
    )

    # 4. SWA configuration
    use_swa = cfg['training'].get('use_swa', True)
    swa_start_epoch_ratio = cfg['training'].get('swa_start_epoch_ratio', 0.6)
    swa_lr = float(cfg['training'].get('swa_lr', 5e-5))

    # 5. Train
    model_ft, hist = train_model(
        model_ft, data_loaders, criterion, optimizer_ft,
        n_class=cfg['model']['n_classes'],
        scheduler=scheduler,
        num_epochs=n_epochs,
        device=on_device,
        use_cutmix=cfg['data'].get('use_cutmix', False),
        use_swa=use_swa,
        swa_start_epoch_ratio=swa_start_epoch_ratio,
        swa_lr=swa_lr
    )

    # 6. Save final/best model
    model_save(
        f'data/models/{model_name}.pth',
        n_epochs,
        hist[-1] if hist else 0.0,
        model_ft.state_dict(),
        optimizer_ft.state_dict(),
    )

    return model_ft


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Landslide Susceptibility Mapping')
    parser.add_argument('--mode', default='train', type=str, choices=['train', 'test', 'plot', 'eval', 'all'])
    parser.add_argument('--config', default='configs/train_config.yaml', type=str, help='Path to YAML config file')
    parser.add_argument('--cuda', default=0, type=int, help='GPU device index')
    
    args = parser.parse_args()
    
    # Load config
    cfg = load_config(args.config)
    
    # Setup
    n_epochs = cfg['training']['max_epochs']
    model_type = cfg['model']['name']
    n_classes = cfg['model']['n_classes']
    batch_size = cfg['data']['batch_size']
    data_path = cfg['data']['path']
    input_size = tuple(cfg['data'].get('input_size', [256, 256]))

    model_ft = get_model(model_type, n_classes=n_classes)

    model_name = f"{model_type}_{batch_size}_{cfg['training']['lr_backbone']}_{n_epochs}"

    on_device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {on_device}')
    model_ft = model_ft.to(on_device)

    os.makedirs('data/models', exist_ok=True)
    os.makedirs('data/results', exist_ok=True)
    os.makedirs('data/evals', exist_ok=True)

    if args.mode == 'train':
        data_loaders = get_dataloaders(data_path=data_path, input_size=input_size, batch_size=batch_size)
        do_train(model_ft, model_name, cfg, data_loaders, on_device)
        print(f'\nModel saved to: data/models/{model_name}.pth')
        sys.exit(0)

    elif args.mode == 'test':
        checkpoint = torch.load(f'data/models/{model_name}.pth', map_location=on_device)
        model_ft.load_state_dict(checkpoint['model_state_dict'])
        data_loaders = get_dataloaders(data_path=data_path, input_size=input_size, batch_size=batch_size)

        if cfg['testing'].get('use_tta', True):
            print('Using Test-Time Augmentation...')
            inputs, labels, outputs = test_model_tta(model_ft, data_loaders['test'], device=on_device)
        else:
            inputs, labels, outputs = test_model(model_ft, data_loaders['test'], device=on_device)

        np.savez(f'data/results/{model_name}.npz', inputs=inputs, labels=labels, outputs=outputs)
        print(f'\nResults saved to: data/results/{model_name}.npz')
        sys.exit(0)

    elif args.mode == 'plot':
        plot(model_name)

    elif args.mode == 'eval':
        modeleval(model_name, var='test')

    elif args.mode == 'all':
        data_loaders = get_dataloaders(data_path=data_path, input_size=input_size, batch_size=batch_size)
        model_ft = do_train(model_ft, model_name, cfg, data_loaders, on_device)

        if cfg['testing'].get('use_tta', True):
            inputs, labels, outputs = test_model_tta(model_ft, data_loaders['test'], device=on_device)
        else:
            inputs, labels, outputs = test_model(model_ft, data_loaders['test'], device=on_device)

        np.savez(f'data/results/{model_name}.npz', inputs=inputs, labels=labels, outputs=outputs)

        with open(f'data/evals/{model_name}.txt', 'w') as f:
            f.write(model_name + '\n')
            modeleval(model_name, var='test', f=f)

        plot(model_name)
        sys.exit(0)
