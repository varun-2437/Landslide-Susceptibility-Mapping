"""
Training, testing, and data loading utilities for landslide segmentation.

Handles the full training loop with:
- Early stopping based on validation IoU
- Gradient clipping
- Learning rate scheduling
- Per-class metric tracking (TP/TN/FP/FN, F1, IoU)
- Test-Time Augmentation (TTA) for improved inference
- Stochastic Weight Averaging (SWA) for better generalization (NOVEL)
"""

import copy
import os
import time
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from tqdm import tqdm

from dataset import SegmentationDataset, TestDataset
from augmentations import get_train_transforms, get_val_transforms, cutmix
from tta import tta_inference


def model_save(path: str, epoch: int, loss, model_state_dict,
               optimizer_state_dict, **kwargs):
    """Save model checkpoint with metadata."""
    to_save = {
        'epoch': epoch,
        'loss': loss,
        'model_state_dict': model_state_dict,
        'optimizer_state_dict': optimizer_state_dict,
    }
    to_save.update(kwargs)
    ndir, _ = os.path.split(path)
    if ndir and not os.path.exists(ndir):
        os.makedirs(ndir)
    torch.save(to_save, path)


def train_model(model: nn.Module, dataloaders, criterion, optimizer, n_class,
                scheduler=None, num_epochs=25,
                device=torch.device('cpu'), use_cutmix=False,
                use_swa=False, swa_start_epoch_ratio=0.6, swa_lr=5e-5):
    """
    Train a segmentation model with early stopping, gradient clipping, and SWA.
    """
    since = time.time()

    val_acc_history = []
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_iou = 0.0

    # Early stopping
    patience = 8
    counter = 0
    
    # Stochastic Weight Averaging
    if use_swa:
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=swa_lr)
        swa_start = int(num_epochs * swa_start_epoch_ratio)
        print(f"SWA will start at epoch {swa_start}")

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        # TRAIN + VAL
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            tp, tn, fp, fn = [[0. for _ in range(n_class)] for _ in range(4)]
            landslide_union = 0.
            landslide_intersection = 0.

            # LOOP OVER BATCHES
            for names, inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # CutMix augmentation (training only, 50% probability)
                if phase == 'train' and use_cutmix and random.random() > 0.5:
                    batch_size = inputs.size(0)
                    if batch_size > 1:
                        indices = torch.randperm(batch_size)
                        mixed_inputs = inputs.clone()
                        mixed_labels = labels.clone()
                        for i in range(batch_size):
                            j = indices[i].item()
                            img1 = inputs[i].cpu().numpy().transpose(1, 2, 0)
                            mask1 = labels[i].cpu().numpy()
                            img2 = inputs[j].cpu().numpy().transpose(1, 2, 0)
                            mask2 = labels[j].cpu().numpy()
                            mixed_img, mixed_mask = cutmix(img1, mask1, img2, mask2, alpha=1.0)
                            mixed_inputs[i] = torch.tensor(mixed_img.transpose(2, 0, 1)).to(device)
                            mixed_labels[i] = torch.tensor(mixed_mask).long().to(device)
                        inputs = mixed_inputs
                        labels = mixed_labels

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs.data, 1)

                    if phase == 'train':
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

                # STATS
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

                for i in range(n_class):
                    tp[i] += torch.sum((preds == i) & (labels.data == i)).float()
                    tn[i] += torch.sum((preds != i) & (labels.data != i)).float()
                    fp[i] += torch.sum((preds == i) & (labels.data != i)).float()
                    fn[i] += torch.sum((preds != i) & (labels.data == i)).float()

                landslide_intersection += torch.sum((preds == 1) & (labels.data == 1)).float()
                landslide_union += torch.sum((preds == 1) | (labels.data == 1)).float()

            # EPOCH METRICS
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            n_samples = len(dataloaders[phase].dataset) * inputs.size(2) * inputs.size(3)
            epoch_acc = running_corrects.float() / n_samples
            epoch_iou = landslide_intersection / (landslide_union + 1e-8)
            f1_score = [(2 * tp[i] / (2 * tp[i] + fp[i] + fn[i] + 1e-8)).item() for i in range(n_class)]
            accs = [((tp[i] + tn[i]) / n_samples).item() for i in range(n_class)]
            weights = [0.04, 1.0]
            epoch_weighted_acc = (accs[0] * weights[0] + accs[1] * weights[1]) / sum(weights)

            # PRINT
            print(f'{phase} Loss: {epoch_loss:.4f}')
            print(f'Acc: {epoch_acc:.4f}')
            print(f'Weighted Acc {epoch_weighted_acc:.4f}')
            print(f'F1-scores: {f1_score[0]:.3f}/{f1_score[1]:.3f}')
            print(f'Landslide IoU: {epoch_iou:.3f}')
            print()

            # Scheduler step (PolynomialLR expects step every epoch)
            if phase == 'train':
                if use_swa and epoch >= swa_start:
                    swa_model.update_parameters(model)
                    swa_scheduler.step()
                elif scheduler:
                    scheduler.step()

            if phase == 'val' and epoch_weighted_acc > best_acc:
                best_acc = epoch_weighted_acc

            if phase == 'val':
                val_acc_history.append(epoch_loss)
                if epoch_iou > best_iou:
                    best_iou = epoch_iou
                    if not (use_swa and epoch >= swa_start):
                        best_model_wts = copy.deepcopy(model.state_dict())
                    counter = 0
                    print(f'New best IoU: {best_iou:.4f}')
                else:
                    counter += 1
                    print(f'Early stopping counter: {counter}/{patience}')

                if counter >= patience and not (use_swa and epoch >= swa_start):
                    print('\nEarly stopping triggered!')
                    time_elapsed = time.time() - since
                    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
                    print(f'Best val Acc: {best_acc:.4f}')
                    print(f'Best val landslide IoU: {best_iou:.5f}')
                    model.load_state_dict(best_model_wts)
                    return model, val_acc_history

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:.4f}')
    print(f'Best val landslide IoU: {best_iou:.5f}')

    if use_swa:
        print('Updating SWA batch normalization statistics...')
        update_bn(dataloaders['train'], swa_model, device=device)
        return swa_model, val_acc_history
    else:
        model.load_state_dict(best_model_wts)
        return model, val_acc_history


def test_model(model, dataloader, device=torch.device('cpu')):
    since = time.time()
    inputs_list, outputs_list, labels_list = [], [], []
    model.eval()
    for names, inputs, labels in tqdm(dataloader, desc='Testing'):
        inputs, labels = inputs.to(device), labels.to(device)
        inputs_list.append(inputs.cpu().numpy())
        labels_list.append(labels.cpu().numpy())
        with torch.no_grad():
            outputs = model(inputs)
            outputs_list.append(outputs.cpu().numpy())
    time_elapsed = time.time() - since
    print(f'Test complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    return np.concatenate(inputs_list), np.concatenate(labels_list), np.concatenate(outputs_list)


def test_model_tta(model, dataloader, device=torch.device('cpu')):
    since = time.time()
    inputs_list, outputs_list, labels_list = [], [], []
    model.eval()
    for names, inputs, labels in tqdm(dataloader, desc='Testing with Advanced TTA'):
        inputs, labels = inputs.to(device), labels.to(device)
        inputs_list.append(inputs.cpu().numpy())
        labels_list.append(labels.cpu().numpy())
        
        # Use our new tta_inference which returns logit-like averaged outputs
        avg_output = tta_inference(model, inputs, device)
        outputs_list.append(avg_output.cpu().numpy())
        
    time_elapsed = time.time() - since
    print(f'TTA Test complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    return np.concatenate(inputs_list), np.concatenate(labels_list), np.concatenate(outputs_list)


def get_dataloaders(data_path, input_size=(256, 256), batch_size=2):
    train_img_dir = os.path.join(data_path, "train/images")
    train_mask_dir = os.path.join(data_path, "train/masks")
    val_img_dir = os.path.join(data_path, "val/images")
    val_mask_dir = os.path.join(data_path, "val/masks")
    test_img_dir = os.path.join(data_path, "test/images")
    test_mask_dir = os.path.join(data_path, "test/masks")

    def load_paths(img_dir, mask_dir):
        imgs = sorted(os.listdir(img_dir))
        img_paths = np.array([os.path.join(img_dir, f) for f in imgs])
        mask_paths = np.array([os.path.join(mask_dir, f) for f in imgs])
        return img_paths, mask_paths

    train_imgs, train_masks = load_paths(train_img_dir, train_mask_dir)
    val_imgs, val_masks = load_paths(val_img_dir, val_mask_dir)
    test_imgs, test_masks = load_paths(test_img_dir, test_mask_dir)

    train_transform = get_train_transforms(input_size)
    val_transform = get_val_transforms(input_size)

    image_datasets = {
        'train': SegmentationDataset(train_imgs, train_masks, transform=train_transform, input_size=input_size),
        'val': SegmentationDataset(val_imgs, val_masks, transform=val_transform, input_size=input_size),
        'test': TestDataset(test_imgs, test_masks, output_size=input_size),
    }

    data_loaders = {
        phase: DataLoader(
            image_datasets[phase], batch_size=batch_size, shuffle=(phase == 'train'),
            drop_last=False, num_workers=2, pin_memory=True,
        ) for phase in ['train', 'val', 'test']
    }

    return data_loaders