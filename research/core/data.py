# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:33:49 2026

@author: Phillip
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from .config import cfg


# ----------------------------
# Noise Transform
# ----------------------------
class AddGaussianNoise:
    def __init__(self, std=0.05, prob=0.5):
        self.std = std
        self.prob = prob

    def __call__(self, tensor):
        if torch.rand(1).item() < self.prob:
            noise = torch.randn_like(tensor) * self.std
            return torch.clamp(tensor + noise, 0.0, 1.0)
        return tensor


# ----------------------------
# Data Loaders
# ----------------------------
def get_dataloaders(cfg, use_noise: bool = False):
    base_transform = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor()
    ])

    if use_noise:
        train_transform = transforms.Compose([
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            AddGaussianNoise(cfg.noise_std, cfg.noise_prob)
        ])
    else:
        train_transform = base_transform

    train_dataset = datasets.ImageFolder(
        root=cfg.data_dir / "train",
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        root=cfg.data_dir / "val",
        transform=base_transform
    )

    test_dataset = datasets.ImageFolder(
        root=cfg.data_dir / "test",
        transform=base_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader