# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:34:06 2026

@author: Phillip
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class TeacherDenseNet(nn.Module):
    """
    DenseNet teacher with access to pooled penultimate features.
    """
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.backbone = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        features = self.backbone.features(x)
        features = F.relu(features, inplace=True)
        pooled = F.adaptive_avg_pool2d(features, (1, 1)).view(features.size(0), -1)
        logits = self.backbone.classifier(pooled)
        return logits, pooled


class StudentCNN(nn.Module):
    """
    Smaller student model that returns a compact feature vector.
    """
    def __init__(self, num_classes: int = 2, feat_dim: int = 256):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 224 -> 112

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112 -> 56

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 56 -> 28

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.feat_proj = nn.Linear(256, feat_dim)
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)     # [B, 256]
        feat = self.feat_proj(x)      # [B, feat_dim]
        logits = self.classifier(feat)
        return logits, feat


class FeatureAdapter(nn.Module):
    """
    Align student features to teacher feature size.
    Teacher DenseNet121 pooled features are 1024-d.
    """
    def __init__(self, student_dim: int = 256, teacher_dim: int = 1024):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(student_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, teacher_dim)
        )

    def forward(self, x):
        return self.adapter(x)