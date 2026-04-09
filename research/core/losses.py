# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:35:05 2026

@author: Phillip
"""

import torch
import torch.nn.functional as F


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute batch accuracy from raw logits.
    """
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct / total


def kd_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float
) -> torch.Tensor:
    """
    Standard knowledge distillation KL loss.

    student_logits: raw student outputs
    teacher_logits: raw teacher outputs
    temperature: softening temperature
    """
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)

    loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    loss = loss * (temperature ** 2)
    return loss


def feature_distillation_loss(
    student_feat_aligned: torch.Tensor,
    teacher_feat: torch.Tensor
) -> torch.Tensor:
    """
    Feature matching loss between aligned student features and teacher features.

    Both are L2-normalized before MSE to stabilize the comparison.
    """
    student_norm = F.normalize(student_feat_aligned, p=2, dim=1)
    teacher_norm = F.normalize(teacher_feat, p=2, dim=1)
    return F.mse_loss(student_norm, teacher_norm)