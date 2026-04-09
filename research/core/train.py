# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:35:25 2026

@author: Phillip
"""

import copy
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim

from .losses import (
    accuracy_from_logits,
    kd_kl_loss,
    feature_distillation_loss,
)


def evaluate(
    model: nn.Module,
    dataloader,
    device: str,
    return_loss: bool = False,
    criterion: Optional[nn.Module] = None,
):
    """
    Generic evaluation helper.

    If return_loss=True, criterion must be provided.
    """
    model.eval()

    total_acc = 0.0
    total_loss = 0.0
    n_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            output = model(images)
            logits = output[0] if isinstance(output, tuple) else output

            batch_size = labels.size(0)
            acc = accuracy_from_logits(logits, labels)

            total_acc += acc * batch_size
            n_samples += batch_size

            if return_loss and criterion is not None:
                loss = criterion(logits, labels)
                total_loss += loss.item() * batch_size

    avg_acc = total_acc / n_samples

    if return_loss and criterion is not None:
        avg_loss = total_loss / n_samples
        return avg_loss, avg_acc

    return avg_acc


def train_teacher(
    model: nn.Module,
    train_loader,
    val_loader,
    cfg,
) -> Tuple[nn.Module, Dict[str, list]]:
    """
    Train the DenseNet teacher.
    """
    device = cfg.device
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg.teacher_lr,
        weight_decay=cfg.weight_decay
    )

    best_val_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    print("\n=== TRAINING TEACHER ===")
    for epoch in range(cfg.teacher_epochs):
        model.train()

        running_loss = 0.0
        running_acc = 0.0
        n_samples = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            logits, _ = model(images)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            running_acc += accuracy_from_logits(logits, labels) * batch_size
            n_samples += batch_size

        train_loss = running_loss / n_samples
        train_acc = running_acc / n_samples

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            device,
            return_loss=True,
            criterion=criterion
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{cfg.teacher_epochs} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    print(f"\nBest teacher val acc: {best_val_acc:.4f}")
    return model, history


def train_student_supervised(
    student: nn.Module,
    train_loader,
    val_loader,
    cfg,
) -> Tuple[nn.Module, Dict[str, list]]:
    """
    Train the student baseline using hard labels only.
    """
    device = cfg.device
    student = student.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        student.parameters(),
        lr=cfg.student_lr,
        weight_decay=cfg.weight_decay
    )

    best_val_acc = 0.0
    best_state = copy.deepcopy(student.state_dict())

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    print("\n=== TRAINING STUDENT BASELINE (SUPERVISED ONLY) ===")
    for epoch in range(cfg.student_epochs):
        student.train()

        running_loss = 0.0
        running_acc = 0.0
        n_samples = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            logits, _ = student(images)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            running_acc += accuracy_from_logits(logits, labels) * batch_size
            n_samples += batch_size

        train_loss = running_loss / n_samples
        train_acc = running_acc / n_samples

        val_loss, val_acc = evaluate(
            student,
            val_loader,
            device,
            return_loss=True,
            criterion=criterion
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{cfg.student_epochs} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(student.state_dict())

    student.load_state_dict(best_state)

    print(f"Best baseline student val acc: {best_val_acc:.4f}")
    return student, history


def train_student_with_distillation(
    teacher: nn.Module,
    student: nn.Module,
    feature_adapter: Optional[nn.Module],
    train_loader,
    val_loader,
    cfg,
) -> Tuple[nn.Module, Optional[nn.Module], Dict[str, list]]:
    """
    Train the student with standard KD:
    - hard loss
    - soft KL loss
    - optional feature loss
    """
    device = cfg.device
    teacher = teacher.to(device)
    student = student.to(device)

    if feature_adapter is not None:
        feature_adapter = feature_adapter.to(device)
        params = list(student.parameters()) + list(feature_adapter.parameters())
    else:
        params = student.parameters()

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    hard_criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        params,
        lr=cfg.student_lr,
        weight_decay=cfg.weight_decay
    )

    best_val_acc = 0.0
    best_student_state = copy.deepcopy(student.state_dict())
    best_adapter_state = (
        copy.deepcopy(feature_adapter.state_dict())
        if feature_adapter is not None
        else None
    )

    history = {
        "train_total": [],
        "train_hard": [],
        "train_soft": [],
        "train_feat": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    print("\n=== DISTILLATION TRAINING ===")
    for epoch in range(cfg.student_epochs):
        student.train()
        if feature_adapter is not None:
            feature_adapter.train()

        running_total = 0.0
        running_hard = 0.0
        running_soft = 0.0
        running_feat = 0.0
        running_acc = 0.0
        n_samples = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                teacher_logits, teacher_feat = teacher(images)

            student_logits, student_feat = student(images)

            hard_loss = hard_criterion(student_logits, labels)
            soft_loss = kd_kl_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                temperature=cfg.temperature
            )

            if cfg.use_feature_distill and feature_adapter is not None:
                student_feat_aligned = feature_adapter(student_feat)
                feat_loss = feature_distillation_loss(student_feat_aligned, teacher_feat)
            else:
                feat_loss = torch.tensor(0.0, device=device)

            total_loss = (
                (1.0 - cfg.alpha) * hard_loss
                + cfg.alpha * soft_loss
                + cfg.beta * feat_loss
            )

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_total += total_loss.item() * batch_size
            running_hard += hard_loss.item() * batch_size
            running_soft += soft_loss.item() * batch_size
            running_feat += feat_loss.item() * batch_size
            running_acc += accuracy_from_logits(student_logits, labels) * batch_size
            n_samples += batch_size

        train_total = running_total / n_samples
        train_hard = running_hard / n_samples
        train_soft = running_soft / n_samples
        train_feat = running_feat / n_samples
        train_acc = running_acc / n_samples

        val_loss, val_acc = evaluate(
            student,
            val_loader,
            device,
            return_loss=True,
            criterion=hard_criterion
        )

        history["train_total"].append(train_total)
        history["train_hard"].append(train_hard)
        history["train_soft"].append(train_soft)
        history["train_feat"].append(train_feat)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{cfg.student_epochs}: "
            f"total={train_total:.4f}, hard={train_hard:.4f}, "
            f"soft={train_soft:.4f}, feat={train_feat:.4f}, "
            f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_student_state = copy.deepcopy(student.state_dict())
            if feature_adapter is not None:
                best_adapter_state = copy.deepcopy(feature_adapter.state_dict())

    student.load_state_dict(best_student_state)
    if feature_adapter is not None and best_adapter_state is not None:
        feature_adapter.load_state_dict(best_adapter_state)

    print(f"Best distilled student val acc: {best_val_acc:.4f}")
    return student, feature_adapter, history


def train_student_with_noisy_distillation(
    teacher: nn.Module,
    student: nn.Module,
    feature_adapter: Optional[nn.Module],
    clean_train_loader,
    noisy_train_loader,
    noisy_val_loader,
    cfg,
) -> Tuple[nn.Module, Optional[nn.Module], Dict[str, list]]:
    """
    Train the student on noisy images while distilling from teacher predictions
    generated on clean images.
    """
    device = cfg.device
    teacher = teacher.to(device)
    student = student.to(device)

    if feature_adapter is not None:
        feature_adapter = feature_adapter.to(device)
        params = list(student.parameters()) + list(feature_adapter.parameters())
    else:
        params = student.parameters()

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    hard_criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        params,
        lr=cfg.student_lr,
        weight_decay=cfg.weight_decay
    )

    best_val_acc = 0.0
    best_student_state = copy.deepcopy(student.state_dict())
    best_adapter_state = (
        copy.deepcopy(feature_adapter.state_dict())
        if feature_adapter is not None
        else None
    )

    history = {
        "train_total": [],
        "train_hard": [],
        "train_soft": [],
        "train_feat": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    print("\n=== NOISY DISTILLATION TRAINING ===")
    for epoch in range(cfg.student_epochs):
        student.train()
        if feature_adapter is not None:
            feature_adapter.train()

        running_total = 0.0
        running_hard = 0.0
        running_soft = 0.0
        running_feat = 0.0
        running_acc = 0.0
        n_samples = 0

        for (clean_images, _), (noisy_images, labels) in zip(clean_train_loader, noisy_train_loader):
            clean_images = clean_images.to(device)
            noisy_images = noisy_images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                teacher_logits, teacher_feat = teacher(clean_images)

            student_logits, student_feat = student(noisy_images)

            hard_loss = hard_criterion(student_logits, labels)
            soft_loss = kd_kl_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                temperature=cfg.temperature
            )

            if cfg.use_feature_distill and feature_adapter is not None:
                student_feat_aligned = feature_adapter(student_feat)
                feat_loss = feature_distillation_loss(student_feat_aligned, teacher_feat)
            else:
                feat_loss = torch.tensor(0.0, device=device)

            total_loss = (
                (1.0 - cfg.alpha) * hard_loss
                + cfg.alpha * soft_loss
                + cfg.beta * feat_loss
            )

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_total += total_loss.item() * batch_size
            running_hard += hard_loss.item() * batch_size
            running_soft += soft_loss.item() * batch_size
            running_feat += feat_loss.item() * batch_size
            running_acc += accuracy_from_logits(student_logits, labels) * batch_size
            n_samples += batch_size

        train_total = running_total / n_samples
        train_hard = running_hard / n_samples
        train_soft = running_soft / n_samples
        train_feat = running_feat / n_samples
        train_acc = running_acc / n_samples

        val_loss, val_acc = evaluate(
            student,
            noisy_val_loader,
            device,
            return_loss=True,
            criterion=hard_criterion
        )

        history["train_total"].append(train_total)
        history["train_hard"].append(train_hard)
        history["train_soft"].append(train_soft)
        history["train_feat"].append(train_feat)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{cfg.student_epochs}: "
            f"total={train_total:.4f}, hard={train_hard:.4f}, "
            f"soft={train_soft:.4f}, feat={train_feat:.4f}, "
            f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_student_state = copy.deepcopy(student.state_dict())
            if feature_adapter is not None:
                best_adapter_state = copy.deepcopy(feature_adapter.state_dict())

    student.load_state_dict(best_student_state)
    if feature_adapter is not None and best_adapter_state is not None:
        feature_adapter.load_state_dict(best_adapter_state)

    print(f"Best noisy distilled student val acc: {best_val_acc:.4f}")
    return student, feature_adapter, history


def train_student_ablation(
    teacher: nn.Module,
    student: nn.Module,
    feature_adapter: Optional[nn.Module],
    train_loader,
    val_loader,
    cfg,
    use_soft: bool = False,
    use_feature: bool = False,
    checkpoint_path: Optional[str] = None,
) -> Tuple[nn.Module, Optional[nn.Module], Dict[str, list]]:
    """
    Ablation training for:
    - hard only
    - hard + soft
    - hard + soft + features
    """
    device = cfg.device
    teacher = teacher.to(device)
    student = student.to(device)

    params = list(student.parameters())
    if use_feature and feature_adapter is not None:
        feature_adapter = feature_adapter.to(device)
        params += list(feature_adapter.parameters())

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    hard_criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        params,
        lr=cfg.student_lr,
        weight_decay=cfg.weight_decay
    )

    best_val_acc = 0.0
    best_student_state = copy.deepcopy(student.state_dict())
    best_adapter_state = (
        copy.deepcopy(feature_adapter.state_dict())
        if (use_feature and feature_adapter is not None)
        else None
    )

    history = {
        "train_total": [],
        "train_hard": [],
        "train_soft": [],
        "train_feat": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    print("\n=== ABLATION TRAINING ===")
    if checkpoint_path is not None:
        print(f"Variant: {checkpoint_path}")
    print(f"use_soft={use_soft}, use_feature={use_feature}")

    for epoch in range(cfg.student_epochs):
        student.train()
        if use_feature and feature_adapter is not None:
            feature_adapter.train()

        running_total = 0.0
        running_hard = 0.0
        running_soft = 0.0
        running_feat = 0.0
        running_acc = 0.0
        n_samples = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                teacher_logits, teacher_feat = teacher(images)

            student_logits, student_feat = student(images)

            hard_loss = hard_criterion(student_logits, labels)

            soft_loss = torch.tensor(0.0, device=device)
            if use_soft:
                soft_loss = kd_kl_loss(
                    student_logits=student_logits,
                    teacher_logits=teacher_logits,
                    temperature=cfg.temperature
                )

            feat_loss = torch.tensor(0.0, device=device)
            if use_feature and feature_adapter is not None:
                student_feat_aligned = feature_adapter(student_feat)
                feat_loss = feature_distillation_loss(student_feat_aligned, teacher_feat)

            total_loss = hard_loss
            if use_soft:
                total_loss = (1.0 - cfg.alpha) * hard_loss + cfg.alpha * soft_loss
            if use_feature:
                total_loss = total_loss + cfg.beta * feat_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_total += total_loss.item() * batch_size
            running_hard += hard_loss.item() * batch_size
            running_soft += soft_loss.item() * batch_size
            running_feat += feat_loss.item() * batch_size
            running_acc += accuracy_from_logits(student_logits, labels) * batch_size
            n_samples += batch_size

        train_total = running_total / n_samples
        train_hard = running_hard / n_samples
        train_soft = running_soft / n_samples
        train_feat = running_feat / n_samples
        train_acc = running_acc / n_samples

        val_loss, val_acc = evaluate(
            student,
            val_loader,
            device,
            return_loss=True,
            criterion=hard_criterion
        )

        history["train_total"].append(train_total)
        history["train_hard"].append(train_hard)
        history["train_soft"].append(train_soft)
        history["train_feat"].append(train_feat)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{cfg.student_epochs}: "
            f"total={train_total:.4f}, hard={train_hard:.4f}, "
            f"soft={train_soft:.4f}, feat={train_feat:.4f}, "
            f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_student_state = copy.deepcopy(student.state_dict())
            if use_feature and feature_adapter is not None:
                best_adapter_state = copy.deepcopy(feature_adapter.state_dict())

    student.load_state_dict(best_student_state)

    if use_feature and feature_adapter is not None and best_adapter_state is not None:
        feature_adapter.load_state_dict(best_adapter_state)

    print(f"Best val acc: {best_val_acc:.4f}")
    return student, feature_adapter, history