# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:41:41 2026

@author: Phillip
"""

import time
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
import matplotlib.pyplot as plt

from .config import get_plot_path
from .losses import accuracy_from_logits


# =========================
# Generic evaluation
# =========================

def evaluate(
    model: nn.Module,
    dataloader,
    device: str,
    return_loss: bool = False,
    criterion: Optional[nn.Module] = None,
):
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


# =========================
# Test-time evaluation
# =========================

def test_model(
    model: nn.Module,
    test_loader,
    cfg,
    model_name: str = "Model",
    temperature: float = 1.0,
):
    device = cfg.device
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_samples = 0

    inference_start = time.time()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            output = model(images)
            logits = output[0] if isinstance(output, tuple) else output
            logits = logits / temperature

            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_acc += accuracy_from_logits(logits, labels) * batch_size
            n_samples += batch_size

    inference_end = time.time()

    avg_loss = total_loss / n_samples
    avg_acc = total_acc / n_samples
    total_inference_time = inference_end - inference_start

    print(f"\n=== {model_name} TEST RESULTS ===")
    print(f"Loss: {avg_loss:.4f}")
    print(f"Accuracy: {avg_acc:.4f}")
    print(f"Inference Time: {total_inference_time:.4f} seconds")
    print(f"Temperature: {temperature:.4f}")

    return {
        "loss": avg_loss,
        "accuracy": avg_acc,
        "inference_time": total_inference_time,
        "time_per_image": total_inference_time / n_samples,
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =========================
# Calibration
# =========================

def compute_ece(y_true, y_prob, n_bins: int = 10) -> float:
    """
    Expected Calibration Error for binary classification.
    y_true: {0,1}
    y_prob: probability for positive class
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:
            in_bin = (y_prob >= lower) & (y_prob <= upper)
        else:
            in_bin = (y_prob >= lower) & (y_prob < upper)

        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            avg_conf = np.mean(y_prob[in_bin])
            avg_acc = np.mean(y_true[in_bin] == (y_prob[in_bin] >= 0.5))
            ece += np.abs(avg_conf - avg_acc) * prop_in_bin

    return ece


def compute_reliability_bins(y_true, y_prob, n_bins: int = 10):
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_centers = []
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []

    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:
            in_bin = (y_prob >= lower) & (y_prob <= upper)
        else:
            in_bin = (y_prob >= lower) & (y_prob < upper)

        count = np.sum(in_bin)

        if count > 0:
            avg_conf = np.mean(y_prob[in_bin])
            avg_acc = np.mean(y_true[in_bin] == (y_prob[in_bin] >= 0.5))
        else:
            avg_conf = 0.0
            avg_acc = 0.0

        bin_centers.append((lower + upper) / 2.0)
        bin_confidences.append(avg_conf)
        bin_accuracies.append(avg_acc)
        bin_counts.append(count)

    return {
        "bin_centers": np.array(bin_centers),
        "bin_accuracies": np.array(bin_accuracies),
        "bin_confidences": np.array(bin_confidences),
        "bin_counts": np.array(bin_counts),
    }


def plot_reliability_diagram(
    y_true,
    y_prob,
    model_name: str = "Model",
    n_bins: int = 10,
    show_plot: bool = False,
):
    stats = compute_reliability_bins(y_true, y_prob, n_bins=n_bins)

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.plot(
        stats["bin_confidences"],
        stats["bin_accuracies"],
        marker="o",
        label="Model",
    )
    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Empirical Accuracy")
    plt.title(f"Reliability Diagram - {model_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = get_plot_path(f"{model_name}_reliability")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close()

    print(f"Saved plot: {save_path}")


# =========================
# Detailed metrics
# =========================

def evaluate_metrics(
    model: nn.Module,
    dataloader,
    device: str,
    model_name: str = "Model",
    show_plot: bool = False,
    n_bins: int = 10,
    temperature: float = 1.0,
):
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            output = model(images)
            logits = output[0] if isinstance(output, tuple) else output
            logits = logits / temperature

            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    cm = confusion_matrix(all_labels, all_preds)

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    else:
        tn = fp = fn = tp = None
        specificity = float("nan")
        sensitivity = float("nan")

    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    try:
        roc_auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        roc_auc = float("nan")

    ece = compute_ece(all_labels, all_probs, n_bins=n_bins)

    print(f"\n=== {model_name} DETAILED METRICS ===")
    print("Confusion Matrix:")
    print(cm)
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"F1 Score:    {f1:.4f}")
    print(f"ROC-AUC:     {roc_auc:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"ECE:         {ece:.4f}")
    print(f"Temperature: {temperature:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, zero_division=0))

    # Confusion matrix plot
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"{model_name} Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["NORMAL", "PNEUMONIA"])
    plt.yticks(tick_marks, ["NORMAL", "PNEUMONIA"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    save_path = get_plot_path(f"{model_name}_confusion_matrix")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close()
    print(f"Saved plot: {save_path}")

    plot_reliability_diagram(
        all_labels,
        all_probs,
        model_name=model_name,
        n_bins=n_bins,
        show_plot=show_plot,
    )

    return {
        "model_name": model_name,
        "tn": int(tn) if tn is not None else None,
        "fp": int(fp) if fp is not None else None,
        "fn": int(fn) if fn is not None else None,
        "tp": int(tp) if tp is not None else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "ece": ece,
        "specificity": specificity,
        "sensitivity": sensitivity,
        "temperature": temperature,
        "loss": None,
        "accuracy": None,
        "inference_time": None,
        "num_parameters": 0,
        "time_per_image": float("nan"),
    }


# =========================
# Temperature scaling
# =========================

class TemperatureScaledModel(nn.Module):
    def __init__(self, model, temperature: float = 1.0):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * temperature)

    def forward(self, x):
        output = self.model(x)
        logits = output[0] if isinstance(output, tuple) else output
        return logits / self.temperature.clamp(min=1e-6)


def collect_logits_and_labels(model, dataloader, device):
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            output = model(images)
            logits = output[0] if isinstance(output, tuple) else output

            all_logits.append(logits)
            all_labels.append(labels)

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    return all_logits, all_labels


def fit_temperature(model, val_loader, device, max_iter: int = 100) -> float:
    model = model.to(device)
    model.eval()

    logits, labels = collect_logits_and_labels(model, val_loader, device)

    temperature_model = TemperatureScaledModel(model, temperature=1.0).to(device)

    optimizer = optim.LBFGS(
        [temperature_model.temperature],
        lr=0.01,
        max_iter=max_iter,
    )

    criterion = nn.CrossEntropyLoss()

    logits = logits.detach()
    labels = labels.detach()

    print("\n=== FITTING TEMPERATURE SCALING ===")

    def closure():
        optimizer.zero_grad()
        temperature = temperature_model.temperature.clamp(min=1e-6)
        scaled_logits = logits / temperature
        loss = criterion(scaled_logits, labels)
        loss.backward()
        return loss

    optimizer.step(closure)

    fitted_temperature = temperature_model.temperature.item()
    print(f"Optimal temperature: {fitted_temperature:.4f}")
    return fitted_temperature


# local import to avoid circular confusion at top
import torch.optim as optim


# =========================
# Plot helpers
# =========================

def plot_training_curves(
    history: Dict[str, list],
    title: str = "Training Curves",
    show_plot: bool = False,
):
    if not history:
        return

    plt.figure(figsize=(12, 5))

    # left panel
    plt.subplot(1, 2, 1)

    if "train_loss" in history:
        plt.plot(history["train_loss"], label="Train Loss")
    if "val_loss" in history:
        plt.plot(history["val_loss"], label="Val Loss")
    if "train_total" in history:
        plt.plot(history["train_total"], label="Train Total")
    if "train_hard" in history:
        plt.plot(history["train_hard"], label="Train Hard")
    if "train_soft" in history:
        plt.plot(history["train_soft"], label="Train Soft")
    if "train_feat" in history:
        plt.plot(history["train_feat"], label="Train Feat")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curves")
    plt.legend()

    # right panel
    plt.subplot(1, 2, 2)
    if "train_acc" in history:
        plt.plot(history["train_acc"], label="Train Acc")
    if "val_acc" in history:
        plt.plot(history["val_acc"], label="Val Acc")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curves")
    plt.legend()

    plt.suptitle(title)
    plt.tight_layout()

    save_path = get_plot_path(f"{title}_training")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close()

    print(f"Saved plot: {save_path}")


def categorize_model_name(model_name: str) -> str:
    name = model_name.lower()

    if "teacher" in name:
        return "Teacher"
    if "ablation" in name:
        return "Ablation"
    if "temp scaling" in name:
        return "Calibrated Student"
    if "noisy" in name:
        return "Noisy Student"
    if "distilled" in name:
        return "Distilled Student"
    if "baseline" in name:
        return "Baseline Student"
    return "Other"


def get_group_marker(group_name: str) -> str:
    markers = {
        "Teacher": "s",
        "Baseline Student": "o",
        "Distilled Student": "^",
        "Calibrated Student": "P",
        "Noisy Student": "X",
        "Ablation": "v",
        "Other": "o",
    }
    return markers.get(group_name, "o")


def plot_grouped_scatter(ax, xs, ys, labels, groups):
    unique_groups = []
    for g in groups:
        if g not in unique_groups:
            unique_groups.append(g)

    for group in unique_groups:
        group_x = [x for x, g in zip(xs, groups) if g == group]
        group_y = [y for y, g in zip(ys, groups) if g == group]
        marker = get_group_marker(group)

        ax.scatter(
            group_x,
            group_y,
            s=90,
            marker=marker,
            label=group,
            alpha=0.9,
        )


def annotate_with_callouts(ax, xs, ys, labels):
    for x, y, label in zip(xs, ys, labels):
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            alpha=0.8,
        )


def plot_accuracy_calibration_tradeoff(
    results_dict: dict,
    title: str = "Accuracy vs Calibration Tradeoff",
    show_plot: bool = False,
):
    model_names = []
    accuracies = []
    eces = []
    groups = []

    for model_name, metrics in results_dict.items():
        acc = metrics.get("accuracy")
        ece = metrics.get("ece")

        if isinstance(acc, (int, float)) and isinstance(ece, (int, float)):
            model_names.append(model_name)
            accuracies.append(acc)
            eces.append(ece)
            groups.append(categorize_model_name(model_name))

    if not model_names:
        print("No valid accuracy/ECE pairs found to plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 7))
    plot_grouped_scatter(ax, eces, accuracies, model_names, groups)
    annotate_with_callouts(ax, eces, accuracies, model_names)

    ax.set_xlabel("Expected Calibration Error (lower is better)")
    ax.set_ylabel("Accuracy (higher is better)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)

    plt.tight_layout()
    save_path = get_plot_path("accuracy_vs_calibration")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close()

    print(f"Saved plot: {save_path}")


def plot_parameter_accuracy_tradeoff(
    results_dict: dict,
    title: str = "Parameter Count vs Accuracy",
    show_plot: bool = False,
):
    model_names = []
    param_counts = []
    accuracies = []
    groups = []

    for model_name, metrics in results_dict.items():
        acc = metrics.get("accuracy")
        params = metrics.get("num_parameters")

        if isinstance(acc, (int, float)) and isinstance(params, (int, float)):
            model_names.append(model_name)
            param_counts.append(params)
            accuracies.append(acc)
            groups.append(categorize_model_name(model_name))

    if not model_names:
        print("No valid parameter-count/accuracy pairs found to plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 7))
    plot_grouped_scatter(ax, param_counts, accuracies, model_names, groups)
    annotate_with_callouts(ax, param_counts, accuracies, model_names)

    ax.set_xlabel("Number of Parameters (lower is better)")
    ax.set_ylabel("Accuracy (higher is better)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)

    plt.tight_layout()
    save_path = get_plot_path("params_vs_accuracy")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close()

    print(f"Saved plot: {save_path}")


def plot_inference_accuracy_tradeoff(
    results_dict: dict,
    title: str = "Time per Image vs Accuracy",
    show_plot: bool = False,
):
    model_names = []
    times = []
    accuracies = []
    groups = []

    for model_name, metrics in results_dict.items():
        acc = metrics.get("accuracy")
        time_per_image = metrics.get("time_per_image")

        if isinstance(acc, (int, float)) and isinstance(time_per_image, (int, float)):
            model_names.append(model_name)
            times.append(time_per_image)
            accuracies.append(acc)
            groups.append(categorize_model_name(model_name))

    if not model_names:
        print("No valid time-per-image/accuracy pairs found to plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 7))
    plot_grouped_scatter(ax, times, accuracies, model_names, groups)
    annotate_with_callouts(ax, times, accuracies, model_names)

    ax.set_xlabel("Time per Image (lower is better)")
    ax.set_ylabel("Accuracy (higher is better)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)

    plt.tight_layout()
    save_path = get_plot_path("inference_vs_accuracy")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close()

    print(f"Saved plot: {save_path}")