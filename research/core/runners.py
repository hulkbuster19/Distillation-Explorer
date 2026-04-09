# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:42:00 2026

@author: Phillip
"""

import copy
import csv
from pathlib import Path
from typing import Optional, Tuple

import torch

from .eval import (
    test_model,
    evaluate_metrics,
    count_parameters,
    fit_temperature,
)
from .train import train_student_ablation


# =========================
# Results finalization
# =========================

def finalize_results(
    all_results: dict,
    model_name: str,
    model,
    test_loader,
    cfg,
    temperature: float = 1.0,
    show_plot: bool = False,
):
    """
    Run full evaluation, merge test-time and detailed metrics,
    and store them in all_results.
    """
    test_results = test_model(
        model,
        test_loader,
        cfg,
        model_name=model_name,
        temperature=temperature,
    )

    metrics = evaluate_metrics(
        model,
        test_loader,
        cfg.device,
        model_name=model_name,
        show_plot=show_plot,
        temperature=temperature,
    )

    metrics.update({
        "loss": test_results["loss"],
        "accuracy": test_results["accuracy"],
        "inference_time": test_results["inference_time"],
        "time_per_image": test_results["time_per_image"],
        "num_parameters": count_parameters(model),
        "temperature": temperature,
    })

    all_results[model_name] = metrics
    return metrics


# =========================
# Checkpoint helpers
# =========================

def load_model_checkpoint(model, checkpoint_path, device):
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.to(device)


def maybe_load_feature_adapter(feature_adapter, adapter_path, device):
    if feature_adapter is not None and adapter_path is not None and Path(adapter_path).exists():
        feature_adapter.load_state_dict(torch.load(adapter_path, map_location=device))
        feature_adapter = feature_adapter.to(device)
    return feature_adapter


# =========================
# Generic experiment runners
# =========================

def run_standard_experiment(
    all_results: dict,
    model_name: str,
    model,
    checkpoint_path: str,
    train_fn,
    train_kwargs: dict,
    test_loader,
    cfg,
    show_plot: bool = False,
):
    """
    Runner for ordinary models with temperature=1.0.
    train_fn should return:
      - model, history
    """
    history = None

    if Path(checkpoint_path).exists():
        print(f"\nLoading {model_name} from {checkpoint_path}")
        model = load_model_checkpoint(model, checkpoint_path, cfg.device)
    else:
        model, history = train_fn(**train_kwargs)
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved {model_name} to: {checkpoint_path}")

    finalize_results(
        all_results=all_results,
        model_name=model_name,
        model=model,
        test_loader=test_loader,
        cfg=cfg,
        temperature=1.0,
        show_plot=show_plot,
    )

    return model, history


def run_distillation_experiment(
    all_results: dict,
    model_name: str,
    student,
    feature_adapter,
    checkpoint_path: str,
    adapter_path: Optional[str],
    train_fn,
    train_kwargs: dict,
    test_loader,
    cfg,
    show_plot: bool = False,
):
    """
    Runner for KD setups with optional feature adapter.
    train_fn should return:
      - student, feature_adapter, history
    """
    history = None

    if Path(checkpoint_path).exists():
        print(f"\nLoading {model_name} from {checkpoint_path}")
        student = load_model_checkpoint(student, checkpoint_path, cfg.device)
        feature_adapter = maybe_load_feature_adapter(feature_adapter, adapter_path, cfg.device)
    else:
        student, feature_adapter, history = train_fn(**train_kwargs)
        torch.save(student.state_dict(), checkpoint_path)
        print(f"Saved {model_name} to: {checkpoint_path}")

        if feature_adapter is not None and adapter_path is not None:
            torch.save(feature_adapter.state_dict(), adapter_path)
            print(f"Saved adapter to: {adapter_path}")

    finalize_results(
        all_results=all_results,
        model_name=model_name,
        model=student,
        test_loader=test_loader,
        cfg=cfg,
        temperature=1.0,
        show_plot=show_plot,
    )

    return student, feature_adapter, history


def run_temperature_scaled_evaluation(
    all_results: dict,
    model_name: str,
    model,
    val_loader,
    test_loader,
    cfg,
    show_plot: bool = False,
):
    fitted_temp = fit_temperature(model, val_loader, cfg.device)

    finalize_results(
        all_results=all_results,
        model_name=model_name,
        model=model,
        test_loader=test_loader,
        cfg=cfg,
        temperature=fitted_temp,
        show_plot=show_plot,
    )

    return fitted_temp


# =========================
# Ablation runner
# =========================

def run_ablation_experiment(
    all_results: dict,
    experiment_name: str,
    teacher,
    student,
    feature_adapter,
    checkpoint_path: str,
    adapter_path: Optional[str],
    train_loader,
    val_loader,
    test_loader,
    cfg,
    use_soft: bool = False,
    use_feature: bool = False,
    show_plot: bool = False,
):
    history = None

    if Path(checkpoint_path).exists():
        print(f"\nLoading {experiment_name} from {checkpoint_path}")
        student = load_model_checkpoint(student, checkpoint_path, cfg.device)

        if use_feature and feature_adapter is not None:
            feature_adapter = maybe_load_feature_adapter(
                feature_adapter,
                adapter_path,
                cfg.device,
            )
    else:
        student, feature_adapter, history = train_student_ablation(
            teacher=teacher,
            student=student,
            feature_adapter=feature_adapter,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            use_soft=use_soft,
            use_feature=use_feature,
            checkpoint_path=checkpoint_path,
        )

        torch.save(student.state_dict(), checkpoint_path)
        print(f"Saved {experiment_name} to: {checkpoint_path}")

        if use_feature and feature_adapter is not None and adapter_path is not None:
            torch.save(feature_adapter.state_dict(), adapter_path)
            print(f"Saved adapter to: {adapter_path}")

    finalize_results(
        all_results=all_results,
        model_name=experiment_name,
        model=student,
        test_loader=test_loader,
        cfg=cfg,
        temperature=1.0,
        show_plot=show_plot,
    )

    return student, feature_adapter, history


def run_ablation_suite(
    all_results: dict,
    teacher,
    train_loader,
    val_loader,
    test_loader,
    cfg,
    student_model_cls,
    feature_adapter_cls,
    show_plot: bool = False,
):
    histories = {}

    # A. Hard loss only
    hard_only_student = student_model_cls()
    _, _, hist = run_ablation_experiment(
        all_results=all_results,
        experiment_name="Ablation: Hard Only",
        teacher=teacher,
        student=hard_only_student,
        feature_adapter=None,
        checkpoint_path="ablation_hard_only.pth",
        adapter_path=None,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        use_soft=False,
        use_feature=False,
        show_plot=show_plot,
    )
    histories["Ablation: Hard Only"] = hist

    # B. Hard + Soft
    hard_soft_student = student_model_cls()
    _, _, hist = run_ablation_experiment(
        all_results=all_results,
        experiment_name="Ablation: Hard + Soft",
        teacher=teacher,
        student=hard_soft_student,
        feature_adapter=None,
        checkpoint_path="ablation_hard_soft.pth",
        adapter_path=None,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        use_soft=True,
        use_feature=False,
        show_plot=show_plot,
    )
    histories["Ablation: Hard + Soft"] = hist

    # C. Hard + Soft + Features
    hard_soft_feat_student = student_model_cls()
    hard_soft_feat_adapter = feature_adapter_cls() if cfg.use_feature_distill else None

    _, _, hist = run_ablation_experiment(
        all_results=all_results,
        experiment_name="Ablation: Hard + Soft + Features",
        teacher=teacher,
        student=hard_soft_feat_student,
        feature_adapter=hard_soft_feat_adapter,
        checkpoint_path="ablation_hard_soft_features.pth",
        adapter_path="ablation_hard_soft_features_adapter.pth",
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        use_soft=True,
        use_feature=True,
        show_plot=show_plot,
    )
    histories["Ablation: Hard + Soft + Features"] = hist

    return histories


# =========================
# CSV export
# =========================

def save_metrics_to_csv(results_dict, filename: str = "model_metrics_summary.csv"):
    fieldnames = [
        "model_name",
        "loss",
        "accuracy",
        "inference_time",
        "time_per_image",
        "num_parameters",
        "temperature",
        "tn", "fp", "fn", "tp",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "ece",
        "specificity",
        "sensitivity",
    ]

    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for model_name, m in results_dict.items():
            writer.writerow({
                "model_name": model_name,
                "loss": m.get("loss"),
                "accuracy": m.get("accuracy"),
                "inference_time": m.get("inference_time"),
                "time_per_image": m.get("time_per_image"),
                "num_parameters": m.get("num_parameters"),
                "temperature": m.get("temperature"),
                "tn": m.get("tn"),
                "fp": m.get("fp"),
                "fn": m.get("fn"),
                "tp": m.get("tp"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "f1": m.get("f1"),
                "roc_auc": m.get("roc_auc"),
                "ece": m.get("ece"),
                "specificity": m.get("specificity"),
                "sensitivity": m.get("sensitivity"),
            })

    print(f"\nSaved metrics summary to: {filename}")