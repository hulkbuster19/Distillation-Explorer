# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:49:37 2026

@author: Phillip
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import shutil
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
STATIC_FIGURES_DIR = PROJECT_ROOT / "app" / "static" / "figures"
RESEARCH_PLOTS_DIR = PROJECT_ROOT / "research" / "plots"


def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def safe_json_dump(obj: Any, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def public_figure_url(filename: str) -> str:
    return f"/static/figures/{filename}"


def safe_name(name: str) -> str:
    return (
        name.replace(" ", "_")
        .replace(":", "")
        .replace("/", "_")
    )


def copy_plot_if_exists(filename: str) -> str | None:
    src = RESEARCH_PLOTS_DIR / filename
    dst = STATIC_FIGURES_DIR / filename

    if not src.exists():
        return None

    shutil.copy2(src, dst)
    return public_figure_url(filename)


def build_experiment_summary(cfg) -> dict:
    return {
        "title": "Knowledge Distillation for Pneumonia Classification",
        "teacher_model": "DenseNet121",
        "student_model": "Custom CNN Student",
        "distillation_method": "Hard-label supervision plus soft-target knowledge distillation",
        "dataset": str(cfg.data_dir),
        "goal": "Improve lightweight student performance while preserving faster inference than the teacher.",
        "key_finding": "The explorer compares teacher, baseline, distilled, calibrated, noisy, and ablation variants using one shared experimental backbone.",
        "temperature": cfg.temperature,
        "alpha": cfg.alpha,
        "beta": cfg.beta,
        "teacher_epochs": cfg.teacher_epochs,
        "student_epochs": cfg.student_epochs,
        "image_size": cfg.image_size,
        "batch_size": cfg.batch_size,
        "noise_std": cfg.noise_std,
        "noise_prob": cfg.noise_prob,
        "use_feature_distill": cfg.use_feature_distill,
    }


def build_metrics_comparison(all_results: dict, model_names: dict) -> dict:
    output = {}

    for group_name, names in model_names.items():
        output[group_name] = {}
        for name in names:
            if name in all_results:
                metrics = all_results[name]
                output[group_name][name] = {
                    "loss": metrics.get("loss"),
                    "accuracy": metrics.get("accuracy"),
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f1"),
                    "roc_auc": metrics.get("roc_auc"),
                    "ece": metrics.get("ece"),
                    "specificity": metrics.get("specificity"),
                    "sensitivity": metrics.get("sensitivity"),
                    "inference_time": metrics.get("inference_time"),
                    "time_per_image": metrics.get("time_per_image"),
                    "num_parameters": metrics.get("num_parameters"),
                    "temperature": metrics.get("temperature"),
                    "tn": metrics.get("tn"),
                    "fp": metrics.get("fp"),
                    "fn": metrics.get("fn"),
                    "tp": metrics.get("tp"),
                }

    return output


def build_training_history(histories: dict) -> dict:
    return histories


def build_confusion_matrices(model_names: dict) -> dict:
    all_models = []
    for names in model_names.values():
        all_models.extend(names)

    output = {}
    for model_name in all_models:
        filename = f"{safe_name(model_name)}_confusion_matrix.png"
        url = copy_plot_if_exists(filename)

        if url:
            output[model_name] = {
                "image_url": url,
                "caption": f"{model_name} confusion matrix",
            }

    return output


def build_reliability_diagrams(model_names: dict) -> dict:
    all_models = []
    for names in model_names.values():
        all_models.extend(names)

    output = {}
    for model_name in all_models:
        filename = f"{safe_name(model_name)}_reliability.png"
        url = copy_plot_if_exists(filename)

        if url:
            output[model_name] = {
                "image_url": url,
                "caption": f"{model_name} reliability diagram",
            }

    return output


def build_tradeoff_plots() -> dict:
    plot_map = {
        "accuracy_vs_calibration": "accuracy_vs_calibration.png",
        "params_vs_accuracy": "params_vs_accuracy.png",
        "inference_vs_accuracy": "inference_vs_accuracy.png",
    }

    output = {}
    for key, filename in plot_map.items():
        url = copy_plot_if_exists(filename)
        if url:
            output[key] = {
                "image_url": url,
                "caption": key.replace("_", " ").title(),
            }

    return output


def build_methodology(cfg) -> dict:
    return {
        "pipeline_steps": [
            "Train DenseNet121 teacher on chest X-ray classification.",
            "Train baseline student CNN with supervised hard labels only.",
            "Train distilled student with hard labels plus teacher soft targets.",
            "Run calibration, noise robustness, and ablation comparisons.",
            "Export experiment artifacts into dashboard JSON and static figures.",
        ],
        "loss_formula": "L_total = (1 - alpha)L_hard + alpha L_soft + beta L_feature",
        "notes": [
            "Hard loss anchors the student to ground-truth labels.",
            "Soft loss transfers class-distribution knowledge from the teacher.",
            "Feature loss aligns student and teacher representations when enabled.",
        ],
        "hyperparameters": {
            "temperature": cfg.temperature,
            "alpha": cfg.alpha,
            "beta": cfg.beta,
            "teacher_lr": cfg.teacher_lr,
            "student_lr": cfg.student_lr,
            "weight_decay": cfg.weight_decay,
        },
        "pipeline_figure_url": None,
    }


def build_model_catalog(model_names: dict) -> dict:
    return model_names


def export_dashboard_data(artifacts: dict) -> None:
    ensure_dirs()

    cfg = artifacts["config"]
    all_results = artifacts["all_results"]
    histories = artifacts.get("histories", {})
    model_names = artifacts["model_names"]

    experiment_summary = build_experiment_summary(cfg)
    metrics_comparison = build_metrics_comparison(all_results, model_names)
    training_history = build_training_history(histories)
    confusion_matrices = build_confusion_matrices(model_names)
    reliability_diagrams = build_reliability_diagrams(model_names)
    tradeoff_plots = build_tradeoff_plots()
    methodology = build_methodology(cfg)
    model_catalog = build_model_catalog(model_names)

    safe_json_dump(experiment_summary, PROCESSED_DIR / "experiment_summary.json")
    safe_json_dump(metrics_comparison, PROCESSED_DIR / "metrics_comparison.json")
    safe_json_dump(training_history, PROCESSED_DIR / "training_history.json")
    safe_json_dump(confusion_matrices, PROCESSED_DIR / "confusion_matrices.json")
    safe_json_dump(reliability_diagrams, PROCESSED_DIR / "reliability_diagrams.json")
    safe_json_dump(tradeoff_plots, PROCESSED_DIR / "tradeoff_plots.json")
    safe_json_dump(methodology, PROCESSED_DIR / "methodology.json")
    safe_json_dump(model_catalog, PROCESSED_DIR / "model_catalog.json")

    print(f"Dashboard data exported to: {PROCESSED_DIR}")


if __name__ == "__main__":
    from research.core.experiment_main import run_full_experiment

    artifacts = run_full_experiment(show_plot=False)
    export_dashboard_data(artifacts)
    print("Export complete.")