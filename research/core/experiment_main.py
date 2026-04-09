# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:42:59 2026

@author: Phillip
"""

from pathlib import Path
from typing import Dict, Any

import torch

from .config import cfg, CHECKPOINT_DIR
from .data import get_dataloaders
from .models import TeacherDenseNet, StudentCNN, FeatureAdapter
from .train import (
    train_teacher,
    train_student_supervised,
    train_student_with_distillation,
    train_student_with_noisy_distillation,
)
from .eval import (
    plot_training_curves,
    plot_accuracy_calibration_tradeoff,
    plot_parameter_accuracy_tradeoff,
    plot_inference_accuracy_tradeoff,
)
from .runners import (
    finalize_results,
    load_model_checkpoint,
    run_standard_experiment,
    run_distillation_experiment,
    run_temperature_scaled_evaluation,
    run_ablation_suite,
    save_metrics_to_csv,
)


def checkpoint_path(filename: str) -> str:
    return str(CHECKPOINT_DIR / filename)


def run_full_experiment(show_plot: bool = False) -> Dict[str, Any]:
    """
    Run the complete non-semantic, non-PDF distillation experiment suite.

    Returns:
        artifacts: dict containing config, all_results, histories, and model groupings
    """
    print("Using device:", cfg.device)

    # -------------------------
    # Data
    # -------------------------
    train_loader, val_loader, test_loader = get_dataloaders(cfg, use_noise=False)
    noisy_train_loader, noisy_val_loader, noisy_test_loader = get_dataloaders(cfg, use_noise=True)

    all_results: Dict[str, dict] = {}
    histories: Dict[str, dict] = {}

    # -------------------------
    # 1. Teacher
    # -------------------------
    teacher = TeacherDenseNet()

    teacher_ckpt = checkpoint_path("teacher_densenet121.pth")

    if Path(teacher_ckpt).exists():
        print(f"Loading teacher from {teacher_ckpt}")
        teacher = load_model_checkpoint(teacher, teacher_ckpt, cfg.device)
        teacher_history = None
    else:
        teacher, teacher_history = train_teacher(
            model=teacher,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
        )
        torch.save(teacher.state_dict(), teacher_ckpt)
        print(f"Saved teacher to: {teacher_ckpt}")

    if teacher_history is not None:
        histories["Teacher DenseNet121"] = teacher_history
        plot_training_curves(
            teacher_history,
            title="Teacher DenseNet121",
            show_plot=show_plot,
        )

    finalize_results(
        all_results=all_results,
        model_name="Teacher DenseNet121",
        model=teacher,
        test_loader=test_loader,
        cfg=cfg,
        temperature=1.0,
        show_plot=show_plot,
    )

    # -------------------------
    # 2. Baseline student
    # -------------------------
    baseline_student = StudentCNN()

    baseline_ckpt = checkpoint_path("student_baseline.pth")
    baseline_student, baseline_history = run_standard_experiment(
        all_results=all_results,
        model_name="Student Baseline",
        model=baseline_student,
        checkpoint_path=baseline_ckpt,
        train_fn=train_student_supervised,
        train_kwargs={
            "student": baseline_student,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "cfg": cfg,
        },
        test_loader=test_loader,
        cfg=cfg,
        show_plot=show_plot,
    )

    if baseline_history is not None:
        histories["Student Baseline"] = baseline_history
        plot_training_curves(
            baseline_history,
            title="Student Baseline",
            show_plot=show_plot,
        )

    # -------------------------
    # 3. Distilled student
    # -------------------------
    distilled_student = StudentCNN()
    distilled_adapter = FeatureAdapter() if cfg.use_feature_distill else None

    distilled_ckpt = checkpoint_path("student_distilled.pth")
    distilled_adapter_ckpt = checkpoint_path("feature_adapter.pth")

    distilled_student, distilled_adapter, distilled_history = run_distillation_experiment(
        all_results=all_results,
        model_name="Student Distilled",
        student=distilled_student,
        feature_adapter=distilled_adapter,
        checkpoint_path=distilled_ckpt,
        adapter_path=distilled_adapter_ckpt,
        train_fn=train_student_with_distillation,
        train_kwargs={
            "teacher": teacher,
            "student": distilled_student,
            "feature_adapter": distilled_adapter,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "cfg": cfg,
        },
        test_loader=test_loader,
        cfg=cfg,
        show_plot=show_plot,
    )

    if distilled_history is not None:
        histories["Student Distilled"] = distilled_history
        plot_training_curves(
            distilled_history,
            title="Student Distilled",
            show_plot=show_plot,
        )

    # -------------------------
    # 4. Temperature scaling
    # -------------------------
    run_temperature_scaled_evaluation(
        all_results=all_results,
        model_name="Student Baseline + Temp Scaling",
        model=baseline_student,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        show_plot=show_plot,
    )

    run_temperature_scaled_evaluation(
        all_results=all_results,
        model_name="Student Distilled + Temp Scaling",
        model=distilled_student,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        show_plot=show_plot,
    )

    # -------------------------
    # 5. Noisy baseline
    # -------------------------
    noisy_baseline_student = StudentCNN()
    noisy_baseline_ckpt = checkpoint_path("student_baseline_noisy.pth")

    noisy_baseline_student, noisy_baseline_history = run_standard_experiment(
        all_results=all_results,
        model_name="Student Baseline (Noisy)",
        model=noisy_baseline_student,
        checkpoint_path=noisy_baseline_ckpt,
        train_fn=train_student_supervised,
        train_kwargs={
            "student": noisy_baseline_student,
            "train_loader": noisy_train_loader,
            "val_loader": noisy_val_loader,
            "cfg": cfg,
        },
        test_loader=noisy_test_loader,
        cfg=cfg,
        show_plot=show_plot,
    )

    if noisy_baseline_history is not None:
        histories["Student Baseline (Noisy)"] = noisy_baseline_history
        plot_training_curves(
            noisy_baseline_history,
            title="Student Baseline (Noisy)",
            show_plot=show_plot,
        )

    # -------------------------
    # 6. Noisy distilled
    # -------------------------
    noisy_distilled_student = StudentCNN()
    noisy_distilled_adapter = FeatureAdapter() if cfg.use_feature_distill else None

    noisy_distilled_ckpt = checkpoint_path("student_distilled_noisy.pth")
    noisy_distilled_adapter_ckpt = checkpoint_path("feature_adapter_noisy.pth")

    noisy_distilled_student, noisy_distilled_adapter, noisy_distilled_history = run_distillation_experiment(
        all_results=all_results,
        model_name="Student Distilled (Noisy)",
        student=noisy_distilled_student,
        feature_adapter=noisy_distilled_adapter,
        checkpoint_path=noisy_distilled_ckpt,
        adapter_path=noisy_distilled_adapter_ckpt,
        train_fn=train_student_with_noisy_distillation,
        train_kwargs={
            "teacher": teacher,
            "student": noisy_distilled_student,
            "feature_adapter": noisy_distilled_adapter,
            "clean_train_loader": train_loader,
            "noisy_train_loader": noisy_train_loader,
            "noisy_val_loader": noisy_val_loader,
            "cfg": cfg,
        },
        test_loader=noisy_test_loader,
        cfg=cfg,
        show_plot=show_plot,
    )

    if noisy_distilled_history is not None:
        histories["Student Distilled (Noisy)"] = noisy_distilled_history
        plot_training_curves(
            noisy_distilled_history,
            title="Student Distilled (Noisy)",
            show_plot=show_plot,
        )

    # -------------------------
    # 7. Ablations
    # -------------------------
    ablation_histories = run_ablation_suite(
        all_results=all_results,
        teacher=teacher,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        student_model_cls=StudentCNN,
        feature_adapter_cls=FeatureAdapter,
        show_plot=show_plot,
    )

    for name, hist in ablation_histories.items():
        if hist is not None:
            histories[name] = hist
            plot_training_curves(
                hist,
                title=name,
                show_plot=show_plot,
            )

    # -------------------------
    # 8. Global tradeoff plots
    # -------------------------
    plot_accuracy_calibration_tradeoff(
        all_results,
        title="All Models: Accuracy vs Calibration",
        show_plot=show_plot,
    )

    plot_parameter_accuracy_tradeoff(
        all_results,
        title="All Models: Parameter Count vs Accuracy",
        show_plot=show_plot,
    )

    plot_inference_accuracy_tradeoff(
        all_results,
        title="All Models: Time per Image vs Accuracy",
        show_plot=show_plot,
    )

    # -------------------------
    # 9. Save CSV
    # -------------------------
    csv_path = str(CHECKPOINT_DIR.parent / "model_metrics_summary.csv")
    save_metrics_to_csv(all_results, filename=csv_path)

    # -------------------------
    # 10. Model catalog
    # -------------------------
    model_names = {
        "core_models": [
            "Teacher DenseNet121",
            "Student Baseline",
            "Student Distilled",
        ],
        "calibration_models": [
            "Student Baseline + Temp Scaling",
            "Student Distilled + Temp Scaling",
        ],
        "robustness_models": [
            "Student Baseline (Noisy)",
            "Student Distilled (Noisy)",
        ],
        "ablation_models": [
            "Ablation: Hard Only",
            "Ablation: Hard + Soft",
            "Ablation: Hard + Soft + Features",
        ],
    }

    artifacts = {
        "config": cfg,
        "all_results": all_results,
        "histories": histories,
        "model_names": model_names,
    }

    return artifacts


if __name__ == "__main__":
    artifacts = run_full_experiment(show_plot=False)
    print("\nExperiment run complete.")
    print("Available artifact keys:", list(artifacts.keys()))