# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:33:29 2026

@author: Phillip
"""

from dataclasses import dataclass
from pathlib import Path
import torch
import os

# ----------------------------
# Project Paths
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "chest_xray"
CHECKPOINT_DIR = PROJECT_ROOT / "research" / "checkpoints"
PLOTS_DIR = PROJECT_ROOT / "research" / "plots"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------
# Config Dataclass
# ----------------------------
@dataclass
class Config:
    data_dir: Path = DATA_DIR

    # image + batching
    image_size: int = 224
    batch_size: int = 16

    # training
    teacher_epochs: int = 5
    student_epochs: int = 5

    teacher_lr: float = 1e-4
    student_lr: float = 1e-3
    weight_decay: float = 1e-4

    # distillation
    temperature: float = 4.0
    alpha: float = 0.7
    beta: float = 0.5
    use_feature_distill: bool = True

    # noise experiments
    noise_std: float = 0.05
    noise_prob: float = 0.5

    # hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


cfg = Config()


# ----------------------------
# Utility Functions
# ----------------------------
def safe_name(name: str) -> str:
    return (
        name.replace(" ", "_")
        .replace(":", "")
        .replace("/", "_")
    )


def get_plot_path(name: str) -> str:
    return str(PLOTS_DIR / f"{safe_name(name)}.png")


def finalize_plot(name: str, show: bool = True):
    import matplotlib.pyplot as plt

    path = get_plot_path(name)
    plt.savefig(path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()

    print(f"Saved plot: {path}")