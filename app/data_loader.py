# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:15:55 2026

@author: Phillip
"""

import json
from .config import PROCESSED_DATA_DIR


class DataStore:
    def __init__(self):
        with open(PROCESSED_DATA_DIR / "experiment_summary.json", "r", encoding="utf-8") as f:
            self.experiment_summary = json.load(f)

        with open(PROCESSED_DATA_DIR / "metrics_comparison.json", "r", encoding="utf-8") as f:
            self.metrics_comparison = json.load(f)

        with open(PROCESSED_DATA_DIR / "training_history.json", "r", encoding="utf-8") as f:
            self.training_history = json.load(f)

        with open(PROCESSED_DATA_DIR / "confusion_matrices.json", "r", encoding="utf-8") as f:
            self.confusion_matrices = json.load(f)

        with open(PROCESSED_DATA_DIR / "sample_predictions.json", "r", encoding="utf-8") as f:
            self.sample_predictions = json.load(f)

        with open(PROCESSED_DATA_DIR / "methodology.json", "r", encoding="utf-8") as f:
            self.methodology = json.load(f)


data_store = DataStore()