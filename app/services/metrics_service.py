# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:16:55 2026

@author: Phillip
"""

from ..data_loader import data_store


class MetricsService:
    @staticmethod
    def get_metrics():
        return data_store.metrics_comparison

    @staticmethod
    def get_confusion_matrices():
        return data_store.confusion_matrices