# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:17:33 2026

@author: Phillip
"""

from ..data_loader import data_store


class PredictionService:
    @staticmethod
    def get_sample_predictions():
        return data_store.sample_predictions