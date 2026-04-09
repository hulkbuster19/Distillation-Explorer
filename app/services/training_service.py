# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:17:09 2026

@author: Phillip
"""

from ..data_loader import data_store


class TrainingService:
    @staticmethod
    def get_training_history():
        return data_store.training_history