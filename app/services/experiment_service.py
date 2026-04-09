# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:16:39 2026

@author: Phillip
"""

from ..data_loader import data_store


class ExperimentService:
    @staticmethod
    def get_summary():
        return data_store.experiment_summary