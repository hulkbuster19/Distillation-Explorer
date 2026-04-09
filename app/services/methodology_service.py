# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:18:00 2026

@author: Phillip
"""

from ..data_loader import data_store


class MethodologyService:
    @staticmethod
    def get_methodology():
        return data_store.methodology