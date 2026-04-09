# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:18:54 2026

@author: Phillip
"""

from fastapi import APIRouter
from ..services.metrics_service import MetricsService

router = APIRouter()

@router.get("/metrics")
def get_metrics():
    return MetricsService.get_metrics()

@router.get("/confusion-matrices")
def get_confusion_matrices():
    return MetricsService.get_confusion_matrices()