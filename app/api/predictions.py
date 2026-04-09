# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:19:42 2026

@author: Phillip
"""

from fastapi import APIRouter
from ..services.prediction_service import PredictionService

router = APIRouter()

@router.get("/sample-predictions")
def get_sample_predictions():
    return PredictionService.get_sample_predictions()