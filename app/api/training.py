# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:19:31 2026

@author: Phillip
"""

from fastapi import APIRouter
from ..services.training_service import TrainingService

router = APIRouter()

@router.get("/training-history")
def get_training_history():
    return TrainingService.get_training_history()