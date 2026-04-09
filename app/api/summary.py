# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:18:43 2026

@author: Phillip
"""

from fastapi import APIRouter
from ..services.experiment_service import ExperimentService

router = APIRouter()

@router.get("/summary")
def get_summary():
    return ExperimentService.get_summary()