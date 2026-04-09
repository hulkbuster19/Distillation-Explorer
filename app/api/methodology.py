# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:19:57 2026

@author: Phillip
"""

from fastapi import APIRouter
from ..services.methodology_service import MethodologyService

router = APIRouter()

@router.get("/methodology")
def get_methodology():
    return MethodologyService.get_methodology()