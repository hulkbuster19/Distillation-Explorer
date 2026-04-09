# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:15:36 2026

@author: Phillip
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
STATIC_DIR = PROJECT_ROOT / "app" / "static"