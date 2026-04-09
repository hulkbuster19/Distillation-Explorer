# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 22:20:23 2026

@author: Phillip
"""

from pathlib import Path
import json

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def load_json(name: str):
    with open(DATA_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def root():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/summary")
def get_summary():
    return load_json("experiment_summary.json")


@app.get("/metrics")
def get_metrics():
    return load_json("metrics_comparison.json")


@app.get("/methodology")
def get_methodology():
    return load_json("methodology.json")


@app.get("/training-history")
def get_training_history():
    return load_json("training_history.json")


@app.get("/confusion-matrices")
def get_confusion_matrices():
    return load_json("confusion_matrices.json")


@app.get("/reliability-diagrams")
def get_reliability_diagrams():
    return load_json("reliability_diagrams.json")


@app.get("/tradeoff-plots")
def get_tradeoff_plots():
    return load_json("tradeoff_plots.json")


@app.get("/model-catalog")
def get_model_catalog():
    return load_json("model_catalog.json")


@app.get("/sample-predictions")
def get_sample_predictions():
    sample_path = DATA_DIR / "sample_predictions.json"
    if sample_path.exists():
        return load_json("sample_predictions.json")
    return []