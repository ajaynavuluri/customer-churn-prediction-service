"""FastAPI application for customer churn predictions."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from churn_service.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    Prediction,
)

app = FastAPI(
    title="Customer Churn Prediction Service",
    description="Predict customer churn using a model trained on Telco customer data.",
    version="0.1.0",
)


@lru_cache(maxsize=1)
def get_model() -> Any:
    path = Path(os.getenv("MODEL_PATH", "artifacts/churn_model.joblib"))
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found at {path}. Run the training command first.")
    return joblib.load(path)


def make_prediction(model: Any, customer: CustomerFeatures) -> Prediction:
    row = pd.DataFrame([customer.model_dump()])
    probability = float(model.predict_proba(row)[0, 1])
    return Prediction(
        churn_prediction=int(probability >= 0.5),
        churn_probability=probability,
        model_version=os.getenv("MODEL_VERSION", "local"),
    )


@app.get("/health")
def health() -> dict[str, str | bool]:
    model_path = Path(os.getenv("MODEL_PATH", "artifacts/churn_model.joblib"))
    return {"status": "ok", "model_ready": model_path.is_file()}


@app.post("/predict", response_model=Prediction)
def predict(customer: CustomerFeatures) -> Prediction:
    try:
        model = get_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return make_prediction(model, customer)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    try:
        model = get_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return BatchPredictionResponse(
        predictions=[make_prediction(model, customer) for customer in request.customers]
    )
