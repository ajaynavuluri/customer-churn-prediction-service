import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

import churn_service.api as api

client = TestClient(api.app)

CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 840.0,
}


class StubModel:
    def predict_proba(self, frame: pd.DataFrame):
        assert len(frame) >= 1
        return np.tile([0.2, 0.8], (len(frame), 1))


def test_health_and_prediction(monkeypatch):
    monkeypatch.setattr(api, "get_model", lambda: StubModel())

    assert client.get("/health").status_code == 200
    response = client.post("/predict", json=CUSTOMER)

    assert response.status_code == 200
    assert response.json()["churn_prediction"] == 1
    assert response.json()["churn_probability"] == 0.8


def test_batch_prediction(monkeypatch):
    monkeypatch.setattr(api, "get_model", lambda: StubModel())
    response = client.post("/predict/batch", json={"customers": [CUSTOMER, CUSTOMER]})

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_missing_model_returns_service_unavailable(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    api.get_model.cache_clear()

    response = client.post("/predict", json=CUSTOMER)

    assert response.status_code == 503
    api.get_model.cache_clear()
