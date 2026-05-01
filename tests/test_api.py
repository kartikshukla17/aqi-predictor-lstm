"""API integration tests — require a trained model in models/."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "lstm_aqi.keras"
SCALER_PATH = ROOT / "models" / "scaler.pkl"

requires_model = pytest.mark.skipif(
    not (MODEL_PATH.exists() and SCALER_PATH.exists()),
    reason="Trained model not found — run `python -m src.train` first",
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    from api.app import app
    return TestClient(app)


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@requires_model
def test_schema_returns_columns(client: TestClient) -> None:
    r = client.get("/schema")
    assert r.status_code == 200
    body = r.json()
    assert "AQI" in body["columns"]
    assert body["window"] == 30


@requires_model
def test_predict_happy_path(client: TestClient) -> None:
    from src.features import add_features
    from src.preprocess import load_and_clean

    schema = client.get("/schema").json()
    df = add_features(load_and_clean(ROOT / "data" / "raw" / "bengaluru_aqi.csv"))
    recent = df.iloc[-schema["window"]:][schema["columns"]]
    payload = {"columns": list(recent.columns), "data": recent.values.tolist()}

    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["predicted_aqi"], (int, float))
    assert body["category"] in {"Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"}


@requires_model
def test_predict_rejects_wrong_window(client: TestClient) -> None:
    schema = client.get("/schema").json()
    payload = {
        "columns": schema["columns"],
        "data": [[0.0] * len(schema["columns"])] * 5,  # only 5 rows, expects 30
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 422


@requires_model
def test_predict_rejects_missing_columns(client: TestClient) -> None:
    schema = client.get("/schema").json()
    cols_minus_one = schema["columns"][:-1]
    payload = {
        "columns": cols_minus_one,
        "data": [[0.0] * len(cols_minus_one)] * schema["window"],
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
