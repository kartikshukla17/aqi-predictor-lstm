from __future__ import annotations

from datetime import timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import load_config, resolve
from src.features import add_features
from src.predict import classify_aqi, forecast_aqi, get_artifacts, predict_aqi
from src.preprocess import load_and_clean

app = FastAPI(title="AQI Bengaluru API", version="1.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class AQIRequest(BaseModel):
    columns: list[str] = Field(..., description="Feature column names")
    data: list[list[float]] = Field(..., description="Rows: window-many timesteps × len(columns)")


class AQIResponse(BaseModel):
    predicted_aqi: float
    category: str


class HistoryPoint(BaseModel):
    date: str
    aqi: float
    category: str


class ForecastPoint(BaseModel):
    date: str
    predicted_aqi: float
    category: str


@lru_cache(maxsize=1)
def _features_df() -> pd.DataFrame:
    cfg = load_config()
    raw = resolve(cfg["paths"]["raw_data"])
    df = add_features(load_and_clean(raw, cfg["data"]["date_column"]), cfg["data"]["target"])
    return df


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/schema")
def schema() -> dict:
    _, bundle = get_artifacts()
    return {
        "columns": bundle["columns"],
        "window": bundle["window"],
        "target_idx": bundle["target_idx"],
    }


@app.post("/predict", response_model=AQIResponse)
def predict(req: AQIRequest) -> AQIResponse:
    try:
        df = pd.DataFrame(req.data, columns=req.columns)
        result = predict_aqi(df)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return AQIResponse(**result)


@app.get("/predict/latest", response_model=AQIResponse)
def predict_latest() -> AQIResponse:
    """Predict the next day using the last `window` rows of the local dataset."""
    _, bundle = get_artifacts()
    df = _features_df()
    window = bundle["window"]
    if len(df) < window:
        raise HTTPException(status_code=503, detail="Not enough history available")
    return AQIResponse(**predict_aqi(df.iloc[-window:][bundle["columns"]]))


@app.get("/history", response_model=list[HistoryPoint])
def history(days: int = Query(90, ge=1, le=2000)) -> list[HistoryPoint]:
    """Return the last `days` actual AQI values from the dataset."""
    df = _features_df()
    tail = df.tail(days)
    return [
        HistoryPoint(date=d.strftime("%Y-%m-%d"), aqi=float(v), category=classify_aqi(float(v)))
        for d, v in tail["AQI"].items()
    ]


@app.get("/forecast", response_model=list[ForecastPoint])
def forecast(days: int = Query(7, ge=1, le=30)) -> list[ForecastPoint]:
    """Direct multi-step forecast — single forward pass returns N days.

    The model emits a vector of length `output_steps` (set in config.yaml under
    sequence.forecast_horizon). Requests for `days > output_steps` get 422.
    """
    _, bundle = get_artifacts()
    df = _features_df()
    window = bundle["window"]
    if len(df) < window:
        raise HTTPException(status_code=503, detail="Not enough history available")

    try:
        results = forecast_aqi(df.iloc[-window:][bundle["columns"]], steps=days)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    last_date = df.index[-1]
    return [
        ForecastPoint(
            date=(last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d"),
            predicted_aqi=r["predicted_aqi"],
            category=r["category"],
        )
        for i, r in enumerate(results)
    ]
