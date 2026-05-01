from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from .config import load_config, resolve


def classify_aqi(value: float) -> str:
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Satisfactory"
    if value <= 200:
        return "Moderate"
    if value <= 300:
        return "Poor"
    if value <= 400:
        return "Very Poor"
    return "Severe"


@lru_cache(maxsize=1)
def _load_artifacts(model_path: str, scaler_path: str):
    try:
        from tensorflow.keras.models import load_model
    except ModuleNotFoundError as exc:
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        raise RuntimeError(
            "TensorFlow is not available in this environment. "
            f"This project requires Python 3.10 or 3.11 for inference, but the active interpreter is Python {version}. "
            "Recreate the virtual environment with `python3.11 -m venv .venv` (or `python3.10`) and reinstall dependencies."
        ) from exc

    model = load_model(model_path)
    bundle = joblib.load(scaler_path)
    return model, bundle


def get_artifacts(config_path: str | Path = "config.yaml"):
    cfg = load_config(config_path)
    return _load_artifacts(
        str(resolve(cfg["paths"]["model"])),
        str(resolve(cfg["paths"]["scaler"])),
    )


def _prepare_window(recent_data: pd.DataFrame, bundle: dict) -> np.ndarray:
    columns: list[str] = bundle["columns"]
    window: int = bundle["window"]
    missing = set(columns) - set(recent_data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(recent_data) != window:
        raise ValueError(f"Expected {window} rows, got {len(recent_data)}")
    ordered = recent_data.reindex(columns=columns).astype(float)
    return bundle["scaler"].transform(ordered).reshape(1, window, -1)


def _inverse_target_value(scaler, target_idx: int, scaled: float) -> float:
    dummy = np.zeros((1, scaler.n_features_in_))
    dummy[0, target_idx] = scaled
    return float(scaler.inverse_transform(dummy)[0, target_idx])


def predict_aqi(recent_data: pd.DataFrame, config_path: str | Path = "config.yaml") -> dict:
    """Predict AQI for the next single day after `recent_data`."""
    model, bundle = get_artifacts(config_path)
    scaled = _prepare_window(recent_data, bundle)
    pred_scaled = np.atleast_1d(model.predict(scaled, verbose=0)[0])[0]
    aqi_value = _inverse_target_value(bundle["scaler"], bundle["target_idx"], pred_scaled)
    return {
        "predicted_aqi": round(aqi_value, 2),
        "category": classify_aqi(aqi_value),
    }


def forecast_aqi(
    recent_data: pd.DataFrame,
    steps: int,
    config_path: str | Path = "config.yaml",
) -> list[dict]:
    """Predict AQI for the next `steps` days as a single forward pass.

    The model must have been trained with output_steps >= steps.
    Returns list of {predicted_aqi, category}, one per future day in order.
    """
    model, bundle = get_artifacts(config_path)
    output_steps = int(bundle.get("output_steps", 1))
    if steps > output_steps:
        raise ValueError(
            f"Model was trained for {output_steps} step(s); requested {steps}. "
            "Retrain with a larger forecast_horizon in config.yaml."
        )
    scaled = _prepare_window(recent_data, bundle)
    preds = np.atleast_1d(model.predict(scaled, verbose=0)[0])
    out: list[dict] = []
    for i in range(steps):
        aqi_value = _inverse_target_value(bundle["scaler"], bundle["target_idx"], preds[i])
        out.append({
            "predicted_aqi": round(aqi_value, 2),
            "category": classify_aqi(aqi_value),
        })
    return out
