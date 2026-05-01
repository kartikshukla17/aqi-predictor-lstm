from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


@dataclass
class SplitArrays:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def _windows(
    arr: np.ndarray,
    target_idx: int,
    window: int,
    output_steps: int = 1,
    dates: pd.DatetimeIndex | None = None,
    max_gap_days: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding windows of inputs and (multi-step) targets.

    For output_steps=1, y has shape (n,). For output_steps=K, y has shape (n, K).
    Windows that span gaps in `dates` are skipped — both inside the input window
    and across the target horizon.
    """
    X, y = [], []
    n = len(arr)
    for i in range(window, n - output_steps + 1):
        if dates is not None:
            span_dates = dates[i - window : i + output_steps]
            spans = (span_dates[1:] - span_dates[:-1]).days
            if spans.max() > max_gap_days:
                continue
        X.append(arr[i - window : i])
        if output_steps == 1:
            y.append(arr[i, target_idx])
        else:
            y.append(arr[i : i + output_steps, target_idx])
    return np.array(X), np.array(y)


def build_sequences(
    df: pd.DataFrame,
    target: str = "AQI",
    window: int = 30,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    output_steps: int = 1,
    scaler_path: str | Path | None = None,
) -> tuple[SplitArrays, MinMaxScaler]:
    """Chronological split → fit scaler on train only → window each split."""
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df)
    val_scaled = scaler.transform(val_df)
    test_scaled = scaler.transform(test_df)

    target_idx = df.columns.get_loc(target)
    train_dates = train_df.index if isinstance(train_df.index, pd.DatetimeIndex) else None
    val_dates = val_df.index if isinstance(val_df.index, pd.DatetimeIndex) else None
    test_dates = test_df.index if isinstance(test_df.index, pd.DatetimeIndex) else None
    X_train, y_train = _windows(train_scaled, target_idx, window, output_steps, train_dates)
    X_val, y_val = _windows(val_scaled, target_idx, window, output_steps, val_dates)
    X_test, y_test = _windows(test_scaled, target_idx, window, output_steps, test_dates)

    if scaler_path is not None:
        Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler": scaler,
                "columns": list(df.columns),
                "target_idx": target_idx,
                "window": window,
                "output_steps": output_steps,
            },
            scaler_path,
        )

    return (
        SplitArrays(X_train, y_train, X_val, y_val, X_test, y_test),
        scaler,
    )
