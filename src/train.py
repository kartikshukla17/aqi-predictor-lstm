from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import load_config, resolve
from .features import add_features
from .model import build_model
from .preprocess import load_and_clean
from .sequences import build_sequences


def _set_seeds(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        tf.config.experimental.enable_op_determinism()
    except ModuleNotFoundError:
        pass


def _load_callbacks():
    try:
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    except ModuleNotFoundError as exc:
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        raise RuntimeError(
            "TensorFlow is not available in this environment. "
            f"This project requires Python 3.10 or 3.11 for training, but the active interpreter is Python {version}. "
            "Recreate the virtual environment with `python3.11 -m venv .venv` (or `python3.10`) and reinstall dependencies."
        ) from exc
    return EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


def _inverse_target(scaler, target_idx: int, values: np.ndarray) -> np.ndarray:
    dummy = np.zeros((len(values), scaler.n_features_in_))
    dummy[:, target_idx] = values.ravel()
    return scaler.inverse_transform(dummy)[:, target_idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LSTM AQI model")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _set_seeds(args.seed)
    cfg = load_config(args.config)
    target = cfg["data"]["target"]

    raw_path = resolve(cfg["paths"]["raw_data"])
    cleaned_path = resolve(cfg["paths"]["cleaned_data"])
    model_path = resolve(cfg["paths"]["model"])
    scaler_path = resolve(cfg["paths"]["scaler"])

    if cleaned_path.exists():
        df = pd.read_csv(cleaned_path, parse_dates=[cfg["data"]["date_column"]])
        df = df.set_index(cfg["data"]["date_column"])
    else:
        df = load_and_clean(raw_path, cfg["data"]["date_column"])
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cleaned_path)

    df = add_features(df, target=target)

    output_steps = int(cfg["sequence"].get("forecast_horizon", 1))
    splits, scaler = build_sequences(
        df,
        target=target,
        window=cfg["sequence"]["window"],
        train_frac=cfg["sequence"]["train_frac"],
        val_frac=cfg["sequence"]["val_frac"],
        output_steps=output_steps,
        scaler_path=scaler_path,
    )

    model = build_model(
        input_shape=(splits.X_train.shape[1], splits.X_train.shape[2]),
        lstm_units=cfg["model"]["lstm_units"],
        dense_units=cfg["model"]["dense_units"],
        dropout=cfg["model"]["dropout"],
        output_steps=output_steps,
    )
    model.summary()

    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau = _load_callbacks()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=cfg["training"]["patience"], restore_best_weights=True),
        ModelCheckpoint(str(model_path), save_best_only=True),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=cfg["training"]["reduce_lr_factor"],
            patience=cfg["training"]["reduce_lr_patience"],
            min_lr=cfg["training"]["min_lr"],
        ),
    ]

    model.fit(
        splits.X_train,
        splits.y_train,
        validation_data=(splits.X_val, splits.y_val),
        epochs=cfg["training"]["epochs"],
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        callbacks=callbacks,
        verbose=1,
    )

    if len(splits.X_test) > 0:
        target_idx = df.columns.get_loc(target)
        y_pred_scaled = model.predict(splits.X_test, verbose=0)
        y_true_scaled = splits.y_test

        if output_steps == 1:
            y_pred = _inverse_target(scaler, target_idx, y_pred_scaled.ravel())
            y_true = _inverse_target(scaler, target_idx, y_true_scaled.ravel())
            rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            mae = float(mean_absolute_error(y_true, y_pred))
            r2 = float(r2_score(y_true, y_pred))
            print(f"Test — RMSE: {rmse:.2f} | MAE: {mae:.2f} | R²: {r2:.4f}")
        else:
            print(f"Test metrics per forecast horizon (n={len(y_pred_scaled)}):")
            print(f"  {'day':<5}{'RMSE':>8}{'MAE':>8}{'R²':>8}")
            for h in range(output_steps):
                yp = _inverse_target(scaler, target_idx, y_pred_scaled[:, h])
                yt = _inverse_target(scaler, target_idx, y_true_scaled[:, h])
                rmse = float(np.sqrt(mean_squared_error(yt, yp)))
                mae = float(mean_absolute_error(yt, yp))
                r2 = float(r2_score(yt, yp))
                print(f"  +{h+1:<4}{rmse:>8.2f}{mae:>8.2f}{r2:>8.3f}")
    else:
        print("Test split was empty; skipping evaluation.")


if __name__ == "__main__":
    main()
