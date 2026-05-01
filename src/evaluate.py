"""Evaluate the trained model on the held-out test split.

Outputs:
- Console: overall + per-season RMSE / MAE / R² / MAPE
- reports/predictions_vs_actual.png
- reports/residuals.png
- reports/test_predictions.csv (date, actual, predicted, residual, season)
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import load_config, resolve
from .features import SEASON_MAP, add_features
from .predict import get_artifacts
from .preprocess import load_and_clean
from .sequences import build_sequences


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "n": int(len(y_true)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "MAPE": _mape(y_true, y_pred),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    target = cfg["data"]["target"]

    df = add_features(load_and_clean(resolve(cfg["paths"]["raw_data"]), cfg["data"]["date_column"]), target)

    splits, scaler = build_sequences(
        df,
        target=target,
        window=cfg["sequence"]["window"],
        train_frac=cfg["sequence"]["train_frac"],
        val_frac=cfg["sequence"]["val_frac"],
        scaler_path=None,
    )
    if len(splits.X_test) == 0:
        raise SystemExit("Test split is empty — increase data or reduce train_frac/val_frac.")

    model, _ = get_artifacts(args.config)
    target_idx = df.columns.get_loc(target)

    y_pred_scaled = model.predict(splits.X_test, verbose=0).ravel()
    dummy = np.zeros((len(y_pred_scaled), scaler.n_features_in_))
    dummy[:, target_idx] = y_pred_scaled
    y_pred = scaler.inverse_transform(dummy)[:, target_idx]
    dummy[:, target_idx] = splits.y_test
    y_true = scaler.inverse_transform(dummy)[:, target_idx]

    # Align dates: each test sample at row i corresponds to df row (test_start + window + i)
    n = len(df)
    test_start = int(n * (cfg["sequence"]["train_frac"] + cfg["sequence"]["val_frac"]))
    window = cfg["sequence"]["window"]
    test_dates = df.index[test_start + window : test_start + window + len(y_true)]

    results = pd.DataFrame({
        "date": test_dates,
        "actual": y_true,
        "predicted": y_pred,
        "residual": y_true - y_pred,
    })
    results["season"] = results["date"].dt.month.map(SEASON_MAP)

    reports_dir = resolve("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(reports_dir / "test_predictions.csv", index=False)

    overall = _metrics(y_true, y_pred)
    print("Overall:")
    for k, v in overall.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\nPer-season:")
    print(f"  {'season':<14} {'n':>5} {'RMSE':>8} {'MAE':>8} {'R2':>8} {'MAPE':>8}")
    for season, sub in results.groupby("season", sort=False):
        m = _metrics(sub["actual"].to_numpy(), sub["predicted"].to_numpy())
        print(f"  {season:<14} {m['n']:>5d} {m['RMSE']:>8.2f} {m['MAE']:>8.2f} {m['R2']:>8.3f} {m['MAPE']:>7.2f}%")

    # Plots
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(results["date"], results["actual"], label="Actual AQI", color="steelblue")
    ax.plot(results["date"], results["predicted"], label="Predicted AQI", color="tomato", linestyle="--")
    ax.set_title("AQI Prediction vs Actual — Bengaluru (Test Set)")
    ax.set_xlabel("Date"); ax.set_ylabel("AQI"); ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "predictions_vs_actual.png", dpi=120)

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(results["date"], results["residual"], color="darkslategray")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Residuals (Actual − Predicted) — Bengaluru")
    ax.set_xlabel("Date"); ax.set_ylabel("Residual")
    fig.tight_layout()
    fig.savefig(reports_dir / "residuals.png", dpi=120)

    print(f"\nWrote: {reports_dir}/test_predictions.csv, predictions_vs_actual.png, residuals.png")


if __name__ == "__main__":
    main()
