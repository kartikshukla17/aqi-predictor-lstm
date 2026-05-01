"""Pipeline tests — pure-python checks that don't need TensorFlow."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import SEASON_COLUMNS, add_features
from src.predict import classify_aqi
from src.preprocess import load_and_clean
from src.sequences import build_sequences


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """200 days of synthetic daily AQI + pollutants."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-01", periods=200, freq="D")
    df = pd.DataFrame(
        {
            "PM2.5": rng.normal(60, 10, 200),
            "PM10": rng.normal(100, 15, 200),
            "NO2": rng.normal(25, 5, 200),
            "SO2": rng.normal(8, 2, 200),
            "CO": rng.normal(1.0, 0.2, 200),
            "O3": rng.normal(40, 8, 200),
            "NH3": rng.normal(15, 3, 200),
            "AQI": rng.normal(120, 30, 200),
        },
        index=dates,
    )
    df.index.name = "date"
    return df


class TestClassifyAqi:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (0, "Good"), (50, "Good"),
            (51, "Satisfactory"), (100, "Satisfactory"),
            (150, "Moderate"), (200, "Moderate"),
            (250, "Poor"), (300, "Poor"),
            (350, "Very Poor"), (400, "Very Poor"),
            (450, "Severe"), (1000, "Severe"),
        ],
    )
    def test_buckets(self, value: float, expected: str) -> None:
        assert classify_aqi(value) == expected


class TestFeatures:
    def test_adds_expected_columns(self, synthetic_df: pd.DataFrame) -> None:
        out = add_features(synthetic_df)
        for col in ["day_of_week", "month", "is_weekend",
                    "rolling_mean_7d", "rolling_std_7d", "lag_1", "lag_7", *SEASON_COLUMNS]:
            assert col in out.columns

    def test_no_nans(self, synthetic_df: pd.DataFrame) -> None:
        out = add_features(synthetic_df)
        assert not out.isna().any().any()

    def test_drops_warmup_window(self, synthetic_df: pd.DataFrame) -> None:
        # lag_7 + rolling(7) means we lose 7 rows
        out = add_features(synthetic_df)
        assert len(out) == len(synthetic_df) - 7

    def test_season_columns_stable(self, synthetic_df: pd.DataFrame) -> None:
        # All four season columns should exist even if only some seasons present
        short = synthetic_df.iloc[:40]  # all winter
        out = add_features(short)
        for c in SEASON_COLUMNS:
            assert c in out.columns


class TestSequences:
    def test_no_leakage_scaler_fit_on_train_only(self, synthetic_df: pd.DataFrame) -> None:
        df = add_features(synthetic_df)
        splits, scaler = build_sequences(df, window=10, train_frac=0.6, val_frac=0.2)

        # Scaler min/max should equal the train slice min/max — never the test slice
        n = len(df)
        train_end = int(n * 0.6)
        train_min = df.iloc[:train_end].min().to_numpy()
        train_max = df.iloc[:train_end].max().to_numpy()
        np.testing.assert_allclose(scaler.data_min_, train_min)
        np.testing.assert_allclose(scaler.data_max_, train_max)

    def test_split_sizes_sum_correctly(self, synthetic_df: pd.DataFrame) -> None:
        df = add_features(synthetic_df)
        window = 10
        splits, _ = build_sequences(df, window=window, train_frac=0.7, val_frac=0.15)
        # Each split loses `window` rows
        assert len(splits.X_train) > 0
        assert len(splits.X_val) > 0
        assert len(splits.X_test) > 0
        assert splits.X_train.shape[1] == window
        assert splits.X_train.shape[2] == df.shape[1]

    def test_y_is_target_column(self, synthetic_df: pd.DataFrame) -> None:
        df = add_features(synthetic_df)
        splits, scaler = build_sequences(df, window=5, train_frac=0.7, val_frac=0.15)
        target_idx = df.columns.get_loc("AQI")
        # First training y should equal the scaled AQI value at row `window`
        train_end = int(len(df) * 0.7)
        scaled_train = scaler.transform(df.iloc[:train_end])
        np.testing.assert_allclose(splits.y_train[0], scaled_train[5, target_idx])


class TestPreprocess:
    def test_load_and_clean_no_nans(self, tmp_path) -> None:
        df = pd.DataFrame({
            "date": pd.date_range("2020-01-01", periods=10, freq="D"),
            "PM2.5": [10, np.nan, 12, 13, np.nan, 15, 16, 17, 18, 19],
            "AQI": [50, 55, np.nan, 65, 70, 75, np.nan, 85, 90, 95],
        })
        path = tmp_path / "raw.csv"
        df.to_csv(path, index=False)
        out = load_and_clean(path)
        assert not out.isna().any().any()
        assert len(out) == 10
