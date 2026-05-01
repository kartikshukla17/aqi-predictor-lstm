from __future__ import annotations

import pandas as pd

SEASON_MAP = {
    12: "winter", 1: "winter", 2: "winter",
    3: "summer", 4: "summer", 5: "summer",
    6: "monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon",
    10: "post_monsoon", 11: "post_monsoon",
}

SEASON_COLUMNS = [f"season_{s}" for s in ("monsoon", "post_monsoon", "summer", "winter")]


def add_features(df: pd.DataFrame, target: str = "AQI") -> pd.DataFrame:
    df = df.copy()
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    df["rolling_mean_7d"] = df[target].rolling(7).mean()
    df["rolling_std_7d"] = df[target].rolling(7).std()
    df["lag_1"] = df[target].shift(1)
    df["lag_7"] = df[target].shift(7)

    season = df.index.month.map(SEASON_MAP)
    season_dummies = pd.get_dummies(season, prefix="season").astype(int)
    season_dummies.index = df.index
    for col in SEASON_COLUMNS:
        if col not in season_dummies.columns:
            season_dummies[col] = 0
    df = pd.concat([df, season_dummies[SEASON_COLUMNS]], axis=1)

    df = df.dropna()
    return df
