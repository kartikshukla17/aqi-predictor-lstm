from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import load_config, resolve


def load_and_clean(
    path: str | Path,
    date_column: str = "date",
    max_fill_days: int = 7,
    max_recent_missing_frac: float = 0.5,
) -> pd.DataFrame:
    """Load raw CSV, clean, and forward-fill ONLY short gaps.

    Rows inside long gaps (> max_fill_days) are dropped rather than filled,
    so the model isn't trained on stale values copied across multi-month
    sensor outages.

    Columns that are missing for >max_recent_missing_frac of the most recent
    365 rows are dropped entirely — they aren't available for inference, so
    training with them would create a feature mismatch at deploy time.
    """
    df = pd.read_csv(path, parse_dates=[date_column])
    df = df.sort_values(date_column).set_index(date_column)
    df = df[~df.index.duplicated(keep="last")]

    # Drop columns that aren't reliably available in recent data.
    recent = df.tail(365)
    sparse_cols = [
        c for c in df.columns
        if recent[c].isna().mean() > max_recent_missing_frac
    ]
    if sparse_cols:
        df = df.drop(columns=sparse_cols)

    # Daily index over the full range
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(full_idx)
    df.index.name = date_column

    # Fill only gaps up to max_fill_days; longer gaps stay NaN and get dropped
    df = df.ffill(limit=max_fill_days).bfill(limit=max_fill_days)
    df = df.dropna(how="any")

    for col in df.columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        df[col] = df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw AQI CSV")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw = resolve(cfg["paths"]["raw_data"])
    out = resolve(cfg["paths"]["cleaned_data"])

    df = load_and_clean(raw, cfg["data"]["date_column"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out)
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
