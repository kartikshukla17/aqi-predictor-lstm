"""One-shot import of the Kaggle 'Air Quality Data in India' archive into data/raw/.

Usage:
    python -m src.ingest_kaggle --input "/path/to/archive (1)" --city Bengaluru
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import load_config, resolve

KEEP_COLUMNS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3", "AQI"]


def prepare(input_dir: Path, city: str) -> pd.DataFrame:
    src = input_dir / "city_day.csv"
    if not src.exists():
        raise FileNotFoundError(f"city_day.csv not found in {input_dir}")

    df = pd.read_csv(src, parse_dates=["Date"])
    df = df[df["City"] == city].copy()
    if df.empty:
        raise ValueError(f"No rows found for city={city!r} in {src}")

    df = df.rename(columns={"Date": "date"})
    df = df[["date"] + KEEP_COLUMNS]
    df = df.dropna(subset=["AQI"]).sort_values("date").reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to the extracted Kaggle archive directory")
    parser.add_argument("--city", default="Bengaluru")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = resolve(cfg["paths"]["raw_data"])

    df = prepare(Path(args.input).expanduser(), args.city)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    span = f"{df['date'].min().date()} → {df['date'].max().date()}"
    print(f"Wrote {len(df)} rows ({span}) to {out}")


if __name__ == "__main__":
    main()
