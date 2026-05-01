"""Pull recent measurements from the OpenAQ v3 API and append to data/raw/.

Usage:
    python -m src.ingest_openaq --days 30 --merge
    python -m src.ingest_openaq --days 365 --city Bengaluru --merge

Requires OPENAQ_API_KEY in .env (see .env.example).
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from .aqi_calc import compute_aqi
from .config import load_config, resolve

API_ROOT = "https://api.openaq.org/v3"

# OpenAQ parameter name → our column name
PARAMETER_RENAME = {
    "pm25": "PM2.5", "pm10": "PM10", "no2": "NO2",
    "so2": "SO2", "co": "CO", "o3": "O3", "nh3": "NH3",
}
POLLUTANT_COLUMNS = list(PARAMETER_RENAME.values())

# OpenAQ reports µg/m³ universally; CPCB AQI table for CO uses mg/m³
CO_UNIT_DIVISOR = 1000.0

STALE_THRESHOLD_DAYS = 7  # skip stations that haven't reported in this many days


def _session(api_key: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({"X-API-Key": api_key, "Accept": "application/json"})
    return s


def _bengaluru_locations(session: requests.Session, city: str) -> list[dict]:
    """Return live Bengaluru locations and their sensor metadata."""
    resp = session.get(f"{API_ROOT}/locations", params={"iso": "IN", "limit": 1000})
    resp.raise_for_status()
    items = resp.json().get("results", [])
    needle = city.lower()

    cutoff = datetime.now(timezone.utc) - timedelta(days=STALE_THRESHOLD_DAYS)
    fresh: list[dict] = []
    for loc in items:
        name = (loc.get("name") or "").lower()
        locality = (loc.get("locality") or "").lower()
        if needle not in name and needle not in locality:
            continue
        last = (loc.get("datetimeLast") or {}).get("utc")
        if not last:
            continue
        try:
            last_dt = datetime.fromisoformat(last.replace("Z", "+00:00"))
        except ValueError:
            continue
        if last_dt < cutoff:
            continue
        fresh.append(loc)
    return fresh


def _sensors_by_parameter(locations: list[dict]) -> dict[str, list[int]]:
    """Map OpenAQ parameter name → list of sensor IDs across all live stations."""
    result: dict[str, list[int]] = {p: [] for p in PARAMETER_RENAME}
    for loc in locations:
        for sensor in loc.get("sensors", []) or []:
            param = sensor.get("parameter", {}).get("name")
            if param in result:
                result[param].append(sensor["id"])
    return result


def _fetch_sensor_daily(session: requests.Session, sensor_id: int, days: int) -> pd.DataFrame:
    """Fetch up to `days` of daily aggregates for one sensor."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()
    rows: list[dict] = []
    page = 1
    while True:
        resp = session.get(
            f"{API_ROOT}/sensors/{sensor_id}/measurements/daily",
            params={"datetime_from": since, "limit": 1000, "page": page},
        )
        if resp.status_code != 200:
            return pd.DataFrame()
        results = resp.json().get("results", [])
        if not results:
            break
        for r in results:
            local_dt = (r.get("period", {}) or {}).get("datetimeFrom", {}).get("local")
            if not local_dt:
                continue
            rows.append({
                "date": pd.to_datetime(local_dt).normalize().tz_localize(None),
                "parameter": r.get("parameter", {}).get("name"),
                "value": r.get("value"),
            })
        if len(results) < 1000:
            break
        page += 1
    return pd.DataFrame(rows)


def fetch_daily_aqi(api_key: str, city: str, days: int) -> pd.DataFrame:
    """Returns a DataFrame with date + pollutant columns + computed AQI."""
    session = _session(api_key)
    locations = _bengaluru_locations(session, city)
    if not locations:
        raise RuntimeError(f"No fresh OpenAQ stations found for {city!r}")
    print(f"Found {len(locations)} fresh stations for {city}")

    sensor_map = _sensors_by_parameter(locations)
    frames: list[pd.DataFrame] = []
    for parameter, sensor_ids in sensor_map.items():
        for sid in sensor_ids:
            df = _fetch_sensor_daily(session, sid, days)
            if not df.empty:
                df["parameter"] = parameter  # ensure consistency
                frames.append(df)

    if not frames:
        raise RuntimeError("No measurements returned from any sensor")

    raw = pd.concat(frames, ignore_index=True).dropna(subset=["date", "parameter", "value"])

    # Average across stations per (date, parameter), then pivot wide
    daily = (
        raw.groupby(["date", "parameter"], as_index=False)["value"].mean()
           .pivot(index="date", columns="parameter", values="value")
           .rename(columns=PARAMETER_RENAME)
           .reset_index()
    )
    for col in POLLUTANT_COLUMNS:
        if col not in daily.columns:
            daily[col] = pd.NA

    # Unit conversion: OpenAQ reports CO in µg/m³, CPCB AQI uses mg/m³
    if "CO" in daily.columns:
        daily["CO"] = pd.to_numeric(daily["CO"], errors="coerce") / CO_UNIT_DIVISOR

    def _aqi_for_row(row: pd.Series) -> float | None:
        values = {c: row[c] for c in POLLUTANT_COLUMNS if pd.notna(row[c])}
        result = compute_aqi(**values)
        return result.aqi if result else None

    daily["AQI"] = daily.apply(_aqi_for_row, axis=1)
    return daily[["date"] + POLLUTANT_COLUMNS + ["AQI"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--city", default="Bengaluru")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--merge", action="store_true",
                        help="Merge into existing raw CSV instead of overwriting")
    args = parser.parse_args()

    load_dotenv(resolve(".env"))
    api_key = os.environ.get("OPENAQ_API_KEY")
    if not api_key:
        print("Missing OPENAQ_API_KEY (see .env.example).", file=sys.stderr)
        sys.exit(2)

    cfg = load_config(args.config)
    out = resolve(cfg["paths"]["raw_data"])

    daily = fetch_daily_aqi(api_key, args.city, args.days)
    valid = daily["AQI"].notna().sum()
    print(f"Computed AQI for {valid}/{len(daily)} days "
          f"(others lacked PM2.5/PM10 + 2 pollutants)")

    daily = daily.dropna(subset=["AQI"]).copy()

    if args.merge and out.exists():
        existing = pd.read_csv(out, parse_dates=["date"])
        daily = (
            pd.concat([existing, daily])
              .drop_duplicates(subset=["date"], keep="last")
              .sort_values("date")
              .reset_index(drop=True)
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out, index=False)
    if len(daily):
        print(f"Wrote {len(daily)} rows to {out} "
              f"({daily['date'].min().date()} → {daily['date'].max().date()})")
    else:
        print(f"Wrote {len(daily)} rows to {out}")


if __name__ == "__main__":
    main()
