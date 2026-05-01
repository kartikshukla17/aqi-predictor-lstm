"""CPCB India National Air Quality Index calculation.

Reference: Central Pollution Control Board, "National Air Quality Index"
(Sept 2014). https://cpcb.nic.in/

Each pollutant is mapped to a sub-index via piecewise-linear breakpoints.
The overall AQI is the maximum sub-index across pollutants. CPCB requires
at least three pollutants present, one of which must be PM2.5 or PM10.

Inputs are daily averages for PM2.5, PM10, NO2, SO2, NH3 (µg/m³),
8-hour averages for CO (mg/m³) and O3 (µg/m³).
"""
from __future__ import annotations

from dataclasses import dataclass

# (concentration_low, concentration_high, index_low, index_high) per pollutant
BREAKPOINTS: dict[str, list[tuple[float, float, float, float]]] = {
    "PM2.5": [
        (0, 30, 0, 50),
        (31, 60, 51, 100),
        (61, 90, 101, 200),
        (91, 120, 201, 300),
        (121, 250, 301, 400),
        (250, 1e9, 401, 500),
    ],
    "PM10": [
        (0, 50, 0, 50),
        (51, 100, 51, 100),
        (101, 250, 101, 200),
        (251, 350, 201, 300),
        (351, 430, 301, 400),
        (430, 1e9, 401, 500),
    ],
    "NO2": [
        (0, 40, 0, 50),
        (41, 80, 51, 100),
        (81, 180, 101, 200),
        (181, 280, 201, 300),
        (281, 400, 301, 400),
        (400, 1e9, 401, 500),
    ],
    "SO2": [
        (0, 40, 0, 50),
        (41, 80, 51, 100),
        (81, 380, 101, 200),
        (381, 800, 201, 300),
        (801, 1600, 301, 400),
        (1600, 1e9, 401, 500),
    ],
    "CO": [   # mg/m³
        (0, 1.0, 0, 50),
        (1.1, 2.0, 51, 100),
        (2.1, 10.0, 101, 200),
        (10.1, 17.0, 201, 300),
        (17.1, 34.0, 301, 400),
        (34.0, 1e9, 401, 500),
    ],
    "O3": [
        (0, 50, 0, 50),
        (51, 100, 51, 100),
        (101, 168, 101, 200),
        (169, 208, 201, 300),
        (209, 748, 301, 400),
        (748, 1e9, 401, 500),
    ],
    "NH3": [
        (0, 200, 0, 50),
        (201, 400, 51, 100),
        (401, 800, 101, 200),
        (801, 1200, 201, 300),
        (1201, 1800, 301, 400),
        (1800, 1e9, 401, 500),
    ],
}

# CPCB validity rule: PM2.5 or PM10 must be present, plus ≥2 other pollutants
REQUIRED_PRIMARIES = ("PM2.5", "PM10")
MIN_TOTAL_POLLUTANTS = 3


@dataclass
class AqiResult:
    aqi: float
    dominant_pollutant: str
    sub_indices: dict[str, float]


def sub_index(pollutant: str, value: float) -> float | None:
    """Piecewise-linear interpolation within the CPCB breakpoint band."""
    if value is None or value < 0 or pollutant not in BREAKPOINTS:
        return None
    for c_lo, c_hi, i_lo, i_hi in BREAKPOINTS[pollutant]:
        if c_lo <= value <= c_hi:
            return round(((i_hi - i_lo) / (c_hi - c_lo)) * (value - c_lo) + i_lo, 2)
    return None


def compute_aqi(**pollutants: float | None) -> AqiResult | None:
    """Compute overall CPCB AQI from per-pollutant daily averages.

    Pass values as keyword args matching BREAKPOINTS keys, e.g.:
        compute_aqi(**{"PM2.5": 75, "PM10": 120, "NO2": 55, "CO": 1.5})

    Returns None if CPCB validity rule fails (need PM2.5 or PM10 + 2 others).
    """
    indices: dict[str, float] = {}
    for name, value in pollutants.items():
        if value is None:
            continue
        idx = sub_index(name, float(value))
        if idx is not None:
            indices[name] = idx

    if len(indices) < MIN_TOTAL_POLLUTANTS:
        return None
    if not any(p in indices for p in REQUIRED_PRIMARIES):
        return None

    dominant = max(indices, key=indices.get)
    return AqiResult(aqi=indices[dominant], dominant_pollutant=dominant, sub_indices=indices)
