"""Tests for the CPCB AQI calculator."""
from __future__ import annotations

import pytest

from src.aqi_calc import compute_aqi, sub_index


class TestSubIndex:
    @pytest.mark.parametrize(
        "pollutant,value,expected_band",
        [
            ("PM2.5", 0, (0, 0)),
            ("PM2.5", 30, (50, 50)),
            ("PM2.5", 60, (100, 100)),
            ("PM2.5", 75, (101, 200)),     # mid-band
            ("PM10", 100, (100, 100)),
            ("PM10", 250, (200, 200)),
            ("CO", 1.0, (50, 50)),
            ("O3", 50, (50, 50)),
            ("NH3", 200, (50, 50)),
        ],
    )
    def test_band_boundaries(self, pollutant: str, value: float, expected_band: tuple[float, float]) -> None:
        idx = sub_index(pollutant, value)
        assert idx is not None
        assert expected_band[0] <= idx <= expected_band[1]

    def test_negative_returns_none(self) -> None:
        assert sub_index("PM2.5", -5) is None

    def test_unknown_pollutant_returns_none(self) -> None:
        assert sub_index("Pb", 0.5) is None  # not in our table


class TestComputeAqi:
    def test_dominant_pollutant_wins(self) -> None:
        # PM2.5=120 → 300 (band edge), PM10=80 → 80, NO2=30 → ~37 → AQI dominated by PM2.5
        r = compute_aqi(**{"PM2.5": 120, "PM10": 80, "NO2": 30})
        assert r is not None
        assert r.dominant_pollutant == "PM2.5"
        assert r.aqi == 300.0

    def test_returns_none_without_primary(self) -> None:
        # No PM2.5 or PM10 → invalid
        r = compute_aqi(**{"NO2": 50, "SO2": 30, "CO": 1.5})
        assert r is None

    def test_returns_none_with_too_few_pollutants(self) -> None:
        r = compute_aqi(**{"PM2.5": 60, "PM10": 100})
        assert r is None

    def test_minimum_valid_set(self) -> None:
        # PM2.5 + 2 others → valid
        r = compute_aqi(**{"PM2.5": 60, "NO2": 40, "CO": 1.0})
        assert r is not None
        assert r.aqi == 100  # PM2.5=60 → 100

    def test_skips_none_values(self) -> None:
        r = compute_aqi(**{"PM2.5": 60, "PM10": None, "NO2": 40, "CO": 1.0})
        assert r is not None

    def test_known_textbook_value(self) -> None:
        # CPCB worked example: PM2.5=90 → sub_index 200 (band edge)
        assert sub_index("PM2.5", 90) == 200.0
