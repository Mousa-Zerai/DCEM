"""Tests that download ERA5 from Open-Meteo. Skipped with: pytest -m "not network"."""

import pandas as pd
import pytest

from dcem import get_weather, resolve_location, simulate

pytestmark = pytest.mark.network


def test_era5_year_is_utc_and_complete():
    loc = resolve_location("City of Edinburgh")
    wx = get_weather(loc, 2023)
    assert wx.mode == "historical"
    h = wx.hourly
    assert len(h) == 8760 and str(h.index.tz) == "UTC"
    assert not h.isna().any().any()
    # Edinburgh: plausible annual mean and seasonal order
    assert 7 < h["temperature_2m"].mean() < 12
    m = h["temperature_2m"].groupby(h.index.month).mean()
    assert m[7] > m[1] + 8
    assert h["relative_humidity_2m"].between(0, 100).all()


def test_geocoded_international_city():
    r = simulate("Singapore", 2023, 1.0)
    assert r.location.source == "geocoded"
    assert r.summary["mean_temp_c"] > 25
    edi = simulate("City of Edinburgh", 2023, 1.0)
    assert r.summary["annual_pue"] > edi.summary["annual_pue"]


def test_future_year_analogue():
    loc = resolve_location("Aberdeen")
    wx = get_weather(loc, 2031, warming_c=0.5)
    assert wx.mode == "future-analogue" and len(wx.hourly) == 8760
    assert not wx.hourly.isna().any().any()
