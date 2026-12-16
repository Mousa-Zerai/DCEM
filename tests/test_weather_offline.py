"""Weather layer with the web requests faked (offline)."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from dcem import weather as W
from dcem.locations import from_coordinates

LOC = from_coordinates(55.95, -3.19, "Test site")


def _fake_archive(params):
    """Deterministic hourly data shaped like the Open-Meteo archive response."""
    start = pd.Timestamp(params["start_date"])
    end = pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23)
    idx = pd.date_range(start, end, freq="1h")
    doy = idx.day_of_year.to_numpy()
    temp = 9 - 6 * np.cos(2 * np.pi * (doy - 15) / 365) + 3 * np.cos(2 * np.pi * (idx.hour - 15) / 24)
    return {"hourly": {"time": idx.strftime("%Y-%m-%dT%H:%M").tolist(),
                       "temperature_2m": temp.round(2).tolist(),
                       "relative_humidity_2m": [80.0] * len(idx)}}


@pytest.fixture
def fake_api(monkeypatch):
    calls = []

    def fake(url, params, retries=5, timeout=90):
        calls.append((url, dict(params)))
        if url == W.ARCHIVE_URL:
            return _fake_archive(params)
        if url == W.GEOCODING_URL:
            return {"results": [
                {"name": "Perth", "latitude": -31.95, "longitude": 115.86, "country": "Australia",
                 "country_code": "AU", "admin1": "Western Australia", "elevation": 20},
                {"name": "Perth", "latitude": 56.40, "longitude": -3.43, "country": "United Kingdom",
                 "country_code": "GB", "admin1": "Scotland", "elevation": 30}]}
        raise AssertionError(url)

    monkeypatch.setattr(W, "_get_json", fake)
    return calls


def test_fetch_year_utc_complete_and_cached(fake_api):
    df = W.fetch_year(LOC, 2023)
    assert len(df) == 8760 and str(df.index.tz) == "UTC"
    assert fake_api[0][1]["timezone"] == "GMT" and fake_api[0][1]["models"] == "era5"
    n = len(fake_api)
    df2 = W.fetch_year(LOC, 2023)                     # from cache: no new request
    assert len(fake_api) == n
    pd.testing.assert_frame_equal(df, df2, check_freq=False)


def test_leap_year_and_best_match(fake_api):
    df = W.fetch_year(LOC, 2024, model="best_match")
    assert len(df) == 8784
    assert "models" not in fake_api[-1][1]


def test_missing_data_raises(monkeypatch):
    def gappy(url, params, retries=5, timeout=90):
        d = _fake_archive(params)
        d["hourly"]["temperature_2m"][100:200] = [None] * 100
        return d
    monkeypatch.setattr(W, "_get_json", gappy)
    with pytest.raises(RuntimeError, match="missing"):
        W.fetch_year(LOC, 2022)


def test_too_early_and_future_raise(fake_api):
    with pytest.raises(ValueError):
        W.fetch_year(LOC, 1900)
    with pytest.raises(ValueError):
        W.fetch_year(LOC, date.today().year + 2)


def test_historical_mode(fake_api):
    wx = W.get_weather(LOC, 2023)
    assert wx.mode == "historical" and "ERA5" in wx.description


def test_future_analogue_and_normals(fake_api):
    year = date.today().year + 3
    a = W.get_weather(LOC, year, future_method="analogue", warming_c=1.0, n_ref_years=3)
    assert a.mode == "future-analogue" and not a.hourly.isna().any().any()
    assert a.details["warming_c"] == 1.0 and "analogue_year" in a.details
    n = W.get_weather(LOC, year, future_method="normals", n_ref_years=3)
    assert n.mode == "future-normals"
    m = n.hourly["temperature_2m"].groupby(n.hourly.index.month).mean()
    assert m[7] > m[1] + 8
    with pytest.raises(ValueError):
        W.get_weather(LOC, year, future_method="nope")


def test_current_year_hybrid(fake_api):
    year = date.today().year
    if date.today() - timedelta(days=W.ERA5_LAG_DAYS) < date(year, 1, 1):
        pytest.skip("too early in the year for observed data")
    wx = W.get_weather(LOC, year, n_ref_years=2)
    assert wx.mode == "hybrid" and not wx.hourly.isna().any().any()
    assert "real_until" in wx.details


def test_redate_leap_to_non_leap_and_back():
    leap = W.synthetic_year(2024)
    non = W._redate(leap, 2023)
    assert len(non) == 8760
    back = W._redate(non, 2028)
    assert len(back) == 8784 and not back.isna().any().any()
    feb29 = back[(back.index.month == 2) & (back.index.day == 29)]["temperature_2m"].to_numpy()
    feb28 = back[(back.index.month == 2) & (back.index.day == 28)]["temperature_2m"].to_numpy()
    np.testing.assert_allclose(feb29, feb28)


def test_geocode_prefers_named_country(fake_api):
    loc = W.geocode("Perth, United Kingdom")
    assert loc.country == "United Kingdom" and loc.source == "geocoded"
    first = W.geocode("Perth")
    assert first.country == "Australia"


def test_geocode_not_found(monkeypatch):
    monkeypatch.setattr(W, "_get_json", lambda *a, **k: {"results": []})
    with pytest.raises(ValueError, match="not found"):
        W.geocode("Nowhere-at-all")


def test_bad_source_and_timestep():
    with pytest.raises(ValueError):
        W.get_weather(LOC, 2023, source="nope")
    with pytest.raises(ValueError):
        W.year_index(2023, 0.75)


def test_resample_coarser_than_hourly():
    wx = W.synthetic_year(2023)
    three = W.resample_to_timestep(wx, 2023, 3.0)
    assert len(three) == 2920
    np.testing.assert_allclose(three["temperature_2m"].iloc[0], wx["temperature_2m"].iloc[:3].mean())


class _Resp:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_get_json_retries_then_succeeds(monkeypatch):
    import requests
    seq = [_Resp(429, {}), _Resp(500, {}), _Resp(200, {"ok": 1})]
    monkeypatch.setattr(requests, "get", lambda *a, **k: seq.pop(0))
    monkeypatch.setattr(W.time, "sleep", lambda s: None)
    assert W._get_json("https://x", {}, retries=3) == {"ok": 1}


def test_get_json_api_error_and_give_up(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(200, {"error": True, "reason": "bad"}))
    monkeypatch.setattr(W.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        W._get_json("https://x", {}, retries=2)
