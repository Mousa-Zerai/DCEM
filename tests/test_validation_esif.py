"""The ESIF analysis recovers a known cooling hinge, units and heat-reuse pattern (offline)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dcem.weather import synthetic_year

pytest.importorskip("pyarrow")
SPEC = importlib.util.spec_from_file_location(
    "vesif", Path(__file__).parents[1] / "validation" / "validate_esif.py")
ve = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ve)


def _fake(tmp_path):
    rng = np.random.default_rng(0)
    fp, fw = [], []
    for y in (2023, 2024):
        wx = synthetic_year(y, mean_c=10, annual_amp_c=11, daily_amp_c=7, seed=y)
        idx = pd.date_range(f"{y}-01-01", f"{y + 1}-01-01", freq="30min", inclusive="left", tz="UTC")
        t = np.interp(idx.asi8, wx.index.asi8, wx["temperature_2m"].to_numpy())
        rh = np.clip(55 - 1.2 * (t - 10) + rng.normal(0, 8, len(idx)), 8, 100)
        twb = ve.stull_wet_bulb(t, rh)
        it = 800 + rng.normal(0, 10, len(idx))
        cool = it * (0.015 + 0.0025 * np.maximum(twb - 8, 0))
        pue = (it + cool + 8 + 6 + 5) / it
        share = np.where(np.isin(idx.month, [12, 1, 2]), 0.35, np.where(np.isin(idx.month, [6, 7, 8]), 0.05, 0.2))
        local = idx.tz_convert("America/Denver").tz_localize(None)
        fp.append(pd.DataFrame({"ts": local, "cooling_kw": cool, "hvac_kw": 6.0, "it_power_kw": it,
                                "pump_kw": 8.0, "plug_and_light_kw": 5.0, "pue": pue,
                                "energy_reuse": pue - share, "day": local.day}))
        fw.append(pd.DataFrame({"ts": local, "outside_air_temp": t * 9 / 5 + 32,
                                "outside_air_humidity": rh, "day": local.day}))
    p, w = tmp_path / "x_PUE.parquet", tmp_path / "x_outside.parquet"
    pd.concat(fp).to_parquet(p)
    pd.concat(fw).to_parquet(w)
    return p, w


def test_esif_pipeline(tmp_path):
    p, w = _fake(tmp_path)
    df = ve.load(p, w, tz="America/Denver")
    assert df.attrs["temp_unit"].startswith("F")
    assert 2 * 8700 < len(df) < 2 * 8800
    cool, _ = ve.overhead_columns(df)
    h_wb = ve.hinge_fit(df["t_wb"], cool / df["it_power_kw"])
    h_db = ve.hinge_fit(df["outside_air_temp"], cool / df["it_power_kw"])
    assert h_wb["t_base_c"] == pytest.approx(8.0, abs=0.5)
    assert h_wb["r2"] > h_db["r2"]
    assert h_wb["slope_above_abs"] == pytest.approx(0.0025, rel=0.1)
    reuse, _ = ve.heat_reuse(df)
    assert reuse["reuse_winter_share_DJF"] == pytest.approx(0.35, abs=0.01)
    assert reuse["reuse_summer_share_JJA"] == pytest.approx(0.05, abs=0.01)
    pred, _ = ve.driven_prediction(df[df.index.year == 2023], df[df.index.year == 2024], "t_wb",
                                   h_wb["t_base_c"], h_wb["slope_above_rel"], h_wb["slope_below_rel"])
    assert pred["test"]["overhead_r2"] > 0.95
    assert abs(pred["test"]["overhead_bias_pct"]) < 2


def test_published_file_format(tmp_path):
    """Real files: outdoor_* names, 'ere' column, junk 'energy_reuse', 1970 rows, UTC."""
    p, w = _fake(tmp_path)
    pw, wx = pd.read_parquet(p), pd.read_parquet(w)
    utc = lambda d: d["ts"].dt.tz_localize("America/Denver", ambiguous="NaT",  # noqa: E731
                                           nonexistent="shift_forward").dt.tz_convert("UTC").dt.tz_localize(None)
    pw["ts"], wx["ts"] = utc(pw), utc(wx)
    pw = pw.rename(columns={"energy_reuse": "ere"}).assign(energy_reuse=-4.0, tags=None)
    wx = wx.rename(columns={"outside_air_temp": "outdoor_air_temp",
                            "outside_air_humidity": "outdoor_air_humidity"}).assign(unit="outside", tags=None)
    wx.loc[wx.index[0], "ts"] = pd.Timestamp("1970-01-01")
    p2, w2 = tmp_path / "real_PUE.parquet", tmp_path / "real_outside.parquet"
    pw.dropna(subset=["ts"]).to_parquet(p2)
    wx.dropna(subset=["ts"]).to_parquet(w2)
    df = ve.load(p2, w2)                                 # default tz is UTC
    assert df.index.min().year >= 2023
    assert df.attrs["temp_unit"].startswith("F")
    reuse, _ = ve.heat_reuse(df)                         # from 'ere', not the junk column
    assert reuse["reuse_winter_share_DJF"] == pytest.approx(0.35, abs=0.01)
    by_year = ve.heat_reuse_by_year(df)
    assert list(by_year.index) == [2023, 2024] and (by_year["reuse_share_of_it"] > 0).all()
    only = ve.load(p2, w2, years=ve.parse_years("2024"))
    assert set(only.index.year) == {2024}
    assert ve.parse_years("2017-2019,2022") == [2017, 2018, 2019, 2022]
