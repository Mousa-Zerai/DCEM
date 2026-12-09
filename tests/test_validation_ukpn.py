"""The UKPN calibration recovers known parameters from synthetic sites (offline)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dcem import DCParams, simulate
from dcem.weather import synthetic_year

pytest.importorskip("pyarrow")
SPEC = importlib.util.spec_from_file_location(
    "vukpn", Path(__file__).parents[1] / "validation" / "validate_demand_ukpn.py")
vukpn = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vukpn)

TRUTH = dict(daily_fourier=(-0.02, -0.015, 0.005, -0.001),
             dow_profile=(1.0, 1.006, 1.006, 1.004, 1.003, 0.99, 0.991),
             noise_sd=0.02, noise_tau_h=5.0, white_sd=0.006, cooling_slope_above=0.04)


@pytest.fixture(scope="module")
def setup():
    weather = simulate(vukpn.LONDON, 2023, 0.5, weather_source="synthetic").weather
    daily_t = weather.hourly["temperature_2m"].resample("1D").mean()
    daily_t.index = daily_t.index.tz_convert(None)
    rows = []
    for k in range(5):
        r = simulate(vukpn.LONDON, 2023, 0.5, DCParams(seed=10 + k, **TRUTH), weather=weather)
        ratio = r.profile["total_load_kw"].to_numpy() / (3 * r.profile["total_load_kw"].max())
        ratio[:400] = 0.0                    # offline start
        ratio[1000] *= 8                     # spike
        rows.append(pd.DataFrame({"site": f"DC{k}", "dc_type": "Enterprise", "voltage": "HV",
                                  "utc": r.profile["datetime"], "ratio": ratio}))
    return pd.concat(rows), weather, daily_t


def test_cleaning(setup):
    raw, _, _ = setup
    _, log = vukpn.clean(raw, 2023)
    assert log["kept"].all()
    assert (log["zeros"] == 400).all() and (log["spikes"] >= 1).all()


def test_parameter_recovery(setup):
    raw, weather, daily_t = setup
    d, _ = vukpn.clean(raw, 2023)
    rows, curves = [], {}
    for site, g in d.groupby("site"):
        m = vukpn.shape_noise_metrics(pd.DatetimeIndex(g["utc"]), g["ratio"].to_numpy())
        dl = g.set_index("utc")["ratio"].resample("1D").mean()
        dl.index = dl.index.tz_convert(None)
        wm = vukpn.weather_metrics(dl, daily_t, detrend=False)
        curves[site] = {"_profile": m.pop("_profile"), "_dow": m.pop("_dow"), "_month": wm.pop("_month")}
        rows.append({"site": site, "dc_type": "Enterprise", **m, **wm})
    sites = pd.DataFrame(rows)
    target = vukpn.target_for(sites, curves, "Enterprise")
    p = vukpn.calibrate(target, DCParams(dc_type="enterprise"), 2023, daily_t, weather)
    assert p.cooling_slope_above == pytest.approx(0.04, rel=0.15)
    np.testing.assert_allclose(p.daily_fourier, TRUTH["daily_fourier"], atol=0.003)
    np.testing.assert_allclose(p.dow_profile, TRUTH["dow_profile"], atol=0.004)
    assert np.hypot(p.noise_sd, p.white_sd) == pytest.approx(np.hypot(0.02, 0.006), rel=0.15)
    assert p.noise_tau_h == pytest.approx(5.0, rel=0.3)
