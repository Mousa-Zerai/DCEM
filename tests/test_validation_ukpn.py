"""The UKPN validation recovers known parameters from synthetic sites (offline)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dcem import DCParams, simulate

pytest.importorskip("pyarrow")
SPEC = importlib.util.spec_from_file_location(
    "vukpn", Path(__file__).parents[1] / "validation" / "validate_demand_ukpn.py")
vukpn = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vukpn)

TRUTH = dict(daily_amplitude=0.04, peak_hour=13.0, weekend_drop=0.03,
             noise_sd=0.02, noise_tau_h=8.0)


def _fake_site(seed, weather):
    r = simulate(vukpn.LONDON, 2023, 0.5, DCParams(seed=seed, **TRUTH), weather=weather)
    tot = r.profile["total_load_kw"].to_numpy()
    ratio = tot / (3 * tot.max())
    ratio[:400] = 0.0                    # offline start
    ratio[1000] *= 8                     # spike
    return r.profile["datetime"], ratio, r.weather


def test_cleaning_and_parameter_recovery():
    weather = simulate(vukpn.LONDON, 2023, 0.5, weather_source="synthetic").weather
    rows = []
    for k in range(4):
        t, ratio, _ = _fake_site(10 + k, weather)
        rows.append(pd.DataFrame({"site": f"DC{k}", "dc_type": "Enterprise", "voltage": "HV",
                                  "utc": t, "ratio": ratio}))
    raw = pd.concat(rows)
    d, log = vukpn.clean(raw, 2023)
    assert log["kept"].all()
    assert (log["zeros"] == 400).all() and (log["spikes"] >= 1).all()
    sites, _ = vukpn.site_table(d)
    target = {k: sites[k].median() for k in vukpn.SCALARS}
    p = vukpn.calibrate(target, DCParams(dc_type="enterprise"), 2023, weather)
    assert p.peak_hour == pytest.approx(13.0, abs=0.3)
    assert p.daily_amplitude == pytest.approx(0.04, rel=0.1)
    assert p.weekend_drop == pytest.approx(0.03, abs=0.01)
    assert p.noise_sd == pytest.approx(0.02, rel=0.15)
    assert p.noise_tau_h == pytest.approx(8.0, rel=0.3)
