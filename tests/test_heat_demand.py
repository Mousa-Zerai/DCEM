"""Heat-demand cap and own IT load (offline)."""

import numpy as np
import pandas as pd
import pytest

from dcem import DCParams, simulate, simulate_profile
from dcem.heat import heat_demand_profile
from dcem.weather import year_index


def run(**kw):
    return simulate("City of Edinburgh", 2023, 1.0, weather_source="synthetic",
                    it_capacity_kw=10_000, **kw)


def test_generator_scales_and_is_seasonal():
    idx = year_index(2023, 1)
    t = 10 - 8 * np.cos(2 * np.pi * (np.arange(len(idx)) / 8760 - 15 / 365))
    d = heat_demand_profile(idx, t, 1000.0)
    assert d.sum() / 1000 == pytest.approx(1000.0, rel=1e-9)
    s = pd.Series(d, index=idx)
    assert s[s.index.month == 1].mean() > 3 * s[s.index.month == 7].mean()


def test_used_heat_never_exceeds_demand_or_supply():
    r = run(heat_demand_mwh=40_000)
    df = r.profile
    assert (df["used_heat_kw"] <= df["heat_demand_kw"] + 1e-9).all()
    assert (df["used_heat_kw"] <= df["recoverable_heat_kw"] + 1e-9).all()
    np.testing.assert_allclose(df["used_heat_kw"] + df["unmet_demand_kw"], df["heat_demand_kw"])
    np.testing.assert_allclose(df["surplus_heat_kw"] + df["used_heat_kw"], df["recoverable_heat_kw"])
    assert 0 < r.summary["recovered_heat_used_fraction"] < 1


def test_heat_pump_with_demand_balance():
    r = run(heat_demand_mwh=40_000, hp_supply_temp_c=70.0, hp_capacity_kw=4_000)
    df = r.profile
    assert df["used_heat_kw"].max() <= 4_000 + 1e-6
    cop = r.summary["hp_cop"]
    np.testing.assert_allclose(df["hp_electricity_kw"], df["used_heat_kw"] / cop)
    source = df["used_heat_kw"] - df["hp_electricity_kw"]
    np.testing.assert_allclose(df["surplus_heat_kw"], df["recoverable_heat_kw"] - source)
    assert (df["surplus_heat_kw"] >= -1e-9).all()


def test_supply_curve_with_demand_balance():
    r = run(heat_demand_mwh=40_000, hp_supply_curve=(-5.0, 80.0, 15.0, 65.0))
    df = r.profile
    np.testing.assert_allclose(df["hp_electricity_kw"], df["used_heat_kw"] / df["hp_cop"])
    source = df["used_heat_kw"] - df["hp_electricity_kw"]
    np.testing.assert_allclose(df["surplus_heat_kw"], df["recoverable_heat_kw"] - source, atol=1e-9)


def test_large_demand_uses_everything():
    r = run(heat_demand_mwh=10_000_000)
    assert r.summary["recovered_heat_used_fraction"] == pytest.approx(1.0, abs=1e-6)


def test_user_heat_demand_series():
    idx = year_index(2023, 1)
    r = run(heat_demand=pd.Series(1000.0, index=idx))
    assert r.profile["used_heat_kw"].max() <= 1000.0 + 1e-9
    assert r.metadata["heat_demand_source"] == "user series"


def test_own_it_load():
    idx = year_index(2023, 1)
    it = np.full(len(idx), 400.0)
    df, _ = simulate_profile(idx, np.full(len(idx), 10.0), DCParams(it_capacity_kw=500), it_kw=it)
    np.testing.assert_allclose(df["it_load_kw"], 400.0)
    with pytest.raises(ValueError):
        simulate_profile(idx, np.full(len(idx), 10.0), DCParams(), it_kw=it[:-1])
