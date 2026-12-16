"""Core model tests (offline: synthetic weather)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from dcem import DCParams, simulate, simulate_profile
from dcem.model import DC_TYPES, ar1_noise
from dcem.weather import resample_to_timestep, synthetic_year, year_index


def run(year=2023, dt=1.0, **kw):
    return simulate("East Lothian", year, dt, weather_source="synthetic", **kw)


# ── time grid ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("year,dt,n", [(2023, 1, 8760), (2024, 1, 8784),
                                        (2023, 0.5, 17520), (2024, 0.5, 17568)])
def test_row_counts_full_year(year, dt, n):
    r = run(year, dt)
    assert len(r.profile) == n
    assert r.profile["datetime"].iloc[0] == pd.Timestamp(f"{year}-01-01", tz="UTC")
    last = pd.Timestamp(f"{year + 1}-01-01", tz="UTC") - pd.Timedelta(hours=dt)
    assert r.profile["datetime"].iloc[-1] == last


def test_resample_takes_weather_at_step_midpoint():
    wx = synthetic_year(2023)
    hh = resample_to_timestep(wx, 2023, 0.5)
    assert len(hh) == 17520 and not hh.isna().any().any()
    hourly = wx["temperature_2m"].to_numpy()
    # step [00:00, 00:30) -> value at 00:15; step [00:30, 01:00) -> value at 00:45
    np.testing.assert_allclose(hh["temperature_2m"].iloc[0], 0.75 * hourly[0] + 0.25 * hourly[1])
    np.testing.assert_allclose(hh["temperature_2m"].iloc[1], 0.25 * hourly[0] + 0.75 * hourly[1])
    h1 = resample_to_timestep(wx, 2023, 1.0)
    np.testing.assert_allclose(h1["temperature_2m"].iloc[0], 0.5 * (hourly[0] + hourly[1]))


# ── energy balance and PUE ────────────────────────────────────────────────

def test_energy_balance_closes():
    df = run().profile
    total = df["it_load_kw"] + df["cooling_load_kw"] + df["infrastructure_kw"]
    np.testing.assert_allclose(df["total_load_kw"], total, rtol=1e-12)
    np.testing.assert_allclose(df["actual_pue"], df["total_load_kw"] / df["it_load_kw"])
    assert (df["waste_heat_kw"] <= df["total_load_kw"]).all()
    assert (df["recoverable_heat_kw"] <= df["waste_heat_kw"]).all()
    assert (df["actual_pue"] >= 1.0).all()


@pytest.mark.parametrize("pue", [1.1, 1.3, 1.6, 2.0])
def test_annual_mode_hits_target(pue):
    r = run(pue=pue, pue_mode="annual")
    assert r.summary["annual_pue"] == pytest.approx(pue, abs=1e-9)


def test_reference_mode_responds_to_climate():
    p = DCParams(pue=1.4)                       # free-cooling threshold 12 °C
    idx = year_index(2023, 1)
    cold, _ = simulate_profile(idx, np.full(len(idx), 2.0), p)
    ref, _ = simulate_profile(idx, np.full(len(idx), 12.0), p)
    hot, _ = simulate_profile(idx, np.full(len(idx), 25.0), p)
    pue = lambda d: d["total_load_kw"].sum() / d["it_load_kw"].sum()  # noqa: E731
    assert pue(ref) == pytest.approx(1.4, abs=1e-9)
    assert pue(cold) == pytest.approx(1.4, abs=1e-9)      # flat in free cooling
    assert pue(hot) > pue(ref)


@pytest.mark.parametrize("mode", ["reference", "annual"])
def test_cooling_never_switches_off_at_low_utilisation(mode):
    idx = year_index(2023, 1)
    t = np.linspace(-5, 25, len(idx))
    for u in (0.1, 0.2, 0.3, 0.65):
        with warnings.catch_warnings():
            warnings.simplefilter("error")          # no fallback warning any more
            df, info = simulate_profile(idx, t, DCParams(base_utilization=u, pue_mode=mode))
        assert info["cooling_coefficient"] > 0.2
        hot, cold = df["outdoor_temp_c"] > 20, df["outdoor_temp_c"] < 5
        assert (df.loc[hot, "cooling_load_kw"] / df.loc[hot, "it_load_kw"]).mean() > \
               (df.loc[cold, "cooling_load_kw"] / df.loc[cold, "it_load_kw"]).mean()


def test_cooling_hinge():
    from dcem.model import temperature_factor
    p = DCParams(cooling_t_base_c=12, cooling_slope_above=0.03, cooling_slope_below=0.0).resolved()
    f = temperature_factor(np.array([-5.0, 12.0, 22.0]), p)
    np.testing.assert_allclose(f, [1.0, 1.0, 1.3])


def test_two_harmonic_shape_and_dow_profile():
    four = (-0.02, -0.015, 0.004, 0.0)
    dow = (0.995, 1.005, 1.005, 1.004, 1.003, 0.99, 0.99)
    p = DCParams(daily_fourier=four, dow_profile=dow, noise_sd=0.0, white_sd=0.0)
    idx = year_index(2023, 0.5)
    df, _ = simulate_profile(idx, np.full(len(idx), 10.0), p)
    h = (np.arange(48) + 0.5) / 2
    w = 2 * np.pi * h / 24
    expect = 1 + four[0] * np.cos(w) + four[1] * np.sin(w) + four[2] * np.cos(2 * w)
    mon = df[df["datetime"].dt.day_of_week == 0]
    prof = mon.groupby(mon["datetime"].dt.hour * 2 + mon["datetime"].dt.minute // 30)["utilisation"].mean()
    np.testing.assert_allclose(prof.to_numpy(), 0.65 * 0.995 * expect, rtol=1e-9)
    r = p.resolved()
    assert r.weekend_drop == pytest.approx(1 - 0.99 / np.mean(dow[:5]))


def test_white_noise_adds_step_variance():
    idx = year_index(2023, 0.5)
    a, _ = simulate_profile(idx, np.full(len(idx), 10.0), DCParams(noise_sd=0.01, white_sd=0.0))
    b, _ = simulate_profile(idx, np.full(len(idx), 10.0), DCParams(noise_sd=0.01, white_sd=0.01))
    assert b["utilisation"].diff().std() > 2 * a["utilisation"].diff().std()


def test_legacy_mode_matches_original_equations():
    p = DCParams(pue=1.4, pue_mode="legacy")
    idx = year_index(2023, 1)
    t = np.linspace(-5, 30, len(idx))
    df, _ = simulate_profile(idx, t, p)
    f = np.clip(1 + 0.02 * (t - 15), 0.7, 1.5)
    np.testing.assert_allclose(df["cooling_load_kw"], 0.8 * 0.4 * df["it_load_kw"] * f)
    np.testing.assert_allclose(df["infrastructure_kw"], 0.08 * 500 * 1.4)


def test_half_hourly_energy_matches_hourly():
    h = run(2023, 1.0).summary
    hh = run(2023, 0.5).summary
    for k in ("it_energy_mwh", "total_energy_mwh", "recoverable_heat_mwh"):
        assert hh[k] == pytest.approx(h[k], rel=0.005)


def test_energy_scales_with_capacity():
    a = run(it_capacity_kw=500).summary
    b = run(it_capacity_kw=50_000).summary
    assert b["total_energy_mwh"] == pytest.approx(100 * a["total_energy_mwh"], rel=1e-9)


# ── IT load shape ─────────────────────────────────────────────────────────

def test_daily_peak_hour():
    p = DCParams(noise_sd=0.0, white_sd=0.0, weekend_drop=0.0, peak_hour=14.0)
    idx = year_index(2023, 0.5)
    df, _ = simulate_profile(idx, np.full(len(idx), 15.0), p, longitude=0.0)
    by_hour = df.groupby(df["datetime"].dt.hour + df["datetime"].dt.minute / 60)["it_load_kw"].mean()
    assert by_hour.idxmax() in (13.5, 14.0)


def test_weekend_is_lower_on_saturday_and_sunday():
    p = DCParams(noise_sd=0.0, white_sd=0.0, daily_amplitude=0.0, weekend_drop=0.05)
    idx = year_index(2024, 1)
    df, _ = simulate_profile(idx, np.full(len(idx), 15.0), p)
    dow = df.groupby(df["datetime"].dt.day_of_week)["utilisation"].mean()
    assert dow[5] == pytest.approx(0.65 * 0.95)
    assert dow[6] == pytest.approx(0.65 * 0.95)
    assert all(dow[d] == pytest.approx(0.65) for d in range(5))


def test_no_seasonal_term_by_default():
    p = DCParams(noise_sd=0.0, white_sd=0.0)
    idx = year_index(2023, 1)
    df, _ = simulate_profile(idx, np.full(len(idx), 15.0), p)
    m = df.groupby(df["datetime"].dt.month)["utilisation"].mean()
    assert m.max() - m.min() < 0.005


def test_ar1_noise_statistics():
    rng = np.random.default_rng(1)
    x = ar1_noise(200_000, sd=0.02, tau_h=10.0, dt_h=0.5, rng=rng)
    assert x.std() == pytest.approx(0.02, rel=0.05)
    lag1 = np.corrcoef(x[:-1], x[1:])[0, 1]
    assert lag1 == pytest.approx(np.exp(-0.05), abs=0.01)


def test_reproducible_with_seed_and_independent_of_weather_noise():
    a = run(seed=7).profile["it_load_kw"].to_numpy()
    b = run(seed=7).profile["it_load_kw"].to_numpy()
    c = run(seed=8).profile["it_load_kw"].to_numpy()
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_idle_power_raises_it_floor():
    a = run(idle_fraction=0.0).summary["mean_it_kw"]
    b = run(idle_fraction=0.4).summary["mean_it_kw"]
    assert b == pytest.approx(500 * (0.4 + 0.6 * a / 500), rel=1e-6)


@pytest.mark.parametrize("dc_type", list(DC_TYPES))
def test_all_presets_run(dc_type):
    r = run(dc_type=dc_type)
    assert 0 < r.summary["mean_utilisation"] <= 1


# ── heat pump ─────────────────────────────────────────────────────────────

def test_heat_pump_energy_balance():
    r = run(hp_supply_temp_c=70.0, cooling_tech="air")
    df = r.profile
    np.testing.assert_allclose(df["delivered_heat_kw"],
                               df["recoverable_heat_kw"] + df["hp_electricity_kw"])
    cop = r.summary["hp_cop"]
    assert 2.0 < cop < 6.0
    np.testing.assert_allclose(df["delivered_heat_kw"] / df["hp_electricity_kw"], cop)


def test_heat_pump_supply_curve_varies_cop():
    r = run(hp_supply_curve=(-5.0, 80.0, 15.0, 65.0))
    df = r.profile
    cold, mild = df["outdoor_temp_c"] < 0, df["outdoor_temp_c"] > 15
    assert df.loc[cold, "hp_supply_temp_c"].min() > df.loc[mild, "hp_supply_temp_c"].max() - 1e-9
    assert df.loc[mild, "hp_cop"].mean() > df.loc[cold, "hp_cop"].mean()
    np.testing.assert_allclose(df["delivered_heat_kw"],
                               df["recoverable_heat_kw"] + df["hp_electricity_kw"])
    seasonal = df["delivered_heat_kw"].sum() / df["hp_electricity_kw"].sum()
    assert r.summary["hp_cop"] == pytest.approx(seasonal)


def test_no_heat_pump_when_source_hot_enough():
    r = run(hp_supply_temp_c=40.0, cooling_tech="liquid")
    assert r.profile["hp_electricity_kw"].sum() == 0


# ── input checks ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [dict(pue=0.9), dict(base_utilization=0), dict(it_capacity_kw=-1),
                                 dict(dc_type="nope"), dict(pue_mode="x"), dict(recovery_fraction=2)])
def test_invalid_inputs_raise(bad):
    with pytest.raises(ValueError):
        run(**bad)


def test_temperature_nan_raises():
    idx = year_index(2023, 1)
    t = np.full(len(idx), 10.0)
    t[5] = np.nan
    with pytest.raises(ValueError):
        simulate_profile(idx, t, DCParams())


@pytest.mark.parametrize("dc_type", ["colocation", "enterprise"])
def test_variability_levels_order(dc_type):
    from dcem.model import utilisation_profile
    idx = year_index(2023, 0.5)
    sd, amp = {}, {}
    for v in ("low", "median", "high"):
        p = DCParams(dc_type=dc_type, variability=v).resolved()
        u = utilisation_profile(idx, p)
        sd[v] = np.std(np.diff(u))
        amp[v] = np.hypot(p.daily_fourier[0], p.daily_fourier[1])
    assert sd["low"] < sd["median"] < sd["high"]
    assert amp["low"] < amp["median"] < amp["high"]


def test_variability_errors_and_overrides():
    with pytest.raises(ValueError):
        DCParams(variability="huge").resolved()
    with pytest.raises(ValueError):
        DCParams(dc_type="hpc", variability="high").resolved()
    p = DCParams(variability="high", noise_sd=0.001).resolved()
    assert p.noise_sd == 0.001                      # explicit value wins
