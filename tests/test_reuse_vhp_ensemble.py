"""Energy-reuse KPIs, the VHP hand-off table, heat-pump capacity and ensembles (offline)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dcem import DCParams, simulate, simulate_ensemble
from dcem.cli import main as cli_main

ROOT = Path(__file__).parents[1]


def run(**kw):
    return simulate("Edinburgh", 2023, 1.0, weather_source="synthetic", **kw)


# ── Heat accounting and KPIs ───────────────────────────────────────────────

def test_source_heat_balance_with_heat_pump():
    r = run(it_capacity_kw=10_000, hp_supply_curve=(-5, 80, 15, 65), heat_demand_mwh=30_000)
    df, s = r.profile, r.summary
    # source heat taken + surplus = recoverable heat, every step
    np.testing.assert_allclose(df["source_heat_used_kw"] + df["surplus_heat_kw"],
                               df["recoverable_heat_kw"], rtol=1e-9)
    # heat delivered to the network = source heat + heat-pump electricity
    np.testing.assert_allclose(df["used_heat_kw"], df["source_heat_used_kw"] + df["hp_electricity_kw"],
                               rtol=1e-9)
    assert (df["used_heat_kw"] <= df["heat_demand_kw"] + 1e-9).all()
    assert s["source_heat_used_mwh"] == pytest.approx(s["recoverable_heat_mwh"] - s["surplus_heat_mwh"])
    assert s["used_heat_mwh"] > s["source_heat_used_mwh"]       # heat pump adds its electricity


def test_reuse_kpis():
    r = run(it_capacity_kw=10_000, hp_supply_temp_c=70, heat_demand_mwh=30_000)
    s = r.summary
    assert s["erf"] == pytest.approx(s["source_heat_used_mwh"] / s["total_energy_mwh"])
    assert s["ere"] == pytest.approx((s["total_energy_mwh"] - s["source_heat_used_mwh"])
                                     / s["it_energy_mwh"])
    assert 0 < s["erf"] <= s["erf_potential"] < 1
    assert s["ere"] < s["annual_pue"]
    # without a heat demand only the potential is known
    s0 = run(it_capacity_kw=10_000).summary
    assert "erf" not in s0 and s0["erf_potential"] == pytest.approx(
        s0["recoverable_heat_mwh"] / s0["total_energy_mwh"])


def test_direct_use_kpis_without_heat_pump():
    s = run(it_capacity_kw=10_000, heat_demand_mwh=5_000).summary
    assert s["source_heat_used_mwh"] == pytest.approx(s["used_heat_mwh"])


def test_hp_capacity_caps_delivery_without_demand():
    free = run(hp_supply_temp_c=70).profile
    cap = 0.9 * free["delivered_heat_kw"].min()
    r = run(hp_supply_temp_c=70, hp_capacity_kw=cap)
    df = r.profile
    assert df["delivered_heat_kw"].max() <= cap + 1e-9
    np.testing.assert_allclose(df["hp_electricity_kw"], df["delivered_heat_kw"] / df["hp_cop"])


# ── VHP hand-off ───────────────────────────────────────────────────────────

def test_vhp_table_without_heat_pump():
    v = run().vhp_table()
    assert list(v.columns[:5]) == ["datetime_utc", "dc_electricity_kw", "outdoor_temp_c",
                                   "heat_available_source_kw", "heat_source_temp_c"]
    np.testing.assert_allclose(v["heat_available_supply_kw"], v["heat_available_source_kw"])
    assert len(v) == 8760


@pytest.mark.parametrize("demand_kw", [None, 100.0, 2000.0])
def test_direct_use_vhp_respects_capacity_before_dispatch(demand_kw):
    # At 40% recovery this alternating IT load yields 400 or 1,000 kW at source.
    it = np.tile([1000.0, 2500.0], 4380)
    demand = None if demand_kw is None else np.full(len(it), demand_kw)
    r = run(it_capacity_kw=3000, it_kw=it, cooling_heat_fraction=0.0,
            recovery_fraction=0.4, hp_capacity_kw=500.0, heat_demand=demand)
    v = r.vhp_table()
    expected = np.minimum(0.4 * it, 500.0)
    np.testing.assert_allclose(v["heat_available_source_kw"], 0.4 * it)
    np.testing.assert_allclose(v["heat_available_supply_kw"], expected)
    if demand is not None:
        np.testing.assert_allclose(r.profile["used_heat_kw"], np.minimum(expected, demand))


def test_vhp_table_with_heat_pump_and_capacity():
    r = run(hp_supply_curve=(-5, 80, 15, 65))
    v = r.vhp_table()
    # uncapped: supply-side heat = source heat · COP/(COP − 1), i.e. source + electricity
    np.testing.assert_allclose(v["heat_available_supply_kw"] * (1 - v["hp_electricity_per_heat"]),
                               v["heat_available_source_kw"], rtol=1e-9)
    assert v["supply_temp_c"].between(65, 80).all()
    cap = float(v["heat_available_supply_kw"].quantile(0.5))
    vc = run(hp_supply_curve=(-5, 80, 15, 65), hp_capacity_kw=cap).vhp_table()
    assert vc["heat_available_supply_kw"].max() <= cap + 1e-9


def test_save_and_cli_write_vhp_csv(tmp_path):
    paths = run(hp_supply_temp_c=70).save(tmp_path, csv=False, vhp=True)
    v = pd.read_csv(paths["vhp"])
    assert v["datetime_utc"].iloc[0] == "2023-01-01T00:00:00Z"
    out = tmp_path / "cli"
    assert cli_main(["run", "Edinburgh", "--year", "2023", "--weather", "synthetic",
                     "--hp-supply-temp", "70", "--hp-capacity", "200",
                     "--heat-demand-mwh", "1500", "--vhp", "--no-csv", "--out", str(out)]) == 0
    assert len(list(out.glob("*_vhp.csv"))) == 1


# ── Input checks ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [
    dict(hp_supply_curve=(15, 65, -5, 80)),
    dict(hp_supply_curve=(-5, 80, 15)),
    dict(cooling_heat_fraction=1.5),
    dict(hp_carnot_efficiency=0.0),
    dict(hp_capacity_kw=-1.0),
    dict(u_min=0.5, u_max=0.4),
])
def test_bad_inputs_rejected(bad):
    with pytest.raises(ValueError):
        DCParams(**bad).resolved()


# ── Ensembles ──────────────────────────────────────────────────────────────

def test_ensemble_bands_and_members():
    e = simulate_ensemble("Edinburgh", 2023, 1.0, n=6, weather_source="synthetic",
                          it_capacity_kw=1000)
    b = e.bands
    assert len(b) == 8760 and len(e.summaries) == 6
    q = b["total_load_kw"]
    assert (q[0.1] <= q[0.5] + 1e-9).all() and (q[0.5] <= q[0.9] + 1e-9).all()
    assert (q[0.9] - q[0.1]).mean() > 0                # members differ (noise)
    assert e.summaries["seed"].nunique() == 6
    # annual energy hardly depends on the noise; peak demand does
    sq = e.summary_quantiles()
    spread = lambda k: (sq.loc[k, 0.9] - sq.loc[k, 0.1]) / sq.loc[k, 0.5]  # noqa: E731
    assert spread("total_energy_mwh") < spread("peak_total_kw")


def test_ensemble_spread_cycles_variability():
    e = simulate_ensemble("Edinburgh", 2023, 1.0, n=6, spread=True, weather_source="synthetic")
    assert e.summaries["variability"].value_counts().to_dict() == {"low": 2, "median": 2, "high": 2}
    with pytest.raises(ValueError):
        simulate_ensemble("Edinburgh", 2023, 1.0, n=3, spread=True, dc_type="cloud",
                          weather_source="synthetic")
    with pytest.raises(ValueError):
        simulate_ensemble("Edinburgh", 2023, 1.0, n=1, weather_source="synthetic")


# ── Sensitivity script (smoke test) ────────────────────────────────────────

def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "validation" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rank_coefficients_recover_ordering():
    sa = _load("sensitivity_analysis")
    rng = np.random.default_rng(0)
    names = list(sa.RANGES)
    X = rng.random((400, len(names)))
    y = 3 * X[:, 0] + 1 * X[:, 1] + 0.01 * rng.random(400)
    Y = pd.DataFrame({o: y for o in sa.OUTPUTS})
    _, R = sa.rank_coefficients(X, Y, names)
    col = R[sa.OUTPUTS[0]].iloc[:-1]
    assert col.abs().idxmax() == names[0]
    assert col[names[0]] > col[names[1]] > abs(col[names[2]])
    assert R.loc["R2 (rank)"].iloc[0] > 0.95


def test_sensitivity_lhs_runs_offline(tmp_path, monkeypatch):
    sa = _load("sensitivity_analysis")
    monkeypatch.setattr(sa, "OUT", tmp_path)
    sa.main(n=60, seed=0, method="lhs", synthetic=True)
    for f in ("sensitivity_srrc.csv", "sensitivity_ranges.csv", "sensitivity_tornado.csv",
              "sensitivity_convergence.csv", "sensitivity_heat_use.png"):
        assert (tmp_path / f).exists(), f
    R = pd.read_csv(tmp_path / "sensitivity_srrc.csv", index_col=0)
    # electricity is driven by utilisation; recoverable heat also by the recovery fraction
    assert R["total_energy_mwh"].iloc[:-1].abs().idxmax() == "base_utilization"
    assert abs(R.loc["recovery_fraction", "recoverable_heat_mwh"]) > 0.3


def test_white_noise_consistent_across_time_steps():
    """Hourly white noise equals the half-hourly noise averaged to hours."""
    from dcem.model import utilisation_profile
    from dcem.weather import year_index
    p = DCParams(noise_sd=0.0, white_sd=0.02, daily_fourier=(0, 0, 0, 0),
                 dow_profile=(1,) * 7).resolved()
    hh = utilisation_profile(year_index(2023, 0.5), p)
    h = utilisation_profile(year_index(2023, 1.0), p)
    assert np.std(hh) == pytest.approx(0.02, rel=0.03)
    assert np.std(h) == pytest.approx(np.std(hh.reshape(-1, 2).mean(axis=1)), rel=0.03)


def test_vhp_table_is_availability_not_dispatch():
    """A heat demand must not change what the site can supply (it only changes dispatch)."""
    kw = dict(it_capacity_kw=10_000, hp_supply_curve=(-5, 80, 15, 65), hp_capacity_kw=4_000)
    free = run(**kw).vhp_table()
    tied = run(**kw, heat_demand_mwh=10_000)
    v = tied.vhp_table()
    np.testing.assert_allclose(v["heat_available_supply_kw"], free["heat_available_supply_kw"])
    assert (v["heat_available_supply_kw"] >= tied.profile["used_heat_kw"] - 1e-9).all()
    assert v["heat_available_supply_kw"].sum() > tied.profile["used_heat_kw"].sum()
