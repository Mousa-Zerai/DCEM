"""Locations, outputs and CLI (offline)."""

import json

import numpy as np
import pandas as pd
import pytest

from dcem import list_locations, resolve_location, simulate, simulate_group, summary_table
from dcem.cli import main as cli_main


def test_eses_has_six_council_areas():
    eses = list_locations("ESES")
    assert len(eses) == 6
    assert {loc.region for loc in eses} == {"City of Edinburgh", "East Lothian", "Fife",
                                        "Midlothian", "Scottish Borders", "West Lothian"}


@pytest.mark.parametrize("group", ["SCOTLAND_CITIES", "SCOTLAND_CLIMATE"])
def test_scotland_groups_have_six(group):
    assert len(list_locations(group)) == 6


@pytest.mark.parametrize("name,key", [("Edinburgh", "city_of_edinburgh"),
                                      ("east lothian", "east_lothian"),
                                      ("Livingston", "west_lothian"),
                                      ("Scottish_Borders", "scottish_borders"),
                                      ("Cockenzie", "cockenzie")])
def test_builtin_lookup(name, key):
    assert resolve_location(name, geocode=False).key == key


def test_coordinates():
    loc = resolve_location("My site", lat=55.97, lon=-2.96)
    assert loc.source == "coordinates" and loc.latitude == 55.97
    with pytest.raises(ValueError):
        resolve_location(lat=95, lon=0)


def test_unknown_without_geocoding():
    with pytest.raises(KeyError):
        resolve_location("Atlantis", geocode=False)


def test_save_outputs(tmp_path):
    r = simulate("Fife", 2023, 0.5, weather_source="synthetic")
    paths = r.save(tmp_path, csv=True, excel=True, plots=True)
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0
    df = pd.read_csv(paths["csv"])
    assert len(df) == 17520 and df["datetime"].iloc[0] == "2023-01-01T00:00:00Z"
    meta = json.loads(paths["json"].read_text())
    assert meta["metadata"]["location"]["region"] == "Fife"
    assert meta["summary"]["annual_pue"] > 1


def test_group_and_table():
    res = simulate_group("ESES", 2023, 1.0, weather_source="synthetic")
    t = summary_table(res)
    assert len(t) == 6 and (t["annual_pue"] > 1).all()


def test_group_seed_option():
    same = simulate_group("ESES", 2023, 1.0, weather_source="synthetic")
    vary = simulate_group("ESES", 2023, 1.0, weather_source="synthetic", vary_seed=True)
    a, b = (list(r.values()) for r in (same, vary))
    corr = lambda x, y: np.corrcoef(x.profile["it_load_kw"], y.profile["it_load_kw"])[0, 1]  # noqa: E731
    assert corr(a[0], a[1]) > 0.99          # same noise; only the solar-time shift differs
    assert corr(b[0], b[1]) < 0.9


def test_cli_run_and_group(tmp_path, capsys):
    assert cli_main(["run", "Midlothian", "--weather", "synthetic", "--year", "2023",
                     "--out", str(tmp_path)]) == 0
    assert cli_main(["run", "--lat", "55.969", "--lon", "-2.965", "--name", "Cockenzie site",
                     "--weather", "synthetic", "--year", "2023", "--out", str(tmp_path)]) == 0
    assert cli_main(["group", "ESES", "--weather", "synthetic", "--year", "2023",
                     "--no-csv", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "summary_eses_2023.csv").exists()
    assert cli_main(["locations"]) == 0
    assert "Cockenzie" in capsys.readouterr().out
