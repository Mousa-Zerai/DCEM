"""High-level workflow: location + year + parameters → profile, summary, metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import __version__
from .locations import Location, list_locations, resolve_location
from .model import DCParams, annual_summary, simulate_profile
from .weather import WeatherData, get_weather, year_index


@dataclass
class Result:
    """Output of one simulation."""
    profile: pd.DataFrame
    summary: dict
    metadata: dict
    location: Location
    weather: WeatherData = field(repr=False)

    @property
    def timestep_hours(self) -> float:
        return self.metadata["timestep_hours"]

    def save(self, output_dir=".", csv=True, excel=False, plots=False,
             stem: str | None = None) -> dict:
        from .io import save_result
        return save_result(self, output_dir, csv=csv, excel=excel, plots=plots, stem=stem)


def simulate(location: str | Location | None = None, year: int = 2024,
             timestep_hours: float = 1.0, params: DCParams | None = None,
             lat: float | None = None, lon: float | None = None,
             weather_source: str = "era5", weather_model: str = "era5",
             future_method: str = "analogue", warming_c: float = 0.0,
             weather: WeatherData | None = None,
             it_kw=None, heat_demand=None, heat_demand_mwh: float | None = None,
             heat_base_temp_c: float = 15.5, dhw_share: float = 0.15,
             **param_overrides) -> Result:
    """
    Simulate one data centre for one calendar year.

    Parameters
    ----------
    location        built-in name (e.g. 'East Lothian'), any place name
                    (geocoded), or a Location. Or give ``lat`` and ``lon``.
    year            calendar year; past = ERA5, current = hybrid, future = analogue
    timestep_hours  1 (hourly) or 0.5 (half-hourly); 0.25 also works
    params          DCParams; keyword overrides (e.g. ``pue=1.3``) are applied on top
    it_kw           your own IT power series (kW per step) instead of the synthetic one
    heat_demand     district-heating demand, kW per step (array or Series on the grid)
    heat_demand_mwh or: annual demand for the built-in degree-hour generator
                    (``heat_base_temp_c``, ``dhw_share``); used heat is then
                    limited to demand in every step (see dcem.heat)

    Example
    -------
    >>> from dcem import simulate
    >>> r = simulate("East Lothian", 2024, 0.5, it_capacity_kw=10_000, pue=1.3)
    >>> r.summary["recoverable_heat_mwh"]
    """
    params = params or DCParams()
    if param_overrides:
        from dataclasses import replace
        params = replace(params, **param_overrides)

    loc = location if isinstance(location, Location) else \
        resolve_location(location, lat=lat, lon=lon)
    if weather is None:
        weather = get_weather(loc, year, source=weather_source, model=weather_model,
                              future_method=future_method, warming_c=warming_c,
                              seed=params.seed)
    wx = weather.at_timestep(timestep_hours)
    idx = year_index(year, timestep_hours)
    rh = wx["relative_humidity_2m"].to_numpy() if "relative_humidity_2m" in wx else None
    temp = wx["temperature_2m"].to_numpy()
    demand, demand_src = None, None
    if heat_demand is not None:
        demand = heat_demand.reindex(idx).to_numpy() if isinstance(heat_demand, pd.Series) \
            else np.asarray(heat_demand, float)
        demand_src = "user series"
    elif heat_demand_mwh is not None:
        from .heat import heat_demand_profile
        demand = heat_demand_profile(idx, temp, heat_demand_mwh, heat_base_temp_c, dhw_share,
                                     longitude=loc.longitude)
        demand_src = (f"degree-hour generator: {heat_demand_mwh:g} MWh/yr, base "
                      f"{heat_base_temp_c} °C, DHW share {dhw_share}")
    if isinstance(it_kw, pd.Series):
        it_kw = it_kw.reindex(idx).to_numpy()
    df, info = simulate_profile(idx, temp, params, longitude=loc.longitude,
                                relative_humidity_pct=rh, it_kw=it_kw, heat_demand_kw=demand)
    summary = annual_summary(df, params, timestep_hours)
    meta = {
        "dcem_version": __version__,
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "location": loc.to_dict(),
        "year": year,
        "timestep_hours": timestep_hours,
        "rows": len(df),
        "time_basis": "UTC; each row is the mean over [datetime, datetime + timestep)",
        "weather": {"mode": weather.mode, "description": weather.description,
                    **weather.details},
        "params": info["params"],
        "cooling_coefficient": info["cooling_coefficient"],
        "it_load_source": "user series" if it_kw is not None else "synthetic (dc_type preset)",
        "heat_demand_source": demand_src,
    }
    return Result(df, summary, meta, loc, weather)


def simulate_group(group: str, year: int = 2024, timestep_hours: float = 1.0,
                   params: DCParams | None = None, vary_seed: bool = False,
                   **kwargs) -> dict[str, Result]:
    """
    Run the same data centre at every built-in location of a group (e.g. 'ESES').

    By default every location uses the same random seed, so the load noise is identical
    and differences between locations come from climate (and the small shift of local
    solar time with longitude). ``vary_seed=True``
    gives each location its own load noise (seed + position in the group).
    """
    from dataclasses import replace
    params = params or DCParams()
    out = {}
    for i, loc in enumerate(list_locations(group)):
        p = replace(params, seed=params.seed + i) if vary_seed else params
        out[loc.key] = simulate(loc, year, timestep_hours, p, **kwargs)
    return out


def summary_table(results: dict[str, Result]) -> pd.DataFrame:
    """One row per location with the main annual metrics."""
    rows = []
    for r in results.values():
        s = r.summary
        rows.append({
            "location": r.location.name,
            "lat": r.location.latitude, "lon": r.location.longitude,
            "mean_temp_c": s["mean_temp_c"],
            "total_energy_mwh": s["total_energy_mwh"],
            "it_energy_mwh": s["it_energy_mwh"],
            "cooling_energy_mwh": s["cooling_energy_mwh"],
            "annual_pue": s["annual_pue"],
            "min_pue": s["min_pue"], "max_pue": s["max_pue"],
            "peak_total_kw": s["peak_total_kw"],
            "recoverable_heat_mwh": s["recoverable_heat_mwh"],
            "peak_recoverable_kw": s["peak_recoverable_kw"],
        })
    return pd.DataFrame(rows)
