"""
DCEM: Data Centre Energy Model.

Open, semi-empirical hourly/ half-hourly profiles of data centre electricity
demand, cooling, PUE, waste heat and recoverable heat, driven by ERA5 weather.

Quick start
-----------
>>> from dcem import simulate
>>> r = simulate("East Lothian", year=2024, timestep_hours=0.5,
...              it_capacity_kw=500, pue=1.4)
>>> r.summary["annual_pue"], r.summary["recoverable_heat_mwh"]
>>> r.save("results", csv=True, excel=True, plots=True)
"""

__version__ = "0.2.0"

from .api import Result, simulate, simulate_group, summary_table  # noqa: E402
from .locations import GROUP_DESCRIPTIONS, Location, list_locations, resolve_location  # noqa: E402
from .model import (  # noqa: E402
    COOLING_TECH,
    DC_TYPES,
    DC_VARIABILITY,
    DCParams,
    annual_summary,
    simulate_profile,
)
from .weather import WeatherData, get_weather  # noqa: E402

__all__ = [
    "simulate", "simulate_group", "summary_table", "Result",
    "DCParams", "DC_TYPES", "DC_VARIABILITY", "COOLING_TECH",
    "simulate_profile", "annual_summary",
    "Location", "list_locations", "resolve_location", "GROUP_DESCRIPTIONS",
    "get_weather", "WeatherData", "__version__",
]
