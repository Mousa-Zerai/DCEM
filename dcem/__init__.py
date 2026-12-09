"""
DCEM: Data Centre Energy Model.

Open, physics-based hourly / half-hourly profiles of data centre electricity
demand, cooling, PUE, waste heat and recoverable heat, driven by ERA5 weather.

Quick start
-----------
>>> from dcem import simulate
>>> r = simulate("East Lothian", year=2024, timestep_hours=0.5,
...              it_capacity_kw=500, pue=1.4)
>>> r.summary["annual_pue"], r.summary["recoverable_heat_mwh"]
>>> r.save("results", csv=True, excel=True, plots=True)
"""

__version__ = "0.1.0.dev0"

from .model import DCParams, DC_TYPES, COOLING_TECH, simulate_profile, annual_summary  # noqa: E402
from .locations import Location, list_locations, resolve_location, GROUP_DESCRIPTIONS  # noqa: E402
from .weather import get_weather, WeatherData  # noqa: E402
from .api import simulate, simulate_group, summary_table, Result  # noqa: E402

__all__ = [
    "simulate", "simulate_group", "summary_table", "Result",
    "DCParams", "DC_TYPES", "COOLING_TECH", "simulate_profile", "annual_summary",
    "Location", "list_locations", "resolve_location", "GROUP_DESCRIPTIONS",
    "get_weather", "WeatherData", "__version__",
]
