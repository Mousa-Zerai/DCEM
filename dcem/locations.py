"""
Built-in locations and location lookup.

DCEM can run anywhere on Earth: any place name is geocoded through the
Open-Meteo geocoding service, and explicit coordinates are accepted too.
For Scotland a curated set of locations is built in, so that runs are
reproducible (the same coordinates every time) and work offline from cache.

Built-in groups
---------------
ESES      Edinburgh and South East Scotland City Region: the six council areas.
          Each is represented by its main administrative or population centre.
          Cockenzie (East Lothian) is included as a named case-study site.
SCOTLAND_CITIES   Six main Scottish cities.
SCOTLAND_CLIMATE  Six representative points spanning Scotland's main climate
                  zones (south-west maritime, west and east central belt,
                  north-east, inland Highlands, Western Isles).

Coordinates are WGS84 decimal degrees. ERA5 has ~0.25 deg (~25-30 km)
resolution, so a representative point per council area is adequate for
temperature-driven cooling; it is not a substitute for site coordinates when a
real site is known (pass ``lat``/``lon`` for that).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass(frozen=True)
class Location:
    """A named point used to fetch weather."""

    key: str                       # registry key, lower-case, no spaces
    name: str                      # display name
    latitude: float
    longitude: float
    country: str = "United Kingdom"
    region: str = ""               # e.g. council area or climate zone
    groups: tuple = field(default_factory=tuple)
    elevation_m: Optional[float] = None
    note: str = ""
    source: str = "builtin"        # builtin | geocoded | coordinates

    def to_dict(self) -> dict:
        d = asdict(self)
        d["groups"] = list(self.groups)
        return d


def _loc(key, name, lat, lon, region, groups, note="", elevation=None):
    return Location(
        key=key, name=name, latitude=lat, longitude=lon, region=region,
        groups=tuple(groups), note=note, elevation_m=elevation,
    )


# ── Registry ────────────────────────────────────────────────────────────────
# Order matters for listing: ESES first (project priority), then cities, then
# climate zones.
_REGISTRY: list[Location] = [
    # ESES City Region: six council areas
    _loc("city_of_edinburgh", "City of Edinburgh", 55.9533, -3.1883,
         "City of Edinburgh", ["ESES", "SCOTLAND_CITIES", "SCOTLAND_CLIMATE"],
         "Edinburgh city centre. Main centre of demand in the region; also the "
         "East Central Belt climate point."),
    _loc("east_lothian", "East Lothian (Haddington)", 55.9560, -2.7810,
         "East Lothian", ["ESES"],
         "Haddington, council HQ. East Lothian is the lead authority."),
    _loc("fife", "Fife (Glenrothes)", 56.1950, -3.1720,
         "Fife", ["ESES"], "Glenrothes, council HQ, central Fife."),
    _loc("midlothian", "Midlothian (Dalkeith)", 55.8940, -3.0660,
         "Midlothian", ["ESES"], "Dalkeith, council HQ."),
    _loc("scottish_borders", "Scottish Borders (Galashiels)", 55.6170, -2.8060,
         "Scottish Borders", ["ESES"],
         "Galashiels, largest town, central Borders."),
    _loc("west_lothian", "West Lothian (Livingston)", 55.8860, -3.5230,
         "West Lothian", ["ESES"], "Livingston, council HQ."),
    # Named case-study site
    _loc("cockenzie", "Cockenzie (East Lothian)", 55.9690, -2.9650,
         "East Lothian", ["ESES_SITES"],
         "Former Cockenzie power station site: Deliverable 4 case study."),

    # Six main cities (Edinburgh already above)
    _loc("glasgow", "Glasgow", 55.8642, -4.2518, "Glasgow City",
         ["SCOTLAND_CITIES", "SCOTLAND_CLIMATE"],
         "Also the West Central Belt climate point."),
    _loc("aberdeen", "Aberdeen", 57.1497, -2.0943, "Aberdeen City",
         ["SCOTLAND_CITIES", "SCOTLAND_CLIMATE"],
         "Also the North East climate point."),
    _loc("dundee", "Dundee", 56.4620, -2.9707, "Dundee City",
         ["SCOTLAND_CITIES"]),
    _loc("inverness", "Inverness", 57.4778, -4.2247, "Highland",
         ["SCOTLAND_CITIES"]),
    _loc("stirling", "Stirling", 56.1165, -3.9369, "Stirling",
         ["SCOTLAND_CITIES"]),
    _loc("perth", "Perth", 56.3950, -3.4308, "Perth and Kinross",
         ["SCOTLAND_CITIES_EXTRA"],
         "Kept as an extra city; not in the default six."),

    # Remaining climate-zone points
    _loc("dumfries", "Dumfries", 55.0700, -3.6050, "Dumfries and Galloway",
         ["SCOTLAND_CLIMATE"], "South West Scotland (mild, maritime)."),
    _loc("aviemore", "Aviemore", 57.1950, -3.8250, "Highland",
         ["SCOTLAND_CLIMATE"],
         "Inland Highlands (coldest winters of the set).", elevation=220),
    _loc("stornoway", "Stornoway", 58.2090, -6.3870, "Na h-Eileanan Siar",
         ["SCOTLAND_CLIMATE"], "Western Isles (windy, small annual range)."),
]

GROUP_DESCRIPTIONS = {
    "ESES": "Edinburgh and South East Scotland City Region (6 council areas)",
    "ESES_SITES": "Named case-study sites in the ESES region",
    "SCOTLAND_CITIES": "Six main Scottish cities",
    "SCOTLAND_CITIES_EXTRA": "Further Scottish cities",
    "SCOTLAND_CLIMATE": "Six points spanning Scotland's main climate zones",
}

_BY_KEY = {loc.key: loc for loc in _REGISTRY}

# Friendly aliases → registry key
_ALIASES = {
    "edinburgh": "city_of_edinburgh",
    "edinburgh, scotland": "city_of_edinburgh",
    "haddington": "east_lothian",
    "glenrothes": "fife",
    "dalkeith": "midlothian",
    "galashiels": "scottish_borders",
    "borders": "scottish_borders",
    "livingston": "west_lothian",
    "east central belt": "city_of_edinburgh",
    "west central belt": "glasgow",
    "north east scotland": "aberdeen",
    "south west scotland": "dumfries",
    "highlands": "aviemore",
    "western isles": "stornoway",
}


def _norm(text: str) -> str:
    return " ".join(text.strip().lower().replace("_", " ").split())


def list_locations(group: Optional[str] = None) -> list[Location]:
    """Return built-in locations, optionally only those in ``group``."""
    if group is None:
        return list(_REGISTRY)
    g = group.strip().upper()
    if g not in GROUP_DESCRIPTIONS:
        raise KeyError(
            f"Unknown group '{group}'. Known groups: {', '.join(GROUP_DESCRIPTIONS)}"
        )
    return [loc for loc in _REGISTRY if g in loc.groups]


def get_builtin(name: str) -> Optional[Location]:
    """Look up a built-in location by key, display name or alias (case-insensitive)."""
    n = _norm(name)
    key = n.replace(" ", "_")
    if key in _BY_KEY:
        return _BY_KEY[key]
    if n in _ALIASES:
        return _BY_KEY[_ALIASES[n]]
    for loc in _REGISTRY:
        if _norm(loc.name) == n or _norm(loc.region) == n:
            return loc
    return None


def from_coordinates(lat: float, lon: float, name: Optional[str] = None,
                     country: str = "") -> Location:
    """Build a Location from explicit coordinates (e.g. a real site)."""
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"Invalid coordinates: lat={lat}, lon={lon}")
    label = name or f"{lat:.4f}, {lon:.4f}"
    key = _norm(label).replace(" ", "_").replace(",", "")
    return Location(key=key, name=label, latitude=float(lat), longitude=float(lon),
                    country=country, source="coordinates")


def resolve_location(name: Optional[str] = None, lat: Optional[float] = None,
                     lon: Optional[float] = None, geocode: bool = True) -> Location:
    """
    Resolve a location from a name or coordinates.

    Priority: explicit coordinates → built-in registry → Open-Meteo geocoding.
    """
    if lat is not None and lon is not None:
        return from_coordinates(lat, lon, name)
    if not name:
        raise ValueError("Give a location name or both lat and lon.")
    builtin = get_builtin(name)
    if builtin is not None:
        return builtin
    if not geocode:
        raise KeyError(f"'{name}' is not a built-in location and geocoding is off.")
    from .weather import geocode as _geocode   # local import: avoids a cycle
    return _geocode(name)
