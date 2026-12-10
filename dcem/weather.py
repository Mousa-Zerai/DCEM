"""
Weather input for DCEM.

Hourly outdoor air temperature (and relative humidity, used by the water
module) comes from the Open-Meteo Historical Weather API, which serves the
ECMWF ERA5 reanalysis. No API key is needed.

Design choices (relevant for reproducibility and for the paper)
----------------------------------------------------------------
* All timestamps are UTC. Local-time series shift by an hour twice a year,
  which corrupts comparisons with metered data (e.g. UKPN, which is in UTC/GMT).
* The weather model is ``era5`` by default, so the source can be cited exactly.
  ``best_match`` (ERA5-Land where available, ~9 km) can be selected instead.
* Responses are cached on disk, so repeated runs are fast, identical and work
  offline. Cache folder: ``$DCEM_CACHE_DIR`` or ``~/.cache/dcem``.
* Year modes
    - past year: real ERA5;
    - current year: real ERA5 up to the latest available day (ERA5 lags real
      time by ~5 days), the rest filled with the smoothed climatology;
    - future year: an *analogue* year (a real reference year re-dated to the
      target year, chosen reproducibly by ``seed``), optionally shifted by a
      warming offset; or the smoothed climatology (``future_method='normals'``).
      Real reference years keep realistic hour-to-hour and synoptic structure,
      which independent Gaussian noise per hour does not.
* ``source='synthetic'`` gives an offline sinusoidal year (coldest mid-January,
  warmest late July, daily maximum 15:00). It is for tests and demos only.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .locations import Location

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_VARIABLES = ("temperature_2m", "relative_humidity_2m")
ERA5_LAG_DAYS = 6          # conservative lag of ERA5 behind real time
FIRST_ERA5_YEAR = 1940


# ── Helpers ─────────────────────────────────────────────────────────────────

def cache_dir() -> Path:
    """Folder used to cache weather downloads (created on demand)."""
    p = Path(os.environ.get("DCEM_CACHE_DIR", Path.home() / ".cache" / "dcem"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def year_index(year: int, timestep_hours: float = 1.0) -> pd.DatetimeIndex:
    """Full calendar-year UTC index at the given step (8760/8784 h a year)."""
    minutes = int(round(timestep_hours * 60))
    if minutes <= 0 or 60 % minutes and minutes % 60:
        raise ValueError(f"Unsupported timestep_hours={timestep_hours}")
    start = pd.Timestamp(f"{year}-01-01 00:00", tz="UTC")
    end = pd.Timestamp(f"{year + 1}-01-01 00:00", tz="UTC")
    return pd.date_range(start, end, freq=f"{minutes}min", inclusive="left")


def _requests():
    try:
        import requests
    except ImportError as exc:  # pragma: no cover
        raise ImportError("The 'requests' package is needed to download weather.") from exc
    return requests


_BACKOFF_S = (5, 20, 60, 120)     # waits between retries (free API rate limits)
_MIN_INTERVAL_S = 1.0             # pause between requests
_last_call = [0.0]


def _get_json(url: str, params: dict, retries: int = 5, timeout: int = 90) -> dict:
    requests = _requests()
    last = None
    for attempt in range(1, retries + 1):
        wait = _MIN_INTERVAL_S - (time.monotonic() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429:            # rate limited: back off
                raise requests.HTTPError("429 Too Many Requests")
            r.raise_for_status()
            data = r.json()
            if isinstance(data, dict) and data.get("error"):
                raise RuntimeError(f"Open-Meteo error: {data.get('reason', data)}")
            return data
        except Exception as exc:                # noqa: BLE001 - retried below
            last = exc
            if attempt < retries:
                time.sleep(_BACKOFF_S[min(attempt - 1, len(_BACKOFF_S) - 1)])
    raise RuntimeError(f"Request to {url} failed after {retries} attempts: {last}")


# ── Geocoding ───────────────────────────────────────────────────────────────

def geocode(name: str) -> Location:
    """Resolve a place name with Open-Meteo geocoding (result cached)."""
    key = "".join(c if c.isalnum() else "_" for c in name.strip().lower())
    path = cache_dir() / "geocode" / f"{key}.json"
    if path.exists():
        r = json.loads(path.read_text())
    else:
        query = name.split(",")[0].strip()
        data = _get_json(GEOCODING_URL, {"name": query, "count": 10,
                                         "language": "en", "format": "json"})
        results = data.get("results") or []
        if not results:
            raise ValueError(f"Location '{name}' not found. Try 'Town, Country' "
                             "or pass lat/lon.")
        # If the user wrote "Town, Country", prefer a result in that country.
        r = results[0]
        if "," in name:
            want = name.split(",", 1)[1].strip().lower()
            for cand in results:
                if want in (cand.get("country", "").lower(),
                            cand.get("country_code", "").lower(),
                            cand.get("admin1", "").lower()):
                    r = cand
                    break
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(r))
    label = r["name"]
    return Location(
        key="".join(c if c.isalnum() else "_" for c in label.lower()),
        name=label, latitude=float(r["latitude"]), longitude=float(r["longitude"]),
        country=r.get("country", ""), region=r.get("admin1", ""),
        elevation_m=r.get("elevation"), source="geocoded",
    )


# ── Download ────────────────────────────────────────────────────────────────

def _fetch_range(loc: Location, start: date, end: date, variables, model: str
                 ) -> pd.DataFrame:
    params = {
        "latitude": round(loc.latitude, 4), "longitude": round(loc.longitude, 4),
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "hourly": ",".join(variables), "timezone": "GMT",
    }
    if model and model != "best_match":
        params["models"] = model
    data = _get_json(ARCHIVE_URL, params)
    hourly = data.get("hourly") or {}
    if "time" not in hourly:
        return pd.DataFrame(columns=list(variables))
    idx = pd.to_datetime(hourly["time"]).tz_localize("UTC")
    df = pd.DataFrame({v: hourly.get(v) for v in variables}, index=idx, dtype=float)
    df.index.name = "time"
    return df


def fetch_year(loc: Location, year: int, variables=DEFAULT_VARIABLES,
               model: str = "era5", use_cache: bool = True) -> pd.DataFrame:
    """
    Real hourly weather for one calendar year (UTC), cached on disk.
    Hours not yet available (current year) are returned as NaN.
    """
    if year < FIRST_ERA5_YEAR:
        raise ValueError(f"ERA5 starts in {FIRST_ERA5_YEAR}.")
    today = datetime.now(timezone.utc).date()
    last_avail = today - timedelta(days=ERA5_LAG_DAYS)
    start, end = date(year, 1, 1), date(year, 12, 31)
    complete = end <= last_avail
    if start > last_avail:
        raise ValueError(f"No observed data for {year} yet.")

    tag = f"{loc.latitude:.4f}_{loc.longitude:.4f}_{year}_{model}_" + "-".join(variables)
    path = cache_dir() / "era5" / f"{tag}.csv"
    if use_cache and complete and path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True)
        df.index.name = "time"
        return df

    df = _fetch_range(loc, start, min(end, last_avail), variables, model)
    full = df.reindex(year_index(year, 1.0))
    full.index.name = "time"
    if complete:
        # Fill rare isolated gaps; fail loudly if data is substantially missing.
        n_missing = int(full[variables[0]].isna().sum())
        if n_missing > 48:
            raise RuntimeError(f"{n_missing} hours of {variables[0]} missing for "
                               f"{loc.name} {year}.")
        full = full.interpolate(limit_direction="both")
        path.parent.mkdir(parents=True, exist_ok=True)
        full.to_csv(path)
    return full


# ── Climatology and synthetic years ────────────────────────────────────────

def climatology(loc: Location, ref_years: range, variables=DEFAULT_VARIABLES,
                model: str = "era5", smooth_days: int = 15) -> pd.DataFrame:
    """
    Mean value for each (day-of-year, hour) over ``ref_years``, smoothed over
    ``smooth_days`` so that sampling noise between days is removed.
    Index: day-of-year 1..366 x hour 0..23 (29 Feb kept separately).
    """
    frames = []
    for yr in ref_years:
        df = fetch_year(loc, yr, variables, model)
        frames.append(df)
    allyrs = pd.concat(frames)
    # Use a leap-year day-of-year so that 1 March is always day 61.
    doy = allyrs.index.map(lambda t: pd.Timestamp(2000, t.month, t.day).day_of_year)
    grouped = allyrs.groupby([doy, allyrs.index.hour]).mean()
    grouped.index.names = ["doy", "hour"]
    grid = pd.MultiIndex.from_product([range(1, 367), range(24)], names=["doy", "hour"])
    grouped = grouped.reindex(grid)
    # circular smoothing along day-of-year, separately per hour
    out = {}
    for v in variables:
        mat = grouped[v].unstack("hour")          # 366 x 24
        mat = mat.interpolate(limit_direction="both")
        if smooth_days > 1:
            pad = smooth_days
            ext = pd.concat([mat.iloc[-pad:], mat, mat.iloc[:pad]])
            ext = ext.rolling(smooth_days, center=True, min_periods=1).mean()
            mat = ext.iloc[pad:-pad]
        out[v] = mat.stack()
    clim = pd.DataFrame(out)
    clim.index.names = ["doy", "hour"]
    return clim


def _clim_to_year(clim: pd.DataFrame, year: int) -> pd.DataFrame:
    idx = year_index(year, 1.0)
    doy = [pd.Timestamp(2000, t.month, t.day).day_of_year for t in idx]
    values = clim.loc[list(zip(doy, idx.hour))].to_numpy()
    df = pd.DataFrame(values, index=idx, columns=clim.columns)
    df.index.name = "time"
    return df


def _redate(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Move an hourly year onto ``year``'s calendar (29 Feb added or dropped)."""
    target = year_index(year, 1.0)
    src = df.copy()
    key_src = [(t.month, t.day, t.hour) for t in src.index]
    src.index = pd.MultiIndex.from_tuples(key_src)
    src = src[~src.index.duplicated()]
    key_tgt = [(t.month, t.day, t.hour) for t in target]
    out = src.reindex(key_tgt)
    if out.isna().any().any():                     # 29 Feb missing in source
        feb28 = src.reindex([(2, 28, h) for h in range(24)]).to_numpy()
        mask = [(m == 2 and d == 29) for m, d, _ in key_tgt]
        out.loc[[k for k, m in zip(key_tgt, mask) if m]] = feb28
    out.index = target
    out.index.name = "time"
    return out


def synthetic_year(year: int, mean_c: float = 9.0, annual_amp_c: float = 6.0,
                   daily_amp_c: float = 3.0, noise_sd_c: float = 1.5,
                   rh_pct: float = 80.0, seed: int = 0) -> pd.DataFrame:
    """
    Offline sinusoidal weather (for tests/demos, not for results).
    Annual minimum ~15 Jan, daily maximum 15:00 UTC, AR(1) noise.
    """
    idx = year_index(year, 1.0)
    t_days = (idx - pd.Timestamp(f"{year}-01-15", tz="UTC")) / pd.Timedelta(days=1)
    n_days = 366 if pd.Timestamp(year, 12, 31).day_of_year == 366 else 365
    annual = -annual_amp_c * np.cos(2 * np.pi * np.asarray(t_days) / n_days)
    daily = daily_amp_c * np.cos(2 * np.pi * (idx.hour.to_numpy() - 15) / 24)
    rng = np.random.default_rng(seed)
    phi = 0.97
    e = rng.normal(0, noise_sd_c * np.sqrt(1 - phi ** 2), len(idx))
    ar = np.zeros(len(idx))
    for i in range(1, len(idx)):
        ar[i] = phi * ar[i - 1] + e[i]
    temp = mean_c + annual + daily + ar
    df = pd.DataFrame({"temperature_2m": temp,
                       "relative_humidity_2m": np.full(len(idx), rh_pct)}, index=idx)
    df.index.name = "time"
    return df


# ── Public entry point ─────────────────────────────────────────────────────

@dataclass
class WeatherData:
    """Hourly weather for one year plus a description of where it came from."""
    hourly: pd.DataFrame           # UTC index, columns temperature_2m, relative_humidity_2m
    location: Location
    year: int
    mode: str                      # historical | hybrid | future-analogue | future-normals | synthetic
    description: str
    details: dict = field(default_factory=dict)

    def at_timestep(self, timestep_hours: float) -> pd.DataFrame:
        return resample_to_timestep(self.hourly, self.year, timestep_hours)


def get_weather(loc: Location, year: int, source: str = "era5",
                model: str = "era5", future_method: str = "analogue",
                n_ref_years: int = 10, warming_c: float = 0.0,
                seed: int = 42) -> WeatherData:
    """
    Hourly UTC weather for ``loc`` and ``year``.

    source        'era5' (download/cache) or 'synthetic' (offline fallback)
    future_method 'analogue' (re-dated real reference year) or 'normals'
    warming_c     constant offset added to future-year temperature (°C)
    """
    if source == "synthetic":
        hourly = synthetic_year(year, seed=seed)
        return WeatherData(hourly, loc, year, "synthetic",
                           "Synthetic sinusoidal year (offline fallback, not ERA5)")

    if source != "era5":
        raise ValueError("source must be 'era5' or 'synthetic'")

    today = datetime.now(timezone.utc).date()
    last_avail = today - timedelta(days=ERA5_LAG_DAYS)
    last_full_year = last_avail.year - 1 if last_avail < date(last_avail.year, 12, 31) \
        else last_avail.year
    ref = range(last_full_year - n_ref_years + 1, last_full_year + 1)

    if date(year, 12, 31) <= last_avail:
        hourly = fetch_year(loc, year, model=model)
        return WeatherData(hourly, loc, year, "historical",
                           f"ERA5 reanalysis via Open-Meteo ({model}), {year}, UTC")

    if date(year, 1, 1) <= last_avail:                    # current year
        real = fetch_year(loc, year, model=model, use_cache=False)
        clim = _clim_to_year(climatology(loc, ref, model=model), year)
        hourly = real.combine_first(clim)
        upto = real["temperature_2m"].last_valid_index()
        return WeatherData(
            hourly, loc, year, "hybrid",
            f"ERA5 to {upto:%Y-%m-%d %H:%M} UTC, then {ref.start}-{ref.stop - 1} "
            "smoothed climatology", {"real_until": str(upto)})

    # future year
    if future_method == "analogue":
        rng = np.random.default_rng(seed)
        ref_year = int(rng.choice(list(ref)))
        hourly = _redate(fetch_year(loc, ref_year, model=model), year)
        desc = f"Analogue year: ERA5 {ref_year} re-dated to {year}"
        details = {"analogue_year": ref_year}
    elif future_method == "normals":
        hourly = _clim_to_year(climatology(loc, ref, model=model), year)
        desc = f"Smoothed ERA5 climatology {ref.start}-{ref.stop - 1}"
        details = {}
    else:
        raise ValueError("future_method must be 'analogue' or 'normals'")
    if warming_c:
        hourly["temperature_2m"] = hourly["temperature_2m"] + warming_c
        desc += f", +{warming_c:.2f} °C warming offset"
    details.update({"reference_years": [ref.start, ref.stop - 1],
                    "warming_c": warming_c})
    return WeatherData(hourly, loc, year, f"future-{future_method}", desc, details)


def resample_to_timestep(hourly: pd.DataFrame, year: int,
                         timestep_hours: float) -> pd.DataFrame:
    """
    Put hourly weather on the model's time grid (full year, UTC).

    Model rows are means over [t, t + step), so weather is taken at the middle
    of each step: ERA5 values (instantaneous, top of the hour) are interpolated
    linearly to t + step/2; for steps longer than an hour the step mean is used.
    The index is the step start. Output length is always hours_in_year / step.
    """
    target = year_index(year, timestep_hours)
    h = hourly.reindex(year_index(year, 1.0)).interpolate(limit_direction="both")
    if timestep_hours > 1:
        minutes = int(round(timestep_hours * 60))
        return h.resample(f"{minutes}min").mean().reindex(target)
    mid = target + pd.Timedelta(hours=timestep_hours / 2)
    x = (h.index - h.index[0]) / pd.Timedelta(hours=1)
    xm = (mid - h.index[0]) / pd.Timedelta(hours=1)
    out = pd.DataFrame({c: np.interp(np.asarray(xm), np.asarray(x), h[c].to_numpy())
                        for c in h.columns}, index=target)
    out.index.name = "time"
    return out
