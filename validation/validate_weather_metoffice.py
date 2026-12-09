"""
Validation 1: ERA5 temperature (DCEM's weather input) vs Met Office stations, Scotland.

Cooling power in DCEM is driven by outdoor temperature, so the first thing to
check is that ERA5 at a point reproduces observed temperature there. This
compares monthly mean daily maximum and minimum temperature from ERA5 with the
Met Office historic station records (public, monthly) for 2015-2024.

Usage:  python validation/validate_weather_metoffice.py
Output: validation/results/weather_metoffice_*.csv and .png
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from dcem.locations import from_coordinates
from dcem.weather import fetch_year

STATIONS = ["leuchars", "eskdalemuir", "tiree", "braemar", "wickairport",
            "dunstaffnage", "stornoway", "lerwick"]
YEARS = range(2015, 2025)
URL = "https://www.metoffice.gov.uk/pub/data/weather/uk/climate/stationdata/{}data.txt"
OUT = Path(__file__).parent / "results"


def read_station(name: str) -> tuple[pd.DataFrame, float, float, float]:
    txt = requests.get(URL.format(name), timeout=60).text
    m = re.search(r"Lat\s+(-?[\d.]+)\s+Lon\s+(-?[\d.]+)", txt)
    lat, lon = float(m.group(1)), float(m.group(2))
    alt = re.search(r"(\d+)\s*m(?:etres)?\s*amsl", txt)
    alt = float(alt.group(1)) if alt else np.nan
    rows = []
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].isdigit() and len(parts[0]) == 4:
            def num(x):
                x = x.replace("*", "").replace("#", "")
                try:
                    return float(x)
                except ValueError:
                    return np.nan
            rows.append((int(parts[0]), int(parts[1]), num(parts[2]), num(parts[3])))
    df = pd.DataFrame(rows, columns=["year", "month", "tmax", "tmin"])
    return df, lat, lon, alt


def era5_monthly(lat: float, lon: float, name: str) -> pd.DataFrame:
    loc = from_coordinates(lat, lon, name)
    frames = [fetch_year(loc, y, variables=("temperature_2m",)) for y in YEARS]
    t = pd.concat(frames)["temperature_2m"]
    daily = t.resample("1D").agg(["max", "min"])
    m = daily.resample("MS").mean()
    return pd.DataFrame({"year": m.index.year, "month": m.index.month,
                         "era5_tmax": m["max"].to_numpy(), "era5_tmin": m["min"].to_numpy()})


def main() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    allrows, stats = [], []
    for st in STATIONS:
        obs, lat, lon, alt = read_station(st)
        obs = obs[obs["year"].isin(YEARS)]
        era = era5_monthly(lat, lon, st)
        df = obs.merge(era, on=["year", "month"]).dropna()
        df.insert(0, "station", st)
        allrows.append(df)
        for var in ("tmax", "tmin"):
            d = df[f"era5_{var}"] - df[var]
            stats.append({"station": st, "lat": lat, "lon": lon, "alt_m": alt, "variable": var,
                          "n_months": len(df), "bias_c": d.mean(),
                          "mae_c": d.abs().mean(), "rmse_c": np.sqrt((d ** 2).mean()),
                          "r": np.corrcoef(df[var], df[f"era5_{var}"])[0, 1]})
        print(f"{st:<13} n={len(df):3d}  bias tmax {stats[-2]['bias_c']:+.2f}  "
              f"tmin {stats[-1]['bias_c']:+.2f} °C")
    data = pd.concat(allrows)
    s = pd.DataFrame(stats)
    data.to_csv(OUT / "weather_metoffice_monthly.csv", index=False, float_format="%.3f")
    s.to_csv(OUT / "weather_metoffice_stats.csv", index=False, float_format="%.3f")

    # daily-mean proxy (tmax+tmin)/2: the quantity that drives annual cooling energy
    data["obs_mean"] = (data["tmax"] + data["tmin"]) / 2
    data["era5_mean"] = (data["era5_tmax"] + data["era5_tmin"]) / 2
    dm = data["era5_mean"] - data["obs_mean"]
    print(f"\nAll stations, monthly mean temperature: bias {dm.mean():+.2f} °C, "
          f"RMSE {np.sqrt((dm**2).mean()):.2f} °C, "
          f"r {np.corrcoef(data['obs_mean'], data['era5_mean'])[0,1]:.3f}, n={len(data)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for a, var in zip(ax, ("tmax", "tmin")):
        for st, g in data.groupby("station"):
            a.scatter(g[var], g[f"era5_{var}"], s=6, label=st)
        lo, hi = data[[var, f"era5_{var}"]].min().min(), data[[var, f"era5_{var}"]].max().max()
        a.plot([lo, hi], [lo, hi], "k--", lw=1)
        a.set(xlabel=f"Met Office station {var} (°C)", ylabel=f"ERA5 {var} (°C)",
              title=f"Monthly mean daily {var[1:]}imum, 2015-2024")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7, markerscale=2)
    fig.savefig(OUT / "weather_metoffice.png", dpi=150)
    return s


if __name__ == "__main__":
    main()
