"""
Validation 2: electricity demand vs UK Power Networks metered data.
Calibrate on one year, test on another (out-of-sample).

Data
----
UKPN "Data Centre Demand Profiles" (ukpn-data-centre-demand-profiles), CC BY 4.0:
96 data centres (18 enterprise, 78 co-located) in London, South East and East of
England, half-hourly from January 2023. ``hh_utilisation_ratio`` = observed
apparent import power / maximum import capacity, summed over a site's meters. It
is a whole-site quantity (IT + cooling + infrastructure), so it is compared with
DCEM ``total_load_kw``.

Download (free login): https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-data-centre-demand-profiles/export/
Parquet, whole dataset → data/raw/ukpn/

Method
------
Cleaning, per site and year: zero readings removed (offline / not energised),
spikes above Q3 + 5 IQR removed, sites with < 300 valid days dropped. Each site is
normalised by its own mean, because the absolute ratio reflects spare import
capacity, which DCEM does not model. Year-on-year trends (sites growing or
shrinking) are removed with a centred 365-day rolling mean for the temperature
analysis.

Metrics, computed identically for every UKPN site and for DCEM:
  shape   weekday daily profile (UTC): two Fourier harmonics, peak hour, amplitude;
          Monday-Sunday profile; detrended monthly profile
  weather slope of daily whole-site load on daily mean ERA5 temperature above and
          below 12 °C (hinge regression with day-of-week terms)
  noise   residual after removing the mean week and a 7-day rolling mean:
          sd, half-hour step sd, lag-1 autocorrelation, correlation time

Calibration (per workload type, to the UKPN median site):
  1. cooling slope above the free-cooling threshold  ← weather metric
  2. daily Fourier coefficients and day-of-week profile, noise off  ← shape metrics
  3. AR(1) sd and correlation time + white-noise sd   ← noise metrics (closed form,
     then iterated through the same detrending as the data)

Evaluation: the calibrated model (calibration year) is run with the weather of the
test year and compared with the test year's data, alongside two baselines:
the April 2025 model (legacy/) and DCEM v0.1 before calibration.

Usage
-----
    python validation/validate_demand_ukpn.py --calib-year 2024 --test-year 2025
Outputs: validation/results/ukpn_*.csv, ukpn_*.png, ukpn_calibrated_presets.json
"""

from __future__ import annotations

import argparse
import glob
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from dcem import DCParams, simulate
from dcem.locations import from_coordinates
from dcem.weather import fetch_year

# UKPN licence areas centre on London; fixed coordinates keep runs reproducible/offline
LONDON = from_coordinates(51.5072, -0.1276, "London")
OUT = Path(__file__).parent / "results"
HH = 48
T_HINGE = 12.0
TYPES = {"Enterprise": "enterprise", "Co-located": "colocation"}

# v0.1 as first released (single cosine, weekend drop, AR(1) only, linear cooling
# 2 %/°C around 15 °C): the starting point that the UKPN calibration improves on.
_PRE = dict(white_sd=0.0, cooling_t_base_c=15.0, cooling_slope_above=0.02,
            cooling_slope_below=0.02, temp_factor_min=0.7, temp_factor_max=1.5)
PRE_UKPN = {
    "enterprise": DCParams(dc_type="enterprise", daily_amplitude=0.07, peak_hour=14.0,
                           weekend_drop=0.035, noise_sd=0.015, noise_tau_h=11.0, **_PRE),
    "colocation": DCParams(dc_type="colocation", daily_amplitude=0.03, peak_hour=14.0,
                           weekend_drop=0.01, noise_sd=0.010, noise_tau_h=24.0, **_PRE),
}


# ── Data ───────────────────────────────────────────────────────────────────

def load_ukpn(path: str | None = None) -> pd.DataFrame:
    if path is None:
        files = sorted(glob.glob("data/raw/ukpn/*.parquet")) + sorted(glob.glob("data/raw/ukpn/*.csv"))
        if not files:
            raise SystemExit("No UKPN file in data/raw/ukpn/. See the docstring for the download link.")
        path = files[0]
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    df = df.rename(columns={"anonymised_data_centre_name": "site",
                            "hh_utilisation_ratio": "ratio",
                            "cleansed_voltage_level": "voltage"})
    df["utc"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    df["dc_type"] = df["dc_type"].str.strip()
    return df[["site", "dc_type", "voltage", "utc", "ratio"]].sort_values(["site", "utc"])


def clean(df: pd.DataFrame, year: int, min_days: int = 300) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df[df["utc"].dt.year == year]
    log, keep = [], []
    for site, g in d.groupby("site"):
        n0 = len(g)
        g = g[g["ratio"] > 0]
        n_zero = n0 - len(g)
        if g.empty:
            log.append(dict(site=site, dc_type=None, n=n0, zeros=n_zero, spikes=0, valid_days=0, kept=False))
            continue
        q1, q3 = g["ratio"].quantile([0.25, 0.75])
        hi = q3 + 5 * (q3 - q1)
        n_spike = int((g["ratio"] > hi).sum())
        g = g[g["ratio"] <= hi]
        days = g["utc"].dt.floor("D").nunique()
        log.append(dict(site=site, dc_type=g["dc_type"].iloc[0], n=n0, zeros=n_zero, spikes=n_spike,
                        valid_days=days, mean_ratio=g["ratio"].mean(), kept=days >= min_days))
        if days >= min_days:
            keep.append(g)
    return pd.concat(keep), pd.DataFrame(log)


def daily_temperature(years) -> pd.Series:
    t = pd.concat([fetch_year(LONDON, y, variables=("temperature_2m",)) for y in years])
    d = t["temperature_2m"].resample("1D").mean()
    d.index = d.index.tz_convert(None)
    return d


# ── Metrics ────────────────────────────────────────────────────────────────

def fourier2(profile: np.ndarray) -> np.ndarray:
    """(a1, b1, a2, b2) of a 48-slot profile normalised to mean 1 (slot centres)."""
    p = profile / np.nanmean(profile)
    h = (np.arange(HH) + 0.5) / 2
    w = 2 * np.pi * h / 24
    A = np.column_stack([np.ones(HH), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    ok = np.isfinite(p)
    c, *_ = np.linalg.lstsq(A[ok], p[ok], rcond=None)
    return c[1:]


def _refine_peak(p: np.ndarray) -> float:
    i = int(np.nanargmax(p))
    y0, y1, y2 = p[(i - 1) % len(p)], p[i], p[(i + 1) % len(p)]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return (i + float(np.clip(off, -0.5, 0.5))) % len(p)


def shape_noise_metrics(t: pd.DatetimeIndex, x: np.ndarray) -> dict:
    s = pd.Series(np.asarray(x, float), index=t).sort_index()
    s = s / s.mean()
    slot = s.index.hour * 2 + s.index.minute // 30
    dow = s.index.day_of_week
    wd = dow < 5
    prof = s[wd].groupby(slot[wd]).mean().reindex(range(HH)).to_numpy()
    dowp = s.groupby(dow).mean().reindex(range(7)).to_numpy()
    dowp = dowp / dowp.mean()
    key = dow * HH + slot
    resid = s - s.groupby(key).transform("mean")
    resid = resid - resid.rolling("7D", center=True, min_periods=48).mean()
    full = resid.reindex(pd.date_range(resid.index.min(), resid.index.max(), freq="30min"))
    r = pd.Series(full.to_numpy())
    lag_steps = (1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 72, 96)
    acf = np.array([r.autocorr(k) for k in lag_steps])
    lags_h = np.array(lag_steps) / 2.0
    tau = np.nan
    below = np.where(acf < np.exp(-1))[0]
    if len(below):
        i = below[0]
        if i == 0:
            tau = 0.5
        else:
            tau = lags_h[i - 1] + (np.exp(-1) - acf[i - 1]) * (lags_h[i] - lags_h[i - 1]) / (acf[i] - acf[i - 1])
    f = fourier2(prof)
    return {
        "peak_hour_utc": _refine_peak(prof) / 2 + 0.25,
        "daily_amp_rel": float((np.nanmax(prof) - np.nanmin(prof)) / 2 / np.nanmean(prof)),
        "weekend_ratio": float(dowp[5:].mean() / dowp[:5].mean()),
        "resid_sd": float(resid.std()),
        "step_sd": float(full.diff().std()),
        "acf1": float(acf[0]),
        "tau_h": float(tau),
        "a1": f[0], "b1": f[1], "a2": f[2], "b2": f[3],
        "_profile": prof / np.nanmean(prof), "_dow": dowp,
    }


def weather_metrics(daily_load: pd.Series, daily_t: pd.Series, detrend: bool) -> dict:
    """Hinge regression of daily load (normalised) on daily mean temperature."""
    y = daily_load.copy()
    if detrend:
        y = y / y.rolling("365D", center=True, min_periods=300).mean()
    else:
        y = y / y.mean()
    df = pd.DataFrame({"y": y, "T": daily_t}).dropna()
    df = df[(df["y"] > 0.7) & (df["y"] < 1.3)]
    if len(df) < 200:
        return {"slope_above": np.nan, "slope_below": np.nan, "_month": np.full(12, np.nan)}
    dow = pd.get_dummies(df.index.day_of_week, prefix="d", drop_first=True).astype(float).to_numpy()
    A = np.column_stack([np.ones(len(df)), np.minimum(df["T"] - T_HINGE, 0),
                         np.maximum(df["T"] - T_HINGE, 0), dow])
    c, *_ = np.linalg.lstsq(A, df["y"].to_numpy(), rcond=None)
    month = df["y"].groupby(df.index.month).mean().reindex(range(1, 13)).to_numpy()
    return {"slope_below": float(c[1]), "slope_above": float(c[2]),
            "summer_winter": float(np.nanmean(month[5:8]) / np.nanmean(month[[0, 1, 11]])),
            "_month": month / np.nanmean(month)}


SCALARS = ["peak_hour_utc", "daily_amp_rel", "weekend_ratio", "resid_sd", "step_sd",
           "acf1", "tau_h", "slope_above", "slope_below", "summer_winter"]


def site_metrics(raw: pd.DataFrame, year: int, daily_t: pd.Series):
    d, log = clean(raw, year)
    rows, curves = [], {}
    for site, g in d.groupby("site"):
        m = shape_noise_metrics(pd.DatetimeIndex(g["utc"]), g["ratio"].to_numpy())
        # weather metric uses the site's full record for detrending, then this year
        all_g = raw[(raw["site"] == site) & (raw["ratio"] > 0)]
        dl = all_g.set_index("utc")["ratio"].resample("1D").agg(["mean", "count"])
        dl = dl.loc[dl["count"] >= 40, "mean"]
        dl.index = dl.index.tz_convert(None)
        wm_all = dl / dl.rolling("365D", center=True, min_periods=300).mean()
        wm = weather_metrics(wm_all[wm_all.index.year == year] * 1.0, daily_t, detrend=False)
        curves[site] = {"_profile": m.pop("_profile"), "_dow": m.pop("_dow"), "_month": wm.pop("_month")}
        rows.append({"site": site, "dc_type": g["dc_type"].iloc[0], **m, **wm})
    return pd.DataFrame(rows), curves, log


def model_metrics(params: DCParams, year: int, daily_t: pd.Series, weather=None, total=None):
    if total is None:
        r = simulate(LONDON, year, 0.5, params, weather=weather)
        t, total = pd.DatetimeIndex(r.profile["datetime"]), r.profile["total_load_kw"].to_numpy()
        weather = r.weather
    else:
        t = total.index
        total = total.to_numpy()
    m = shape_noise_metrics(t, total)
    dl = pd.Series(total, index=t).resample("1D").mean()
    dl.index = dl.index.tz_convert(None)
    wm = weather_metrics(dl, daily_t, detrend=False)
    m.update(wm)
    return m, weather


# ── Calibration ────────────────────────────────────────────────────────────

def calibrate(target: dict, base: DCParams, year: int, daily_t: pd.Series, weather) -> DCParams:
    p = base.resolved()
    quiet = dict(noise_sd=0.0, white_sd=0.0)

    # 1. cooling slope above the free-cooling threshold (noise off)
    s = p.cooling_slope_above
    for _ in range(5):
        m, _ = model_metrics(replace(p, cooling_slope_above=s, **quiet), year, daily_t, weather)
        if m["slope_above"] > 0 and np.isfinite(target["slope_above"]):
            s *= target["slope_above"] / m["slope_above"]
    p = replace(p, cooling_slope_above=float(max(s, 0.0)))

    # 2. daily Fourier coefficients and day-of-week profile (noise off)
    z_t = np.array([complex(target["a1"], target["b1"]), complex(target["a2"], target["b2"])])
    z_it = z_t.copy()
    dow_t = np.asarray(target["_dow"])
    dow_it = dow_t.copy()
    for _ in range(6):
        four = (z_it[0].real, z_it[0].imag, z_it[1].real, z_it[1].imag)
        m, _ = model_metrics(replace(p, daily_fourier=four, dow_profile=tuple(dow_it), **quiet),
                             year, daily_t, weather)
        z_m = np.array([complex(m["a1"], m["b1"]), complex(m["a2"], m["b2"])])
        z_it = z_it * np.where(np.abs(z_m) > 1e-9, z_t / z_m, 1.0)
        dow_it = dow_it * dow_t / m["_dow"]
        dow_it = dow_it / dow_it.mean()
    p = replace(p, daily_fourier=tuple(float(v) for v in (z_it[0].real, z_it[0].imag,
                                                          z_it[1].real, z_it[1].imag)),
                dow_profile=tuple(float(v) for v in dow_it),
                daily_amplitude=None, peak_hour=None, weekend_drop=None)

    # 3. noise: AR(1) + white from (resid sd, step sd, correlation time); closed form
    #    on "effective" targets that are corrected for the detrending, iterated.
    scale = p.base_utilization * 1.0          # utilisation per unit of normalised IT load
    eff = {k: target[k] for k in ("resid_sd", "step_sd", "tau_h")}
    for _ in range(6):
        V, S, tau = eff["resid_sd"] ** 2, eff["step_sd"] ** 2, max(eff["tau_h"], 0.75)
        acf1 = float(np.clip(1 - S / (2 * V), 0.05, 0.995))
        m_steps = tau / 0.5
        phi = float(np.clip((np.exp(-1) / acf1) ** (1 / max(m_steps - 1, 0.5)), 0.05, 0.999))
        a = float(np.clip(acf1 / phi, 0.0, 1.0))
        it_share = 1.0 / (base.pue if base.pue_mode != "legacy" else 1.4)  # IT share of total
        sd_ar = np.sqrt(a * V) * scale / it_share
        sd_w = np.sqrt((1 - a) * V) * scale / it_share
        tau_ar = -0.5 / np.log(phi)
        trial = replace(p, noise_sd=float(sd_ar), white_sd=float(sd_w), noise_tau_h=float(tau_ar))
        m, _ = model_metrics(trial, year, daily_t, weather)
        for k in eff:
            if np.isfinite(m[k]) and m[k] > 0 and np.isfinite(target[k]):
                eff[k] *= target[k] / m[k]
    return trial


# ── Legacy (April 2025) model for the baseline ─────────────────────────────

def legacy_total(year: int, weather) -> pd.Series:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "legacy_v2", Path(__file__).parents[1] / "legacy" / "DC_energy_modelling_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    temp = weather.at_timestep(0.5)["temperature_2m"].to_numpy()
    dc = mod.DataCenterModel(it_capacity_kw=500, pue=1.4, base_utilization=0.65)
    df = dc.generate_full_profile(temp, "London", year, "ERA5", 0.5)
    idx = pd.date_range(f"{year}-01-01", periods=len(df), freq="30min", tz="UTC")
    return pd.Series(df["total_load_kw"].to_numpy(), index=idx)


# ── Main ───────────────────────────────────────────────────────────────────

def summarise(sites: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for label, g in [("All", sites)] + list(sites.groupby("dc_type")):
        rows[label] = {"n_sites": len(g), **{k: g[k].median() for k in SCALARS},
                       **{f"{k}_p25": g[k].quantile(.25) for k in SCALARS},
                       **{f"{k}_p75": g[k].quantile(.75) for k in SCALARS}}
    return pd.DataFrame(rows).T


def target_for(sites, curves, label):
    g = sites[sites["dc_type"] == label]
    t = {k: g[k].median() for k in SCALARS}
    # shape targets from the median *curve* (the median of per-site Fourier
    # coefficients is not the Fourier series of the median curve: phases differ)
    prof = np.nanmedian([curves[n]["_profile"] for n in g["site"]], axis=0)
    t["a1"], t["b1"], t["a2"], t["b2"] = fourier2(prof)
    t["_dow"] = np.nanmedian([curves[n]["_dow"] for n in g["site"]], axis=0)
    t["_dow"] = t["_dow"] / t["_dow"].mean()
    return t


def score(model: dict, sites: pd.DataFrame, curves: dict, label: str) -> dict:
    g = sites[sites["dc_type"] == label]
    names = g["site"]
    prof = np.nanmedian([curves[n]["_profile"] for n in names], axis=0)
    dow = np.nanmedian([curves[n]["_dow"] for n in names], axis=0)
    mon = np.nanmedian([curves[n]["_month"] for n in names], axis=0)
    # timing and size of the daily cycle from the first harmonic of the median
    # curve: robust where the top is a plateau (the hour of the maximum is not)
    def h1(p):
        f = fourier2(p)
        return (np.degrees(np.arctan2(f[1], f[0])) / 15.0) % 24.0, float(np.hypot(f[0], f[1]))
    ph_d, amp_d = h1(prof)
    ph_m, amp_m = h1(model["_profile"])
    out = {"h1_phase_data": ph_d, "h1_phase_model": ph_m,
           "h1_amp_data": amp_d, "h1_amp_model": amp_m,
           "r_daily": float(np.corrcoef(prof, model["_profile"])[0, 1]),
           "r_dow": float(np.corrcoef(dow, model["_dow"])[0, 1]),
           "r_month": float(np.corrcoef(mon, model["_month"])[0, 1]),
           "rmse_daily_pct": float(np.sqrt(np.nanmean((prof - model["_profile"]) ** 2)) * 100)}
    # Baselines and per-site view. The daily swing is only a few per cent, so a small
    # RMSE alone says little: compare with a flat profile (no daily cycle at all), and
    # with how far individual sites sit from their own group's median curve (the
    # site-to-site spread: a reference level for any single-profile model of one unknown
    # site, not a strict floor; 'rmse_site_floor_pct' keeps its name for compatibility).
    rmse_flat = float(np.sqrt(np.nanmean((prof - 1.0) ** 2)) * 100)
    site_vs_model = [np.sqrt(np.nanmean((curves[n]["_profile"] - model["_profile"]) ** 2)) * 100
                     for n in names]
    site_vs_median = [np.sqrt(np.nanmean((curves[n]["_profile"] - prof) ** 2)) * 100
                      for n in names]
    out.update({
        "rmse_flat_pct": rmse_flat,
        "skill_vs_flat": 1.0 - out["rmse_daily_pct"] / rmse_flat if rmse_flat > 0 else np.nan,
        "rmse_site_median_pct": float(np.nanmedian(site_vs_model)),
        "rmse_site_floor_pct": float(np.nanmedian(site_vs_median)),
    })
    # where does the model fall in the distribution of sites (percentile), per metric
    for k in ("daily_amp_rel", "weekend_ratio", "resid_sd", "step_sd", "tau_h", "slope_above"):
        v = g[k].dropna()
        out[f"pct_{k}"] = float((v < model[k]).mean() * 100) if len(v) else np.nan
        out[f"err_{k}"] = float((model[k] - v.median()) / abs(v.median())) * 100 if len(v) else np.nan
    return out


def persistence_model(sites: pd.DataFrame, curves: dict, label: str) -> dict:
    """
    Naive baseline: predict the test year with the calibration year's median site
    (curves and scalar metrics), no model at all. DCEM should match it on shape (it is
    calibrated to the same median) and add what persistence cannot: other locations,
    weather years, the IT/cooling split, heat.
    """
    g = sites[sites["dc_type"] == label]
    names = g["site"]
    m = {k: float(g[k].median()) for k in SCALARS}
    m["_profile"] = np.nanmedian([curves[n]["_profile"] for n in names], axis=0)
    m["_dow"] = np.nanmedian([curves[n]["_dow"] for n in names], axis=0)
    m["_month"] = np.nanmedian([curves[n]["_month"] for n in names], axis=0)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description="UKPN demand validation and calibration")
    ap.add_argument("--data", default=None)
    ap.add_argument("--calib-year", type=int, default=2024)
    ap.add_argument("--test-year", type=int, default=2025)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = load_ukpn(a.data)
    years = sorted(set(raw["utc"].dt.year))
    full_years = [y for y in years if y < max(years)] or years
    daily_t = daily_temperature([y for y in full_years if y in (a.calib_year, a.test_year)])
    print(f"Loaded {len(raw):,} rows, {raw['site'].nunique()} sites, "
          f"{raw['utc'].min():%Y-%m-%d} to {raw['utc'].max():%Y-%m-%d}")

    data = {}
    for y in (a.calib_year, a.test_year):
        sites, curves, log = site_metrics(raw, y, daily_t)
        log.to_csv(out / f"ukpn_cleaning_log_{y}.csv", index=False, float_format="%.4f")
        sites.to_csv(out / f"ukpn_site_metrics_{y}.csv", index=False, float_format="%.5f")
        summarise(sites).to_csv(out / f"ukpn_summary_{y}.csv", float_format="%.5f")
        data[y] = (sites, curves)
        kept = log[log["kept"]]
        print(f"{y}: kept {len(kept)}/{len(log)} sites ({(kept['dc_type'] == 'Enterprise').sum()} "
              f"enterprise, {(kept['dc_type'] == 'Co-located').sum()} co-located); zeros removed "
              f"{log['zeros'].sum():,}; spikes removed {log['spikes'].sum():,}")

    sites_c, curves_c = data[a.calib_year]
    calibrated, weather = {}, {}
    for y in (a.calib_year, a.test_year):
        _, weather[y] = model_metrics(DCParams(), y, daily_t)
    for label, preset in TYPES.items():
        tgt = target_for(sites_c, curves_c, label)
        calibrated[preset] = calibrate(tgt, replace(PRE_UKPN[preset], cooling_t_base_c=T_HINGE,
                                       cooling_slope_below=0.0, temp_factor_min=0.5,
                                       temp_factor_max=2.0), a.calib_year, daily_t,
                                       weather[a.calib_year])
        print(f"calibrated {preset}")

    rows, scores, model_curves = [], [], {}
    for y in (a.calib_year, a.test_year):
        sites, curves = data[y]
        split = "calibration" if y == a.calib_year else "test (out-of-sample)"
        variants = {"April 2025 model": ("legacy", None),
                    "DCEM uncalibrated": ("default", None),
                    "DCEM calibrated": ("calibrated", None)}
        for label, preset in TYPES.items():
            for vname, (kind, _) in variants.items():
                if kind == "legacy":
                    m, _ = model_metrics(None, y, daily_t, total=legacy_total(y, weather[y]))
                elif kind == "default":
                    m, _ = model_metrics(PRE_UKPN[preset], y, daily_t, weather[y])
                else:
                    m, _ = model_metrics(calibrated[preset], y, daily_t, weather[y])
                sc = score(m, sites, curves, label)
                scores.append({"year": y, "split": split, "type": label, "model": vname, **sc})
                rows.append({"year": y, "type": label, "source": vname,
                             **{k: m.get(k) for k in SCALARS}})
                model_curves[(y, label, vname)] = m
            if y == a.test_year:            # naive baseline: last year's median site
                m = persistence_model(sites_c, curves_c, label)
                sc = score(m, sites, curves, label)
                scores.append({"year": y, "split": split, "type": label,
                               "model": "persistence (calibration-year median)", **sc})
            g = sites[sites["dc_type"] == label]
            rows.append({"year": y, "type": label, "source": f"UKPN median (n={len(g)})",
                         **{k: g[k].median() for k in SCALARS}})

    comp = pd.DataFrame(rows)
    comp.to_csv(out / "ukpn_metrics_comparison.csv", index=False, float_format="%.5f")
    sc = pd.DataFrame(scores)
    sc.to_csv(out / "ukpn_scores.csv", index=False, float_format="%.4f")

    presets_json = {}
    for preset, p in calibrated.items():
        presets_json[preset] = {
            "daily_fourier": [round(v, 5) for v in p.daily_fourier],
            "dow_profile": [round(v, 5) for v in p.dow_profile],
            "noise_sd": round(p.noise_sd, 5), "noise_tau_h": round(p.noise_tau_h, 3),
            "white_sd": round(p.white_sd, 5),
            "cooling_slope_above": round(p.cooling_slope_above, 5),
            "cooling_t_base_c": p.cooling_t_base_c,
        }
    with open(out / "ukpn_calibrated_presets.json", "w") as f:
        json.dump({"calibration_year": a.calib_year, "test_year": a.test_year,
                   "source": "UKPN Data Centre Demand Profiles (CC BY 4.0)",
                   "n_sites": {k: int((sites_c["dc_type"] == k).sum()) for k in TYPES},
                   "presets": presets_json}, f, indent=2)

    pd.set_option("display.width", 220)
    show = ["year", "type", "source", "peak_hour_utc", "daily_amp_rel", "weekend_ratio", "resid_sd",
            "step_sd", "tau_h", "slope_above", "summer_winter"]
    print("\n", comp[show].round(4).to_string(index=False))
    print("\n", sc[["year", "split", "type", "model", "h1_phase_data", "h1_phase_model",
                    "h1_amp_data", "h1_amp_model", "r_daily", "r_dow", "r_month",
                    "rmse_daily_pct", "rmse_flat_pct", "skill_vs_flat", "rmse_site_median_pct",
                    "rmse_site_floor_pct"]].round(3).to_string(index=False))
    print("\n", sc[["year", "type", "model", "err_resid_sd", "err_step_sd", "err_tau_h",
                    "err_slope_above"]].round(1).to_string(index=False))
    print("\nCalibrated presets:", json.dumps(presets_json, indent=1))
    plot(data, model_curves, a, out / f"ukpn_validation_{a.calib_year}_{a.test_year}.png")
    print(f"\nResults written to {out}")


def plot(data, model_curves, a, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = a.test_year
    sites, curves = data[y]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
    fig.suptitle(f"DCEM vs UKPN, test year {y} (model calibrated on {a.calib_year})", fontsize=12)
    x = np.arange(HH) / 2 + 0.25
    styles = {"April 2025 model": dict(color="grey", ls=":"),
              "DCEM uncalibrated": dict(color="k", ls="--", lw=1),
              "DCEM calibrated": dict(color="C3", lw=2)}
    for col, label in enumerate(TYPES):
        names = sites.loc[sites["dc_type"] == label, "site"]
        P = np.array([curves[n]["_profile"] for n in names])
        D = np.array([curves[n]["_dow"] for n in names])
        a0 = ax[0, col]
        a0.fill_between(x, np.nanpercentile(P, 25, 0), np.nanpercentile(P, 75, 0), color="C0", alpha=0.2,
                        label="UKPN 25-75 %")
        a0.plot(x, np.nanmedian(P, 0), "C0", lw=2.5, label=f"UKPN median (n={len(names)})")
        a1 = ax[1, col]
        a1.fill_between(range(7), np.nanpercentile(D, 25, 0), np.nanpercentile(D, 75, 0), color="C0",
                        alpha=0.2)
        a1.plot(range(7), np.nanmedian(D, 0), "C0", lw=2.5, marker="o", label="UKPN median")
        for v, st in styles.items():
            m = model_curves[(y, label, v)]
            a0.plot(x, m["_profile"], label=v, **st)
            a1.plot(range(7), m["_dow"], marker="s", ms=4, label=v, **st)
        a0.set(title=f"{label}: weekday daily profile", xlabel="Hour (UTC)", ylabel="Load / mean", xlim=(0, 24))
        a1.set(title=f"{label}: day of week", xticks=range(7),
               xticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], ylabel="Load / mean")
    # seasonal (detrended) + temperature response
    a2 = ax[0, 2]
    M = np.array([curves[n]["_month"] for n in sites["site"]])
    a2.fill_between(range(1, 13), np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0), color="C0", alpha=0.2)
    a2.plot(range(1, 13), np.nanmedian(M, 0), "C0", lw=2.5, marker="o", label="UKPN median (detrended)")
    for v, st in styles.items():
        m = model_curves[(y, "Co-located", v)]
        a2.plot(range(1, 13), m["_month"], marker="s", ms=4, label=f"{v} (co-located)", **st)
    a2.set(title="Monthly whole-site load", xticks=range(1, 13), xlabel="Month", ylabel="Load / mean")
    a3 = ax[1, 2]
    for label, c in (("Enterprise", "C0"), ("Co-located", "C1")):
        v = sites.loc[sites["dc_type"] == label, "resid_sd"]
        a3.hist(v, bins=np.linspace(0, 0.2, 41), alpha=0.5, color=c, label=f"UKPN {label}")
        m = model_curves[(y, label, "DCEM calibrated")]
        a3.axvline(m["resid_sd"], color=c, lw=2, label=f"calibrated {label}")
        m0 = model_curves[(y, label, "April 2025 model")]
        a3.axvline(m0["resid_sd"], color=c, ls=":", label=f"April model {label}")
    a3.set(title="Short-term variability (residual sd / mean)", xlabel="sd", ylabel="Sites")
    for axx in ax.flat:
        axx.grid(alpha=0.3)
        axx.legend(fontsize=7)
    fig.savefig(path, dpi=150)
    plt.close(fig)
# ── Site-to-site spread (for DCParams.variability) ─────────────────────────

def calibrate_spread(raw=None, year: int = 2024, quantiles=(0.25, 0.75)) -> dict:
    """
    Noise parameters and daily-amplitude scale that reproduce the 25th and 75th
    percentile UKPN sites of each type (variability='low' / 'high').
    Shape and cooling stay at the median calibration.
    """
    raw = load_ukpn(None) if raw is None else raw
    daily_t = daily_temperature([year])
    sites, curves, _ = site_metrics(raw, year, daily_t)
    _, weather = model_metrics(DCParams(), year, daily_t)
    out = {}
    for label, preset in TYPES.items():
        g = sites[sites["dc_type"] == label]
        amp = np.hypot(g["a1"], g["b1"])
        med = target_for(sites, curves, label)
        base = DCParams(dc_type=preset).resolved()
        out[preset] = {}
        for name, q in zip(("low", "high"), quantiles):
            tgt = dict(med)
            for k in ("resid_sd", "step_sd", "tau_h"):
                tgt[k] = float(g[k].quantile(q))
            p = calibrate(tgt, base, year, daily_t, weather)
            out[preset][name] = {"noise_sd": round(p.noise_sd, 5), "noise_tau_h": round(p.noise_tau_h, 3),
                                 "white_sd": round(p.white_sd, 5),
                                 "shape_scale": round(float(amp.quantile(q) / amp.median()), 3)}
    return out



if __name__ == "__main__":
    main()
