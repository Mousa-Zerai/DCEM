"""
Validation 2: electricity demand shape and variability vs UK Power Networks data.

Data
----
UKPN "Data Centre Demand Profiles" (ukpn-data-centre-demand-profiles), CC BY 4.0.
96 data centres in London, South East and East of England, half-hourly, 2023 onwards.
``hh_utilisation_ratio`` = observed apparent import power / maximum import capacity
of the site's meter(s). It is a whole-site meter reading (IT + cooling +
infrastructure), so the comparison is made on DCEM's ``total_load_kw``.

Download: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-data-centre-demand-profiles/export/
(Parquet, whole dataset; free login). Save to data/raw/ukpn/.

Method
------
1. Cleaning, per site: drop zero readings (site offline / not yet energised);
   drop spikes above Q3 + 5 IQR of that site; keep sites with >= 300 valid days
   in the analysis year.
2. Normalise each site by its own mean in the analysis year. The absolute ratio
   (mean ~0.2-0.4) depends on how much spare import capacity a site holds, which
   is not a property DCEM models; the *shape* is.
3. Metrics per site: mean weekday daily profile (UTC) and its peak hour and
   relative amplitude; weekend/weekday ratio; monthly profile; residual
   variability after removing the site's mean week and a 7-day rolling mean
   (sd, half-hour step sd, correlation time).
4. Run DCEM for London on the same year and compute the same metrics on
   total_load_kw, for each workload preset.
5. Calibrate the enterprise and colocation presets so DCEM reproduces the UKPN
   median site of that type (iterative matching of amplitude, peak hour,
   weekend ratio, residual sd and correlation time).

Usage
-----
    python validation/validate_demand_ukpn.py                       # 2024
    python validation/validate_demand_ukpn.py --year 2025 --data path/to/file.parquet
Outputs in validation/results/: ukpn_*.csv, ukpn_*.png, ukpn_calibrated_presets.json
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

# UKPN licence areas centre on London; fixed coordinates keep runs reproducible/offline
LONDON = from_coordinates(51.5072, -0.1276, "London")

OUT = Path(__file__).parent / "results"
HH = 48                                  # half-hours per day


# ── Loading and cleaning ───────────────────────────────────────────────────

def load_ukpn(path: str | None) -> pd.DataFrame:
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
    """Return (clean half-hourly data for ``year``, per-site cleaning log)."""
    d = df[df["utc"].dt.year == year].copy()
    log = []
    keep = []
    for site, g in d.groupby("site"):
        n0 = len(g)
        g = g[g["ratio"] > 0]
        n_zero = n0 - len(g)
        if len(g) == 0:
            log.append(dict(site=site, dc_type=None, n=n0, zeros=n_zero, spikes=0,
                            valid_days=0, kept=False))
            continue
        q1, q3 = g["ratio"].quantile([0.25, 0.75])
        hi = q3 + 5 * (q3 - q1)
        n_spike = int((g["ratio"] > hi).sum())
        g = g[g["ratio"] <= hi]
        days = g["utc"].dt.floor("D").nunique()
        ok = days >= min_days
        log.append(dict(site=site, dc_type=g["dc_type"].iloc[0], n=n0, zeros=n_zero,
                        spikes=n_spike, valid_days=days, mean_ratio=g["ratio"].mean(), kept=ok))
        if ok:
            keep.append(g)
    return pd.concat(keep), pd.DataFrame(log)


# ── Metrics (same code for UKPN sites and DCEM) ────────────────────────────

def series_metrics(t: pd.DatetimeIndex, x: np.ndarray) -> dict:
    """Shape and variability metrics of one half-hourly series (any units)."""
    s = pd.Series(np.asarray(x, float), index=t).sort_index()
    s = s / s.mean()
    slot = s.index.hour * 2 + s.index.minute // 30
    dow = s.index.day_of_week
    wk = s[dow < 5]
    prof = wk.groupby(slot[dow < 5]).mean().reindex(range(HH))
    peak_slot = _refine_peak(prof.to_numpy())
    amp = float((prof.max() - prof.min()) / 2)
    weekend_ratio = float(s[dow >= 5].mean() / wk.mean())
    month = s.groupby(s.index.month).mean()
    # residual after removing the mean week (day-of-week x half-hour)
    key = dow * HH + slot
    week = s.groupby(key).transform("mean")
    resid = (s - week)
    # remove slow drift (seasonal cooling, multi-day weather) so that the
    # residual describes short-term variability; applied identically to data and model
    resid = resid - resid.rolling("7D", center=True, min_periods=48).mean()
    # contiguous half-hours only for step and autocorrelation
    full = resid.reindex(pd.date_range(resid.index.min(), resid.index.max(), freq="30min"))
    step = full.diff().dropna()
    r = full.to_numpy()
    lag = lambda k: pd.Series(r).autocorr(k)  # noqa: E731
    lag_steps = (1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 72, 96, 144, 192)
    acf = [lag(k) for k in lag_steps]
    # correlation time: lag where ACF first falls below 1/e (linear interpolation)
    lags_h = np.array(lag_steps) / 2.0
    a = np.array(acf)
    tau = np.nan
    below = np.where(a < np.exp(-1))[0]
    if len(below):
        i = below[0]
        if i == 0:
            tau = 0.5 * (1 - np.exp(-1)) / max(1 - a[0], 1e-9)
        else:
            x0, x1, y0, y1 = lags_h[i - 1], lags_h[i], a[i - 1], a[i]
            tau = x0 + (np.exp(-1) - y0) * (x1 - x0) / (y1 - y0)
    # weekday profile in GMT (Nov-Feb) and BST (May-Aug) months: is the peak tied to clock time?
    def peak_hour(months):
        m = wk[wk.index.month.isin(months)]
        p = m.groupby(m.index.hour * 2 + m.index.minute // 30).mean()
        return p.idxmax() / 2 if len(p) else np.nan
    return {
        "peak_hour_utc": peak_slot / 2 + 0.25,   # slot centre
        "peak_hour_utc_winter": peak_hour([11, 12, 1, 2]),
        "peak_hour_utc_summer": peak_hour([5, 6, 7, 8]),
        "daily_amp_rel": amp,
        "weekend_ratio": weekend_ratio,
        "resid_sd_rel": float(resid.std()),
        "step_sd_rel": float(step.std()),
        "acf_30min": float(a[0]),
        "tau_h": float(tau),
        "winter_summer_ratio": float(month.reindex([12, 1, 2]).mean() / month.reindex([6, 7, 8]).mean()),
        "_profile": prof.to_numpy(),
        "_month": month.reindex(range(1, 13)).to_numpy(),
        "_dow": s.groupby(dow).mean().reindex(range(7)).to_numpy(),
    }


def _refine_peak(p: np.ndarray) -> float:
    """Peak position in slots, refined by a parabola through the max and its neighbours (circular)."""
    i = int(np.nanargmax(p))
    y0, y1, y2 = p[(i - 1) % len(p)], p[i], p[(i + 1) % len(p)]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return (i + float(np.clip(off, -0.5, 0.5))) % len(p)


SCALARS = ["peak_hour_utc", "peak_hour_utc_winter", "peak_hour_utc_summer", "daily_amp_rel",
           "weekend_ratio", "resid_sd_rel", "step_sd_rel", "acf_30min", "tau_h",
           "winter_summer_ratio"]


def site_table(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows, curves = [], {}
    for site, g in d.groupby("site"):
        m = series_metrics(pd.DatetimeIndex(g["utc"]), g["ratio"].to_numpy())
        curves[site] = {k: m.pop(k) for k in ("_profile", "_month", "_dow")}
        rows.append({"site": site, "dc_type": g["dc_type"].iloc[0], **m})
    return pd.DataFrame(rows), curves


def model_metrics(params: DCParams, year: int, weather=None) -> tuple[dict, object]:
    r = simulate(LONDON, year, 0.5, params, weather=weather)
    m = series_metrics(pd.DatetimeIndex(r.profile["datetime"]), r.profile["total_load_kw"].to_numpy())
    return m, r.weather


# ── Calibration ────────────────────────────────────────────────────────────

def calibrate(target: dict, base: DCParams, year: int, weather, iters: int = 6) -> DCParams:
    """Match daily amplitude, peak hour, weekend ratio, residual sd and correlation time."""
    p = base.resolved()
    for _ in range(iters):
        m, _ = model_metrics(p, year, weather)
        p = replace(
            p,
            daily_amplitude=max(p.daily_amplitude * target["daily_amp_rel"] / max(m["daily_amp_rel"], 1e-6), 0.0),
            peak_hour=(p.peak_hour + (target["peak_hour_utc"] - m["peak_hour_utc"])) % 24,
            weekend_drop=float(np.clip(p.weekend_drop + (m["weekend_ratio"] - target["weekend_ratio"]), 0, 0.5)),
            noise_sd=max(p.noise_sd * target["resid_sd_rel"] / max(m["resid_sd_rel"], 1e-6), 0.0),
            noise_tau_h=float(np.clip(p.noise_tau_h * target["tau_h"] / max(m["tau_h"], 1e-3), 0.5, 500))
            if np.isfinite(target["tau_h"]) and np.isfinite(m["tau_h"]) else p.noise_tau_h,
        )
    return p


# ── Main ───────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", default=None, help="UKPN parquet/csv (default: data/raw/ukpn/*)")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = load_ukpn(a.data)
    print(f"Loaded {len(raw):,} rows, {raw['site'].nunique()} sites, "
          f"{raw['utc'].min():%Y-%m-%d} to {raw['utc'].max():%Y-%m-%d}")
    d, log = clean(raw, a.year)
    log.to_csv(out / f"ukpn_cleaning_log_{a.year}.csv", index=False, float_format="%.4f")
    kept = log[log["kept"]]
    print(f"{a.year}: kept {len(kept)} of {len(log)} sites "
          f"({(kept['dc_type'] == 'Enterprise').sum()} enterprise, "
          f"{(kept['dc_type'] == 'Co-located').sum()} co-located); "
          f"zeros removed {log['zeros'].sum():,}, spikes removed {log['spikes'].sum():,}")

    sites, curves = site_table(d)
    sites.to_csv(out / f"ukpn_site_metrics_{a.year}.csv", index=False, float_format="%.4f")

    def q(g):
        return pd.Series({f"{k}_{s}": g[k].quantile(p) for k in SCALARS
                          for s, p in (("p25", .25), ("median", .5), ("p75", .75))})
    summary = pd.concat({"All": q(sites),
                         **{t: q(g) for t, g in sites.groupby("dc_type")}}, axis=1).T
    summary.insert(0, "n_sites", [len(sites)] + [len(g) for _, g in sites.groupby("dc_type")])

    # model before and after calibration
    weather = None
    rows = {}
    curves_model = {}
    presets = {"Enterprise": "enterprise", "Co-located": "colocation"}
    calibrated = {}
    for label, preset in presets.items():
        base = DCParams(dc_type=preset)
        m0, weather = model_metrics(base, a.year, weather)
        curves_model[f"DCEM {preset} (default)"] = m0
        rows[f"DCEM {preset} (default)"] = {k: m0[k] for k in SCALARS}
        if label in sites["dc_type"].values:
            g = sites[sites["dc_type"] == label]
            target = {k: g[k].median() for k in SCALARS}
            pc = calibrate(target, base, a.year, weather)
            m1, _ = model_metrics(pc, a.year, weather)
            curves_model[f"DCEM {preset} (calibrated)"] = m1
            rows[f"DCEM {preset} (calibrated)"] = {k: m1[k] for k in SCALARS}
            calibrated[preset] = {k: round(float(getattr(pc, k)), 4) for k in
                                  ("daily_amplitude", "peak_hour", "weekend_drop",
                                   "noise_sd", "noise_tau_h")}
    model_tab = pd.DataFrame(rows).T
    model_tab.insert(0, "n_sites", np.nan)
    med = summary[[c for c in summary.columns if c.endswith("_median")]].rename(
        columns=lambda c: c[:-7])
    med.insert(0, "n_sites", summary["n_sites"])
    comparison = pd.concat([med.rename(index=lambda i: f"UKPN {i} (median site)"), model_tab])
    comparison.to_csv(out / f"ukpn_vs_dcem_{a.year}.csv", float_format="%.4f")
    summary.to_csv(out / f"ukpn_summary_{a.year}.csv", float_format="%.4f")

    # shape correlations of the mean curves
    def mean_curve(kind, label=None):
        names = sites["site"] if label is None else sites.loc[sites["dc_type"] == label, "site"]
        return np.nanmean([curves[n][kind] for n in names], axis=0)
    corr = {}
    for name, m in curves_model.items():
        label = "Enterprise" if "enterprise" in name else "Co-located"
        corr[name] = {f"r_{k[1:]}": float(np.corrcoef(mean_curve(k, label), m[k])[0, 1])
                      for k in ("_profile", "_dow", "_month")}
    pd.DataFrame(corr).T.to_csv(out / f"ukpn_shape_correlation_{a.year}.csv", float_format="%.3f")

    with open(out / "ukpn_calibrated_presets.json", "w") as f:
        json.dump({"year": a.year, "source": "UKPN Data Centre Demand Profiles (CC BY 4.0)",
                   "sites_used": int(len(sites)), "presets": calibrated}, f, indent=2)

    pd.set_option("display.width", 200)
    show = ["n_sites", "peak_hour_utc", "daily_amp_rel", "weekend_ratio", "resid_sd_rel",
            "step_sd_rel", "tau_h", "winter_summer_ratio"]
    print("\n", comparison[show].round(3).to_string())
    print("\nShape correlation of mean curves (r):\n", pd.DataFrame(corr).T.round(3).to_string())
    print("\nCalibrated presets:", json.dumps(calibrated, indent=1))
    plot(sites, curves, curves_model, a.year, out / f"ukpn_vs_dcem_{a.year}.png")
    print(f"\nResults written to {out}")


def plot(sites, curves, curves_model, year, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    x = np.arange(HH) / 2
    for label, colour in (("Enterprise", "C0"), ("Co-located", "C1")):
        names = sites.loc[sites["dc_type"] == label, "site"]
        if not len(names):
            continue
        P = np.array([curves[n]["_profile"] for n in names])
        ax[0, 0].fill_between(x, np.nanpercentile(P, 25, 0), np.nanpercentile(P, 75, 0),
                              color=colour, alpha=0.15)
        ax[0, 0].plot(x, np.nanmedian(P, 0), colour, lw=2, label=f"UKPN {label} median (n={len(names)})")
        D = np.array([curves[n]["_dow"] for n in names])
        ax[0, 1].plot(range(7), np.nanmedian(D, 0), colour, lw=2, marker="o", label=f"UKPN {label}")
        M = np.array([curves[n]["_month"] for n in names])
        ax[1, 0].plot(range(1, 13), np.nanmedian(M, 0), colour, lw=2, marker="o", label=f"UKPN {label}")
    for name, m in curves_model.items():
        if "calibrated" not in name:
            continue
        colour = "C0" if "enterprise" in name else "C1"
        ax[0, 0].plot(x, m["_profile"], colour, ls="--", label=name)
        ax[0, 1].plot(range(7), m["_dow"], colour, ls="--", marker="s", label=name)
        ax[1, 0].plot(range(1, 13), m["_month"], colour, ls="--", marker="s", label=name)
    ax[0, 0].set(xlabel="Hour (UTC)", ylabel="Load / annual mean", title=f"Weekday daily profile, {year}")
    ax[0, 1].set(xticks=range(7), xticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                 ylabel="Load / annual mean", title="Day of week")
    ax[1, 0].set(xticks=range(1, 13), xlabel="Month", ylabel="Load / annual mean",
                 title="Monthly (whole-site load: includes cooling)")
    a = ax[1, 1]
    for label, colour in (("Enterprise", "C0"), ("Co-located", "C1")):
        v = sites.loc[sites["dc_type"] == label, "resid_sd_rel"]
        if len(v):
            a.hist(v, bins=20, alpha=0.5, color=colour, label=f"UKPN {label}")
    for name, m in curves_model.items():
        if "calibrated" in name:
            a.axvline(m["resid_sd_rel"], color="C0" if "enterprise" in name else "C1", ls="--", label=name)
    a.set(xlabel="Residual sd (after removing mean week) / mean", ylabel="Sites",
          title="Variability around the mean week")
    for axx in ax.flat:
        axx.grid(alpha=0.3)
        axx.legend(fontsize=7)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
