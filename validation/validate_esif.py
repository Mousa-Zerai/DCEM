"""
Validation 3: cooling, PUE and heat reuse against the NREL/NLR ESIF data centre.

Data (public, CC BY 4.0; check the licence on the landing page)
----
Clark, S. and Strelka, J. (2025). NLR HPC Facility Power Usage Effectiveness (PUE)
Data. NLR Data Catalog, Golden, CO. DOI 10.7799/3015212.
Files: README, power metrics (Parquet), weather station (Parquet). Put them in
data/raw/esif/. Expected columns (from the catalogue listing; confirm with README):
  power:   ts, cooling_kw, hvac_kw, it_power_kw, pump_kw, plug_and_light_kw, pue,
           energy_reuse (ERE), day
  weather: ts, outside_air_temp, outside_air_humidity, day
ESIF is a warm-water liquid-cooled HPC data centre with cooling towers and heat
reuse in the building (PUE ~1.03-1.06): it tests the low-PUE, liquid-cooled end.

What is tested (the things UKPN meter data could not test)
-------------
1. Cooling response: cooling overhead / IT power vs outdoor temperature, dry-bulb
   and wet-bulb (cooling towers follow wet-bulb). Hinge fit (threshold T_b, slope
   above, slope below), compared with DCEM's free-cooling hinge.
2. IT / cooling / infrastructure split: share of non-IT power that is cooling,
   pumps, HVAC, plug & light; whether "infrastructure" is constant (DCEM assumes so).
3. Driven prediction: DCEM fed with measured IT power and temperature
   (``it_kw=``), with cooling parameters fitted on one year and tested on the next;
   hourly PUE and cooling power error (RMSE, R^2, bias).
4. Heat reuse: reused heat = (PUE - ERE) x IT. Share of IT energy reused, monthly
   pattern (demand-limited: higher in winter), compared with DCEM's recoverable
   heat and its demand-capped use.

Usage
-----
    python validation/validate_esif.py --years 2017-2022 --fit-year 2018 --test-year 2019
    python validation/validate_esif.py --power p.parquet --weather w.parquet --temp-unit F
Timestamps in the published files are UTC (warmest hour 21 UTC = 14 MST); use --tz for
files in local time.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from dcem import DCParams
from dcem.model import simulate_profile

OUT = Path(__file__).parent / "results"
_DEF = DCParams()


# ── Loading ────────────────────────────────────────────────────────────────

def _read(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def _find(pattern_words):
    files = sorted(glob.glob("data/raw/esif/*.parquet")) + sorted(glob.glob("data/raw/esif/*.csv*"))
    for f in files:
        if all(w in f.lower() for w in pattern_words):
            return f
    return None


# The published files differ from the catalogue README (checked December 2026): the
# weather station columns are outdoor_air_*, ERE is in 'ere' ('energy_reuse' is empty
# before 2023 and holds impossible negative values after), a few logger rows are
# stamped 1970-01-01, and 'tags' / 'unit' are text labels. Timestamps are UTC.
WEATHER_ALIASES = {"outdoor_air_temp": "outside_air_temp",
                   "outdoor_air_humidity": "outside_air_humidity"}
VALID_FROM = pd.Timestamp("2015-01-01", tz="UTC")


def _tidy(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    df = df.rename(columns=WEATHER_ALIASES)
    if kind == "power" and "ere" in df:
        df = df.drop(columns=["energy_reuse"], errors="ignore").rename(columns={"ere": "energy_reuse"})
    return df.drop(columns=[c for c in ("tags", "unit") if c in df])


def parse_years(text):
    """'2017-2022' or '2018,2019' -> list of years; None -> None."""
    if not text:
        return None
    out = []
    for part in str(text).split(","):
        a, _, b = part.strip().partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _ts(df, tz):
    t = pd.to_datetime(df["ts"], utc=False)
    if t.dt.tz is None:
        t = t.dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
    return t.dt.tz_convert("UTC")


def stull_wet_bulb(t_c, rh):
    """Wet-bulb temperature (°C) from dry-bulb and RH (%), Stull (2011)."""
    t, rh = np.asarray(t_c, float), np.clip(np.asarray(rh, float), 1, 100)
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh)
            - np.arctan(rh - 1.676331) + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh)
            - 4.686035)


def load(power_path=None, weather_path=None, tz="UTC", temp_unit="auto",
         step="1h", years=None) -> pd.DataFrame:
    power_path = power_path or _find(["pue"])
    weather_path = weather_path or _find(["outside"])
    if not power_path or not weather_path:
        raise SystemExit("ESIF files not found in data/raw/esif/ (power: *PUE*, weather: *outside*). "
                         "See the docstring.")
    pw, wx = _tidy(_read(power_path), "power"), _tidy(_read(weather_path), "weather")
    pw["utc"], wx["utc"] = _ts(pw, tz), _ts(wx, tz)
    pw, wx = pw[pw["utc"] >= VALID_FROM], wx[wx["utc"] >= VALID_FROM]
    num = lambda d: d.drop(columns=[c for c in d.columns if c in ("ts", "day")]).set_index("utc") \
        .apply(pd.to_numeric, errors="coerce")  # noqa: E731
    p = num(pw).resample(step).mean()
    w = num(wx).resample(step).mean()
    df = p.join(w, how="inner")
    if years:
        df = df[df.index.year.isin(years)]
    t = df["outside_air_temp"]
    if temp_unit == "F" or (temp_unit == "auto" and t.quantile(0.99) > 45):
        df["outside_air_temp"] = (t - 32) * 5 / 9
        unit = "F (converted)"
    else:
        unit = "C"
    df["t_wb"] = stull_wet_bulb(df["outside_air_temp"], df["outside_air_humidity"])
    df.attrs.update(power=power_path, weather=weather_path, tz=tz, temp_unit=unit, years=years)
    # physical sanity filters
    df = df[(df["it_power_kw"] > 0) & (df["pue"].between(1.0, 2.0))]
    return df.dropna(subset=["it_power_kw", "cooling_kw", "outside_air_temp"])


# ── Analyses ───────────────────────────────────────────────────────────────

GRID_TB = np.arange(-5, 25.5, 0.5)


def hinge_fit(x, y, grid=GRID_TB):
    """y = a + b_below*min(x-Tb,0) + b_above*max(x-Tb,0); grid search on Tb."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    best = None
    for tb in grid:
        A = np.column_stack([np.ones(len(x)), np.minimum(x - tb, 0), np.maximum(x - tb, 0)])
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = float(((A @ c - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, tb, c)
    sse, tb, c = best
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - sse / sst
    # no-hinge baseline: a straight line in temperature. A hinge is only supported if it
    # explains clearly more than this (a grid search always returns *some* threshold).
    A1 = np.column_stack([np.ones(len(x)), x])
    c1, *_ = np.linalg.lstsq(A1, y, rcond=None)
    r2_lin = 1 - float(((A1 @ c1 - y) ** 2).sum()) / sst
    # relative slopes: per °C, as a fraction of the value at the threshold
    return {"t_base_c": float(tb), "level_at_tb": float(c[0]), "slope_above_abs": float(c[2]),
            "slope_below_abs": float(c[1]), "slope_above_rel": float(c[2] / c[0]),
            "slope_below_rel": float(c[1] / c[0]), "r2": float(r2), "r2_linear": float(r2_lin),
            "r2_gain_over_linear": float(r2 - r2_lin), "n": int(len(x))}


def hinge_bootstrap(x, y, blocks, n_boot=200, seed=0, grid=GRID_TB):
    """
    Block bootstrap of the hinge (resampling whole blocks, e.g. calendar months, to keep
    the autocorrelation): 5-95 % intervals for the threshold and the relative slope above.
    A wide threshold interval means the data do not pin down a free-cooling threshold.
    """
    x, y, blocks = np.asarray(x, float), np.asarray(y, float), np.asarray(blocks)
    ids = np.unique(blocks)
    groups = {b: np.flatnonzero(blocks == b) for b in ids}
    rng = np.random.default_rng(seed)
    tb, sl = [], []
    for _ in range(n_boot):
        pick = np.concatenate([groups[b] for b in rng.choice(ids, len(ids), replace=True)])
        h = hinge_fit(x[pick], y[pick], grid)
        tb.append(h["t_base_c"])
        sl.append(h["slope_above_rel"])
    q = lambda v: np.nanpercentile(v, [5, 95])  # noqa: E731
    (t5, t95), (s5, s95) = q(tb), q(sl)
    return {"t_base_p05": float(t5), "t_base_p95": float(t95),
            "slope_above_rel_p05": float(s5), "slope_above_rel_p95": float(s95), "n_boot": n_boot}


def overhead_columns(df):
    cool = df["cooling_kw"].fillna(0) + df.get("pump_kw", 0).fillna(0) + df.get("hvac_kw", 0).fillna(0)
    infra = df.get("plug_and_light_kw", pd.Series(0, index=df.index)).fillna(0)
    return cool, infra


def split_stats(df):
    cool, infra = overhead_columns(df)
    other = (df["pue"] - 1) * df["it_power_kw"] - cool - infra    # e.g. UPS / distribution losses
    tot_over = (df["pue"] - 1) * df["it_power_kw"]
    E = lambda s: float(s.sum())  # noqa: E731
    return {
        "annual_pue_energy_weighted": float((df["pue"] * df["it_power_kw"]).sum() / df["it_power_kw"].sum()),
        "mean_it_kw": float(df["it_power_kw"].mean()),
        "share_cooling_of_overhead": E(df["cooling_kw"]) / E(tot_over),
        "share_pumps_of_overhead": E(df.get("pump_kw", 0 * cool)) / E(tot_over),
        "share_hvac_of_overhead": E(df.get("hvac_kw", 0 * cool)) / E(tot_over),
        "share_plug_light_of_overhead": E(infra) / E(tot_over),
        "share_unaccounted_of_overhead": E(other) / E(tot_over),
        "plug_light_cv": float(infra.std() / infra.mean()) if infra.mean() > 0 else np.nan,
        "it_cv": float(df["it_power_kw"].std() / df["it_power_kw"].mean()),
    }


def driven_prediction(df_fit, df_test, temp_col, tb, slope_above, slope_below):
    """DCEM with measured IT and temperature; returns metrics on the test period."""
    cool_fit, infra_fit = overhead_columns(df_fit)
    pue_free = float(1 + ((cool_fit + infra_fit) / df_fit["it_power_kw"])[df_fit[temp_col] <= tb].mean())
    cap = float(df_fit["it_power_kw"].max() * 1.05)
    infra_share = float(infra_fit.mean() / ((pue_free - 1) * cap))
    p = DCParams(it_capacity_kw=cap, pue=pue_free, pue_mode="reference",
                 cooling_t_base_c=tb, cooling_slope_above=slope_above, cooling_slope_below=slope_below,
                 infra_share=min(max(infra_share, 0.0), 0.95), noise_sd=0, white_sd=0,
                 temp_factor_min=0.0, temp_factor_max=5.0)
    # naive baseline: the fit year's overhead ratio (overhead / IT) applied to the test IT
    ratio_fit = float((cool_fit + infra_fit).sum() / df_fit["it_power_kw"].sum())
    out = {}
    for name, d in (("fit", df_fit), ("test", df_test)):
        idx = pd.DatetimeIndex(d.index)
        sim, _ = simulate_profile(idx, d[temp_col].to_numpy(), p, it_kw=d["it_power_kw"].to_numpy())
        cool_obs, infra_obs = overhead_columns(d)
        obs = (cool_obs + infra_obs).to_numpy()
        mod = (sim["cooling_load_kw"] + sim["infrastructure_kw"]).to_numpy()
        pue_obs = 1 + obs / d["it_power_kw"].to_numpy()
        pue_mod = sim["actual_pue"].to_numpy()
        out[name] = {
            "overhead_rmse_kw": float(np.sqrt(np.mean((mod - obs) ** 2))),
            "overhead_bias_pct": float((mod.sum() - obs.sum()) / obs.sum() * 100),
            "overhead_r2": float(1 - ((mod - obs) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()),
            "pue_rmse": float(np.sqrt(np.mean((pue_mod - pue_obs) ** 2))),
            "annual_pue_obs": float(1 + obs.sum() / d["it_power_kw"].sum()),
            "annual_pue_model": float(1 + mod.sum() / d["it_power_kw"].sum()),
        }
        base = ratio_fit * d["it_power_kw"].to_numpy()
        out[name].update({
            "annual_pue_persistence": 1 + ratio_fit,
            "overhead_bias_persistence_pct": float((base.sum() - obs.sum()) / obs.sum() * 100),
            "overhead_r2_persistence": float(1 - ((base - obs) ** 2).sum()
                                             / ((obs - obs.mean()) ** 2).sum()),
        })
    return out, p


def heat_reuse(df):
    if "energy_reuse" not in df:
        return None, None
    ere = df["energy_reuse"]
    reuse_kw = ((df["pue"] - ere) * df["it_power_kw"]).clip(lower=0)
    m = pd.DataFrame({"reuse_mwh": reuse_kw.groupby(df.index.month).sum() / 1000,
                      "it_mwh": df["it_power_kw"].groupby(df.index.month).sum() / 1000,
                      "temp_c": df["outside_air_temp"].groupby(df.index.month).mean()})
    m["reuse_share_of_it"] = m["reuse_mwh"] / m["it_mwh"]
    tot = {"reuse_share_of_it_annual": float(reuse_kw.sum() / df["it_power_kw"].sum()),
           "reuse_winter_share_DJF": float(m.loc[[12, 1, 2], "reuse_share_of_it"].mean()),
           "reuse_summer_share_JJA": float(m.loc[[6, 7, 8], "reuse_share_of_it"].mean()),
           "dcem_recoverable_share_of_it_default": _DEF.recovery_fraction * _DEF.it_heat_fraction}
    return tot, m


def heat_reuse_by_year(df):
    """Reused heat / IT energy and mean PUE, ERE, IT per year."""
    if "energy_reuse" not in df:
        return None
    reuse_kw = ((df["pue"] - df["energy_reuse"]) * df["it_power_kw"]).clip(lower=0)
    g = df.index.year
    return pd.DataFrame({"hours": df["it_power_kw"].groupby(g).size(),
                         "mean_it_kw": df["it_power_kw"].groupby(g).mean(),
                         "pue": (df["pue"] * df["it_power_kw"]).groupby(g).sum()
                         / df["it_power_kw"].groupby(g).sum(),
                         "ere": (df["energy_reuse"] * df["it_power_kw"]).groupby(g).sum()
                         / df["it_power_kw"].groupby(g).sum(),
                         "reuse_share_of_it": reuse_kw.groupby(g).sum() / df["it_power_kw"].groupby(g).sum(),
                         "mean_reuse_kw": reuse_kw.groupby(g).mean()})


def heat_reuse_month_by_year(df):
    """Reused heat / IT energy for each month of each year (rows: year, columns: month).
    Pooling all years mixes years with very different reuse levels and gaps; this shows
    whether a seasonal (space-heating) pattern holds within years."""
    if "energy_reuse" not in df:
        return None
    reuse_kw = ((df["pue"] - df["energy_reuse"]) * df["it_power_kw"]).clip(lower=0)
    key = [df.index.year, df.index.month]
    share = reuse_kw.groupby(key).sum() / df["it_power_kw"].groupby(key).sum()
    return share.unstack()


# ── Main ───────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description="ESIF cooling / PUE / heat-reuse validation")
    ap.add_argument("--power")
    ap.add_argument("--weather")
    ap.add_argument("--tz", default="UTC", help="time zone of 'ts' (published files: UTC)")
    ap.add_argument("--years", default=None,
                    help="years to analyse, e.g. 2017-2022 (one operating regime; IT and PUE "
                         "changed with the new HPC system in 2023-24)")
    ap.add_argument("--fit-year", type=int, default=None, help="driven prediction: fit year")
    ap.add_argument("--test-year", type=int, default=None, help="driven prediction: test year")
    ap.add_argument("--temp-unit", choices=["auto", "C", "F"], default="auto")
    ap.add_argument("--bootstrap", type=int, default=200,
                    help="block-bootstrap resamples (by calendar month) for hinge intervals; 0 = off")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load(a.power, a.weather, a.tz, a.temp_unit, years=parse_years(a.years))
    years = sorted(set(df.index.year))
    counts = df.groupby(df.index.year).size()
    full = [y for y in years if counts[y] > 0.8 * 8760]
    print(f"Loaded {len(df):,} hourly rows {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}; "
          f"temperature unit {df.attrs['temp_unit']}; ts time zone {df.attrs['tz']}; "
          f"near-complete years: {full}")

    cool, infra = overhead_columns(df)
    df["cool_over_it"] = cool / df["it_power_kw"]
    blocks = df.index.year * 100 + df.index.month
    rows = []
    for col, label in (("outside_air_temp", "dry-bulb"), ("t_wb", "wet-bulb")):
        h = hinge_fit(df[col], df["cool_over_it"])
        if a.bootstrap:
            h.update(hinge_bootstrap(df[col], df["cool_over_it"], blocks, a.bootstrap))
        rows.append({"driver": label, **h})
        ci = (f", T_b 5-95 % [{h['t_base_p05']:.1f}, {h['t_base_p95']:.1f}]" if a.bootstrap else "")
        print(f"cooling/IT vs {label}: T_b {h['t_base_c']:.1f} °C, slope above {h['slope_above_rel']*100:.2f} %/°C, "
              f"below {h['slope_below_rel']*100:.2f} %/°C, R² {h['r2']:.3f} "
              f"(straight line {h['r2_linear']:.3f}){ci}")
    hinge = pd.DataFrame(rows)
    hinge.to_csv(out / "esif_cooling_hinge.csv", index=False, float_format="%.5f")

    split = split_stats(df)
    pd.Series(split).to_csv(out / "esif_power_split.csv", header=["value"])
    print("power split:", {k: round(v, 3) for k, v in split.items()})

    if a.fit_year and a.test_year:
        full = [a.fit_year, a.test_year]
    if len(full) >= 2:
        fit_y, test_y = full[-2], full[-1]
        d_fit = df[df.index.year == fit_y]
        # driver and hinge from the fit year only: the test year must stay unseen
        fits = {lab: hinge_fit(d_fit[c], d_fit["cool_over_it"])
                for c, lab in (("outside_air_temp", "dry-bulb"), ("t_wb", "wet-bulb"))}
        lab = max(fits, key=lambda k: fits[k]["r2"])
        best = fits[lab]
        col = "outside_air_temp" if lab == "dry-bulb" else "t_wb"
        pred, p = driven_prediction(d_fit, df[df.index.year == test_y], col,
                                    best["t_base_c"], best["slope_above_rel"], best["slope_below_rel"])
        best = {"driver": lab, **best}
        print(f"driven prediction ({best['driver']}), fit {fit_y} -> test {test_y}:", pred)
        pt = pd.DataFrame(pred).T
        pt["year"] = [fit_y, test_y]
        pt["driver"], pt["hinge_t_base_c"] = best["driver"], best["t_base_c"]
        pt["hinge_slope_above_rel"] = best["slope_above_rel"]
        pt.to_csv(out / "esif_driven_prediction.csv", float_format="%.5f")

    reuse, monthly = heat_reuse(df)
    if reuse:
        print("heat reuse:", {k: round(v, 3) for k, v in reuse.items()})
        pd.Series(reuse).to_csv(out / "esif_heat_reuse.csv", header=["value"])
        monthly.to_csv(out / "esif_heat_reuse_monthly.csv", float_format="%.4f")
        by_year = heat_reuse_by_year(df)
        by_year.to_csv(out / "esif_heat_reuse_by_year.csv", float_format="%.4f")
        heat_reuse_month_by_year(df).to_csv(out / "esif_heat_reuse_month_by_year.csv",
                                             float_format="%.4f")
        print("heat reuse by year:\n", by_year.round(3).to_string())

    plot(df, hinge, monthly, out / "esif_validation.png")
    print(f"Results written to {out}")


def plot(df, hinge, monthly, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for a_, (col, label) in zip(ax[:2], (("outside_air_temp", "dry-bulb"), ("t_wb", "wet-bulb"))):
        a_.scatter(df[col], df["cool_over_it"] * 100, s=1, alpha=0.15)
        h = hinge[hinge["driver"] == label].iloc[0]
        x = np.linspace(df[col].min(), df[col].max(), 200)
        y = h["level_at_tb"] + h["slope_below_abs"] * np.minimum(x - h["t_base_c"], 0) \
            + h["slope_above_abs"] * np.maximum(x - h["t_base_c"], 0)
        a_.plot(x, y * 100, "r", lw=2, label=f"hinge T_b={h['t_base_c']:.1f} °C, R²={h['r2']:.2f}")
        a_.set(xlabel=f"Outdoor {label} temperature (°C)", ylabel="Cooling overhead / IT (%)",
               title=f"ESIF cooling vs {label}")
        a_.legend(fontsize=8)
        a_.grid(alpha=0.3)
    if monthly is not None:
        a_ = ax[2]
        a_.bar(monthly.index, monthly["reuse_share_of_it"] * 100, label="ESIF reused heat / IT energy")
        share = _DEF.recovery_fraction * _DEF.it_heat_fraction * 100
        a_.axhline(share, color="r", ls="--", label=f"DCEM recoverable (default {share:.0f} %)")
        a_.set(xlabel="Month", ylabel="%", title="Heat reuse by month", xticks=range(1, 13))
        a_.legend(fontsize=8)
        a_.grid(alpha=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
