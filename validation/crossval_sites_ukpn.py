"""
Validation 2b: does the calibration transfer to data centres it has never seen?

``validate_demand_ukpn.py`` calibrates on 2024 and tests on 2025, but on the same
sites. Here the UKPN sites of each type are split at random into two halves,
repeatedly: DCEM is calibrated on one half (2024) and scored on the other half,
both in 2024 (unseen sites) and in 2025 (unseen sites and unseen year). The score
on the calibration half in 2025 (seen sites, unseen year) is reported alongside.

Usage:  python validation/crossval_sites_ukpn.py --splits 30
Output: validation/results/ukpn_crossval_sites.csv, ukpn_crossval_summary.csv,
        ukpn_crossval_sites.png
"""

from __future__ import annotations

import argparse
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("vukpn", HERE / "validate_demand_ukpn.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

METRICS = ["rmse_daily_pct", "rmse_flat_pct", "skill_vs_flat", "rmse_site_median_pct",
           "rmse_site_floor_pct", "r_daily", "r_dow", "r_month", "err_resid_sd", "err_step_sd",
           "err_tau_h", "err_slope_above"]


def run(splits: int = 30, seed: int = 0, calib_year: int = 2024, test_year: int = 2025,
        out: Path = V.OUT) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    raw = V.load_ukpn(None)
    daily_t = V.daily_temperature([calib_year, test_year])
    data = {y: V.site_metrics(raw, y, daily_t)[:2] for y in (calib_year, test_year)}
    weather = {y: V.model_metrics(V.DCParams(), y, daily_t)[1] for y in (calib_year, test_year)}
    rng = np.random.default_rng(seed)
    rows = []
    for label, preset in V.TYPES.items():
        sites_c, curves_c = data[calib_year]
        names = np.array(sorted(set(sites_c.loc[sites_c["dc_type"] == label, "site"])
                                & set(data[test_year][0]["site"])))
        for k in range(splits):
            perm = rng.permutation(names)
            cal, tst = set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])
            tgt = V.target_for(sites_c[sites_c["site"].isin(cal)], curves_c, label)
            base = replace(V.PRE_UKPN[preset], cooling_t_base_c=V.T_HINGE, cooling_slope_below=0.0,
                           temp_factor_min=0.5, temp_factor_max=2.0)
            p = V.calibrate(tgt, base, calib_year, daily_t, weather[calib_year])
            for year, group, who in ((calib_year, tst, "unseen sites, same year"),
                                     (test_year, tst, "unseen sites, unseen year"),
                                     (test_year, cal, "seen sites, unseen year")):
                sites, curves = data[year]
                m, _ = V.model_metrics(p, year, daily_t, weather[year])
                sc = V.score(m, sites[sites["site"].isin(group)], curves, label)
                rows.append({"type": label, "split": k, "test": who, "model": "DCEM",
                             "n_cal": len(cal), "n_test": len(group),
                             **{c: sc[c] for c in METRICS}})
                if who != "seen sites, unseen year":
                    # naive baseline: the calibration half's own median site, 2024
                    pm = V.persistence_model(sites_c[sites_c["site"].isin(cal)], curves_c, label)
                    sb = V.score(pm, sites[sites["site"].isin(group)], curves, label)
                    rows.append({"type": label, "split": k, "test": who,
                                 "model": "persistence", "n_cal": len(cal),
                                 "n_test": len(group), **{c: sb[c] for c in METRICS}})
            print(f"{label} split {k + 1}/{splits} done")
    df = pd.DataFrame(rows)
    df.to_csv(out / "ukpn_crossval_sites.csv", index=False, float_format="%.4f")
    q = df.groupby(["type", "test", "model"])[METRICS].quantile([0.1, 0.5, 0.9]).unstack()
    summary = pd.DataFrame({f"{m}": [f"{q.loc[i, (m, 0.5)]:.3g} [{q.loc[i, (m, 0.1)]:.3g}, {q.loc[i, (m, 0.9)]:.3g}]"
                                     for i in q.index] for m in METRICS}, index=q.index)
    summary.to_csv(out / "ukpn_crossval_summary.csv")
    pd.set_option("display.width", 250, "display.max_colwidth", 30)
    print("\nMedian [10th, 90th percentile] over splits:\n", summary.to_string())
    plot(df, out / "ukpn_crossval_sites.png")
    return df


def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tests = ["seen sites, unseen year", "unseen sites, same year", "unseen sites, unseen year"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for a, (m, lab) in zip(ax, (("rmse_daily_pct", "Daily-profile RMSE (% of mean)"),
                               ("r_month", "Monthly correlation r (detrended)"),
                               ("err_resid_sd", "Residual variability error (%)"))):
        data, ticks = [], []
        for t in ("Co-located", "Enterprise"):
            for s in tests:
                data.append(df[(df["type"] == t) & (df["test"] == s)
                               & (df["model"] == "DCEM")][m].dropna())
                ticks.append(f"{t}\n{s.replace(', ', chr(10))}")
        a.boxplot(data, widths=0.6)
        a.set_xticks(range(1, len(ticks) + 1), ticks, fontsize=6.5)
        a.set_title(lab, fontsize=10)
        a.grid(alpha=0.3)
        if m.startswith("err"):
            a.axhline(0, color="k", lw=0.8)
    fig.suptitle("Calibration transfer to unseen UKPN sites (repeated random 50/50 site splits)", fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.splits, a.seed)
