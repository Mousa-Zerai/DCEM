"""
Global sensitivity analysis: which assumptions drive DCEM's outputs?

Case: 10 MW (IT) colocation data centre, City of Edinburgh, ERA5 2024, hourly,
heat pump with weather-compensated supply (80 °C at -5 °C, 65 °C at 15 °C), network
demand 60 GWh/yr from the built-in generator.

Method
------
1. Global: Latin-hypercube sample of all uncertain inputs over the ranges below
   (N runs), then standardised regression coefficients (SRC) and standardised
   rank regression coefficients (SRRC) for each output. SRC^2 approximates each
   input's share of output variance when the model is near-linear (R^2 close to 1);
   SRRC covers monotonic non-linear responses (R^2 on ranks reported).
2. Local: one-at-a-time low/high swings around the defaults (tornado).

Usage:  python validation/sensitivity_analysis.py --n 1000
Output: validation/results/sensitivity_*.csv, sensitivity_src.png, sensitivity_tornado.png
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from dcem import DCParams, simulate

OUT = Path(__file__).parent / "results"
YEAR = 2024

# name: (low, high, default, kind) ; kind 'p' = DCParams field, 'k' = simulate keyword
RANGES = {
    "pue": (1.2, 1.6, 1.4, "p"),
    "base_utilization": (0.40, 0.85, 0.65, "p"),
    "cooling_t_base_c": (8.0, 16.0, 12.0, "p"),
    "cooling_slope_above": (0.015, 0.045, 0.027, "p"),
    "infra_share": (0.1, 0.3, 0.2, "p"),
    "recovery_fraction": (0.3, 0.9, 0.4, "p"),
    "cooling_heat_fraction": (0.0, 0.3, 0.1, "p"),
    "source_temp_c": (20.0, 30.0, 25.0, "p"),
    "hp_carnot_efficiency": (0.4, 0.6, 0.5, "p"),
    "heat_base_temp_c": (14.0, 17.0, 15.5, "k"),
    "dhw_share": (0.10, 0.30, 0.15, "k"),
    "variability": (0.0, 1.0, 0.5, "v"),           # <1/3 low, <2/3 median, else high
}
OUTPUTS = ["total_energy_mwh", "annual_pue", "peak_total_kw", "recoverable_heat_mwh",
           "used_heat_mwh", "recovered_heat_used_fraction", "hp_cop", "hp_electricity_mwh"]
LABELS = {
    "pue": "PUE (free cooling)", "base_utilization": "Mean IT utilisation",
    "cooling_t_base_c": "Free-cooling threshold", "cooling_slope_above": "Cooling slope above threshold",
    "infra_share": "Infrastructure share", "recovery_fraction": "Heat recovery fraction",
    "cooling_heat_fraction": "Cooling-heat share", "source_temp_c": "Heat-source temperature",
    "hp_carnot_efficiency": "Heat-pump Carnot efficiency", "heat_base_temp_c": "Heating base temperature",
    "dhw_share": "Hot-water share of demand", "variability": "Site variability (low/med/high)",
    "total_energy_mwh": "Total electricity", "annual_pue": "Annual PUE", "peak_total_kw": "Peak demand",
    "recoverable_heat_mwh": "Recoverable heat", "used_heat_mwh": "Heat used by network",
    "recovered_heat_used_fraction": "Share of recovered heat used", "hp_cop": "Seasonal COP",
    "hp_electricity_mwh": "Heat-pump electricity",
}


def run_one(x: dict, weather) -> dict:
    base = DCParams(it_capacity_kw=10_000, dc_type="colocation",
                    hp_supply_curve=(-5.0, 80.0, 15.0, 65.0))
    pk = {k: v for k, v in x.items() if RANGES[k][3] == "p"}
    kw = {k: v for k, v in x.items() if RANGES[k][3] == "k"}
    var = x.get("variability", 0.5)
    pk["variability"] = "low" if var < 1 / 3 else ("median" if var < 2 / 3 else "high")
    r = simulate("City of Edinburgh", YEAR, 1.0, replace(base, **pk), weather=weather,
                 heat_demand_mwh=60_000, **kw)
    return {k: r.summary[k] for k in OUTPUTS}, r.weather


def lhs(n: int, d: int, rng) -> np.ndarray:
    u = (rng.permuted(np.tile(np.arange(n), (d, 1)), axis=1).T + rng.random((n, d))) / n
    return u


def src(X: np.ndarray, y: np.ndarray):
    Xs = (X - X.mean(0)) / X.std(0)
    ys = (y - y.mean()) / y.std()
    A = np.column_stack([np.ones(len(ys)), Xs])
    c, *_ = np.linalg.lstsq(A, ys, rcond=None)
    r2 = 1 - ((A @ c - ys) ** 2).sum() / (ys ** 2).sum()
    return c[1:], r2


def main(n: int = 1000, seed: int = 1):
    OUT.mkdir(parents=True, exist_ok=True)
    names = list(RANGES)
    rng = np.random.default_rng(seed)
    U = lhs(n, len(names), rng)
    lo = np.array([RANGES[k][0] for k in names])
    hi = np.array([RANGES[k][1] for k in names])
    X = lo + U * (hi - lo)
    weather, rows = None, []
    for i in range(n):
        out, weather = run_one(dict(zip(names, X[i])), weather)
        rows.append(out)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{n} runs")
    Y = pd.DataFrame(rows)
    samples = pd.concat([pd.DataFrame(X, columns=names), Y], axis=1)
    samples.to_csv(OUT / "sensitivity_samples.csv", index=False, float_format="%.5g")

    src_tab, srrc_tab, r2 = {}, {}, {}
    Xr = pd.DataFrame(X).rank().to_numpy()
    for o in OUTPUTS:
        y = Y[o].to_numpy(float)
        ok = np.isfinite(y)
        c, r2s = src(X[ok], y[ok])
        cr, r2r = src(Xr[ok], pd.Series(y[ok]).rank().to_numpy())
        src_tab[o], srrc_tab[o], r2[o] = c, cr, (r2s, r2r)
    S = pd.DataFrame(src_tab, index=names)
    R = pd.DataFrame(srrc_tab, index=names)
    S.loc["R2 (linear)"] = [r2[o][0] for o in OUTPUTS]
    R.loc["R2 (rank)"] = [r2[o][1] for o in OUTPUTS]
    S.to_csv(OUT / "sensitivity_src.csv", float_format="%.3f")
    R.to_csv(OUT / "sensitivity_srrc.csv", float_format="%.3f")
    stats = Y.describe(percentiles=[0.05, 0.5, 0.95]).T[["5%", "50%", "95%"]]
    stats.to_csv(OUT / "sensitivity_output_ranges.csv", float_format="%.4g")

    # one-at-a-time tornado around defaults
    defaults = {k: RANGES[k][2] for k in names}
    base_out, _ = run_one(defaults, weather)
    torn = []
    for k in names:
        for side, v in (("low", RANGES[k][0]), ("high", RANGES[k][1])):
            if k == "variability":
                v = 0.0 if side == "low" else 0.99
            o, _ = run_one({**defaults, k: v}, weather)
            torn.append({"input": k, "side": side,
                         **{m: (o[m] - base_out[m]) / base_out[m] * 100 for m in OUTPUTS}})
    T = pd.DataFrame(torn)
    T.to_csv(OUT / "sensitivity_tornado.csv", index=False, float_format="%.3f")

    pd.set_option("display.width", 250)
    print("\nOutput ranges (5th / 50th / 95th percentile):\n", stats.round(3).to_string())
    print("\nStandardised rank regression coefficients (SRRC):\n", R.round(2).to_string())
    plot_heatmap(R, OUT / "sensitivity_src.png")
    plot_tornado(T, base_out, OUT / "sensitivity_tornado.png")


def plot_heatmap(R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M = R.drop(index=R.index[-1])
    fig, ax = plt.subplots(figsize=(11, 6.2), constrained_layout=True)
    im = ax.imshow(M.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(M.shape[1]), [LABELS[c] for c in M.columns], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(M.shape[0]), [LABELS[r] for r in M.index], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            if abs(v) >= 0.1:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 else "black")
    r2 = R.iloc[-1]
    ax.set_title("Global sensitivity: standardised rank regression coefficients "
                 f"(rank R² {r2.min():.2f}–{r2.max():.2f})\n10 MW colocation, Edinburgh 2024, heat pump + 60 GWh network",
                 fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="SRRC")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tornado(T, base, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = ["total_energy_mwh", "annual_pue", "recoverable_heat_mwh", "used_heat_mwh"]
    fig, ax = plt.subplots(1, len(shown), figsize=(16, 5.5), constrained_layout=True, sharey=True)
    order = (T.groupby("input")[shown].apply(lambda g: g.abs().max().max()).sort_values()).index
    y = np.arange(len(order))
    for a, m in zip(ax, shown):
        low = T[T["side"] == "low"].set_index("input").loc[order, m]
        high = T[T["side"] == "high"].set_index("input").loc[order, m]
        a.barh(y, low, color="C0", label="input at low end")
        a.barh(y, high, color="C3", alpha=0.8, label="input at high end")
        a.axvline(0, color="k", lw=0.8)
        a.set_title(f"{LABELS[m]}\n(default {base[m]:,.3g})", fontsize=9)
        a.set_xlabel("% change from default")
        a.grid(alpha=0.3, axis="x")
    ax[0].set_yticks(y, [LABELS[k] for k in order], fontsize=8)
    ax[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("One-at-a-time sensitivity (each input to the ends of its range, others at default)", fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    main(a.n, a.seed)
