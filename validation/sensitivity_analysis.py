"""
Global sensitivity analysis: which assumptions drive DCEM's outputs?

Case: 10 MW (IT) colocation data centre, City of Edinburgh, ERA5 2024, hourly,
heat pump with weather-compensated supply (80 °C at -5 °C, 65 °C at 15 °C), network
demand from the built-in generator.

Methods
-------
1. ``--method lhs`` (default): Latin-hypercube sample of all uncertain inputs over the
   ranges below (N runs), then standardised regression coefficients (SRC) and
   standardised rank regression coefficients (SRRC) for each output. SRRC² is close to
   each input's share of output variance when the rank model fits well (rank R² ≥ 0.9,
   reported). Convergence is checked by recomputing SRRC on the first N/4 and N/2 runs.
2. ``--method sobol``: variance-based Sobol indices (first-order S1 and total ST with
   bootstrap 95 % intervals; Saltelli sampling, N·(d + 2) runs, needs ``SALib``). Use it
   to confirm the LHS ranking and to see interactions (ST − S1), e.g. recovery fraction
   × utilisation, which act multiplicatively on recoverable heat.
3. One-at-a-time low/high swings around the defaults (tornado), with both methods.

Ranges (see RANGE_NOTES): chosen to cover real sites, not just "± x %".

Usage:  python validation/sensitivity_analysis.py --n 1000
        python validation/sensitivity_analysis.py --method sobol --n 1024
        python validation/sensitivity_analysis.py --n 100 --synthetic      (offline smoke test)
Output: validation/results/sensitivity_*.csv, sensitivity_src.png, sensitivity_tornado.png,
        sensitivity_heat_use.png (and sensitivity_sobol.csv / .png with --method sobol)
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
SITE = "City of Edinburgh"

# name: (low, high, default, kind) ; kind 'p' = DCParams field, 'k' = simulate keyword,
# 'v' = variability level (sampled on [0, 1): < 1/3 low, < 2/3 median, else high)
RANGES = {
    "pue": (1.15, 1.70, 1.4, "p"),
    "base_utilization": (0.25, 0.85, 0.65, "p"),
    "cooling_t_base_c": (8.0, 16.0, 12.0, "p"),
    "cooling_slope_above": (0.010, 0.050, 0.027, "p"),
    "infra_share": (0.1, 0.3, 0.2, "p"),
    "recovery_fraction": (0.3, 0.9, 0.4, "p"),
    "cooling_heat_fraction": (0.0, 0.3, 0.1, "p"),
    "source_temp_c": (18.0, 32.0, 25.0, "p"),
    "hp_carnot_efficiency": (0.4, 0.6, 0.5, "p"),
    "heat_demand_gwh": (20.0, 120.0, 60.0, "k"),
    "heat_base_temp_c": (14.0, 17.0, 15.5, "k"),
    "dhw_share": (0.10, 0.30, 0.15, "k"),
    "variability": (0.0, 1.0, 0.5, "v"),
}
# Why these ranges (also in validation/README.md and docs/assumptions.md)
RANGE_NOTES = {
    "pue": "Free-cooling (reference) PUE. EU 2024 reporting: national averages 1.15-1.66, "
           "EU mean 1.36; Uptime 2025 global annual mean 1.54 (annual > free-cooling value).",
    "base_utilization": "Mean IT power / IT capacity. German register 2026: sites use ~35 % of "
                        "connected capacity; UKPN import ratio 0.2-0.3; mature sites up to ~0.85.",
    "cooling_t_base_c": "Free-cooling threshold; UKPN hinge at 12 °C (daily mean); chiller-only "
                        "plants switch earlier, economiser-rich plants later.",
    "cooling_slope_above": "UKPN cross-validation: slope error -40 % to +110 % across splits.",
    "infra_share": "UPS, lighting, security as share of overhead at mean load.",
    "recovery_fraction": "Share of waste heat captured for reuse; retrofit air 0.3-0.5, "
                         "chilled-water with full heat-pump sizing ~0.9.",
    "cooling_heat_fraction": "Fans/pumps inside the captured loop; 0 (all outside) to 0.3.",
    "source_temp_c": "Air-cooled loop: H&M Stockholm ~20 °C, Meta Odense 27 °C, warm hot aisle ~32 °C.",
    "hp_carnot_efficiency": "Large heat pumps 0.4-0.6 of Carnot.",
    "heat_demand_gwh": "Network annual demand; 10 MW site recovers ~10-50 GWh/yr, so this spans "
                       "networks smaller and larger than the source.",
    "heat_base_temp_c": "UK degree-day base 15.5 °C; 14-17 °C for building stock.",
    "dhw_share": "Domestic hot water share of network demand.",
    "variability": "25th / median / 75th percentile UKPN site.",
}
OUTPUTS = ["total_energy_mwh", "annual_pue", "peak_total_kw", "recoverable_heat_mwh",
           "source_heat_used_mwh", "recovered_heat_used_fraction", "erf", "hp_cop",
           "hp_electricity_mwh"]
LABELS = {
    "pue": "PUE (free cooling)", "base_utilization": "Mean IT utilisation",
    "cooling_t_base_c": "Free-cooling threshold", "cooling_slope_above": "Cooling slope above threshold",
    "infra_share": "Infrastructure share", "recovery_fraction": "Heat recovery fraction",
    "cooling_heat_fraction": "Cooling-heat share", "source_temp_c": "Heat-source temperature",
    "hp_carnot_efficiency": "Heat-pump Carnot efficiency", "heat_demand_gwh": "Network heat demand",
    "heat_base_temp_c": "Heating base temperature",
    "dhw_share": "Hot-water share of demand", "variability": "Site variability (low/med/high)",
    "total_energy_mwh": "Total electricity", "annual_pue": "Annual PUE", "peak_total_kw": "Peak demand",
    "recoverable_heat_mwh": "Recoverable heat", "source_heat_used_mwh": "DC heat used by network",
    "recovered_heat_used_fraction": "Share of recovered heat used", "erf": "Energy reuse factor (ERF)",
    "hp_cop": "Seasonal COP", "hp_electricity_mwh": "Heat-pump electricity",
}


def run_one(x: dict, weather, synthetic: bool = False) -> tuple[dict, object]:
    base = DCParams(it_capacity_kw=10_000, dc_type="colocation",
                    hp_supply_curve=(-5.0, 80.0, 15.0, 65.0))
    pk = {k: v for k, v in x.items() if RANGES[k][3] == "p"}
    kw = {k: v for k, v in x.items() if RANGES[k][3] == "k" and k != "heat_demand_gwh"}
    var = x.get("variability", 0.5)
    pk["variability"] = "low" if var < 1 / 3 else ("median" if var < 2 / 3 else "high")
    demand_mwh = 1000.0 * x.get("heat_demand_gwh", RANGES["heat_demand_gwh"][2])
    r = simulate(SITE, YEAR, 1.0, replace(base, **pk), weather=weather,
                 weather_source="synthetic" if synthetic else "era5",
                 heat_demand_mwh=demand_mwh, **kw)
    return {k: r.summary[k] for k in OUTPUTS}, r.weather


def lhs(n: int, d: int, rng) -> np.ndarray:
    return (rng.permuted(np.tile(np.arange(n), (d, 1)), axis=1).T + rng.random((n, d))) / n


def src(X: np.ndarray, y: np.ndarray):
    Xs = (X - X.mean(0)) / X.std(0)
    ys = (y - y.mean()) / y.std()
    A = np.column_stack([np.ones(len(ys)), Xs])
    c, *_ = np.linalg.lstsq(A, ys, rcond=None)
    r2 = 1 - ((A @ c - ys) ** 2).sum() / (ys ** 2).sum()
    return c[1:], r2


def rank_coefficients(X: np.ndarray, Y: pd.DataFrame, names: list[str]):
    """SRC and SRRC tables (rows: inputs + R², columns: outputs)."""
    src_tab, srrc_tab, r2 = {}, {}, {}
    Xr = pd.DataFrame(X).rank().to_numpy()
    for o in OUTPUTS:
        y = Y[o].to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() < len(names) + 5 or np.nanstd(y[ok]) == 0:
            src_tab[o] = srrc_tab[o] = np.full(len(names), np.nan)
            r2[o] = (np.nan, np.nan)
            continue
        c, r2s = src(X[ok], y[ok])
        cr, r2r = src(Xr[ok], pd.Series(y[ok]).rank().to_numpy())
        src_tab[o], srrc_tab[o], r2[o] = c, cr, (r2s, r2r)
    S = pd.DataFrame(src_tab, index=names)
    R = pd.DataFrame(srrc_tab, index=names)
    S.loc["R2 (linear)"] = [r2[o][0] for o in OUTPUTS]
    R.loc["R2 (rank)"] = [r2[o][1] for o in OUTPUTS]
    return S, R


def run_lhs(n: int, seed: int, synthetic: bool):
    names = list(RANGES)
    rng = np.random.default_rng(seed)
    U = lhs(n, len(names), rng)
    lo = np.array([RANGES[k][0] for k in names])
    hi = np.array([RANGES[k][1] for k in names])
    X = lo + U * (hi - lo)
    weather, rows = None, []
    for i in range(n):
        out, weather = run_one(dict(zip(names, X[i])), weather, synthetic)
        rows.append(out)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{n} runs")
    Y = pd.DataFrame(rows)
    samples = pd.concat([pd.DataFrame(X, columns=names), Y], axis=1)
    samples.to_csv(OUT / "sensitivity_samples.csv", index=False, float_format="%.5g")
    S, R = rank_coefficients(X, Y, names)
    S.to_csv(OUT / "sensitivity_src.csv", float_format="%.3f")
    R.to_csv(OUT / "sensitivity_srrc.csv", float_format="%.3f")
    # convergence: SRRC on the first quarter / half of the sample vs all of it
    conv = []
    for m in (n // 4, n // 2):
        if m >= 4 * len(names):
            _, Rm = rank_coefficients(X[:m], Y.iloc[:m], names)
            d = (Rm.iloc[:-1] - R.iloc[:-1]).abs()
            conv.append({"n": m, "max_abs_change_srrc": float(np.nanmax(d.to_numpy())),
                         "top_input_unchanged": bool((Rm.iloc[:-1].abs().idxmax()
                                                      == R.iloc[:-1].abs().idxmax()).all())})
    pd.DataFrame(conv).to_csv(OUT / "sensitivity_convergence.csv", index=False, float_format="%.3f")
    stats = Y.describe(percentiles=[0.05, 0.5, 0.95]).T[["5%", "50%", "95%"]]
    stats.to_csv(OUT / "sensitivity_output_ranges.csv", float_format="%.4g")
    plot_heatmap(R, OUT / "sensitivity_src.png")
    plot_heat_use(samples, OUT / "sensitivity_heat_use.png")
    return weather, R, stats, pd.DataFrame(conv)


def run_sobol(n: int, seed: int, synthetic: bool):
    try:
        from SALib.analyze import sobol as sobol_analyze
        from SALib.sample import sobol as sobol_sample
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("--method sobol needs SALib: pip install SALib") from exc
    names = list(RANGES)
    problem = {"num_vars": len(names), "names": names,
               "bounds": [[RANGES[k][0], RANGES[k][1]] for k in names]}
    X = sobol_sample.sample(problem, n, calc_second_order=False, seed=seed)
    weather, rows = None, []
    for i, x in enumerate(X):
        out, weather = run_one(dict(zip(names, x)), weather, synthetic)
        rows.append(out)
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{len(X)} runs")
    Y = pd.DataFrame(rows)
    tabs = []
    for o in OUTPUTS:
        y = Y[o].to_numpy(float)
        if not np.isfinite(y).all() or np.std(y) == 0:
            continue
        Si = sobol_analyze.analyze(problem, y, calc_second_order=False, seed=seed)
        tabs.append(pd.DataFrame({"output": o, "input": names, "S1": Si["S1"],
                                  "S1_conf": Si["S1_conf"], "ST": Si["ST"],
                                  "ST_conf": Si["ST_conf"]}))
    T = pd.concat(tabs, ignore_index=True)
    T.to_csv(OUT / "sensitivity_sobol.csv", index=False, float_format="%.4f")
    plot_sobol(T, OUT / "sensitivity_sobol.png")
    return weather, T


def run_tornado(weather, synthetic: bool):
    names = list(RANGES)
    defaults = {k: RANGES[k][2] for k in names}
    base_out, _ = run_one(defaults, weather, synthetic)
    torn = []
    for k in names:
        for side, v in (("low", RANGES[k][0]), ("high", RANGES[k][1])):
            if k == "variability":
                v = 0.0 if side == "low" else 0.99
            o, _ = run_one({**defaults, k: v}, weather, synthetic)
            torn.append({"input": k, "side": side,
                         **{m: (o[m] - base_out[m]) / base_out[m] * 100 if base_out[m] else np.nan
                            for m in OUTPUTS}})
    T = pd.DataFrame(torn)
    T.to_csv(OUT / "sensitivity_tornado.csv", index=False, float_format="%.3f")
    plot_tornado(T, base_out, OUT / "sensitivity_tornado.png")
    return T


def main(n: int = 1000, seed: int = 1, method: str = "lhs", synthetic: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"input": k, "low": v[0], "high": v[1], "default": v[2],
                   "note": RANGE_NOTES[k]} for k, v in RANGES.items()]) \
        .to_csv(OUT / "sensitivity_ranges.csv", index=False)
    pd.set_option("display.width", 250)
    if method == "sobol":
        weather, T = run_sobol(n, seed, synthetic)
        print("\nSobol indices (S1 / ST):\n",
              T.pivot(index="input", columns="output", values="ST").round(2).to_string())
    else:
        weather, R, stats, conv = run_lhs(n, seed, synthetic)
        print("\nOutput ranges (5th / 50th / 95th percentile):\n", stats.round(3).to_string())
        print("\nStandardised rank regression coefficients (SRRC):\n", R.round(2).to_string())
        print("\nConvergence:\n", conv.to_string(index=False))
    run_tornado(weather, synthetic)


# ── Figures ────────────────────────────────────────────────────────────────

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_heatmap(R, path):
    plt = _mpl()
    M = R.drop(index=R.index[-1])
    fig, ax = plt.subplots(figsize=(11.5, 6.4), constrained_layout=True)
    im = ax.imshow(M.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(M.shape[1]), [LABELS[c] for c in M.columns], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(M.shape[0]), [LABELS[r] for r in M.index], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            if np.isfinite(v) and abs(v) >= 0.1:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 else "black")
    r2 = R.iloc[-1]
    ax.set_title("Global sensitivity: standardised rank regression coefficients "
                 f"(rank R² {np.nanmin(r2):.2f}–{np.nanmax(r2):.2f})\n10 MW colocation, "
                 f"{SITE} {YEAR}, weather-compensated heat pump, network demand 20–120 GWh/yr",
                 fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="SRRC")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heat_use(samples, path):
    """Share of recovered heat used against the size of the network relative to the source."""
    plt = _mpl()
    ratio = samples["heat_demand_gwh"] * 1000 / samples["recoverable_heat_mwh"]
    fig, ax = plt.subplots(figsize=(6.5, 4.3), constrained_layout=True)
    sc = ax.scatter(ratio, samples["recovered_heat_used_fraction"], s=6,
                    c=samples["heat_base_temp_c"], cmap="viridis", alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("Network annual demand / recoverable heat (–)")
    ax.set_ylabel("Share of recovered heat used")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3, which="both")
    fig.colorbar(sc, ax=ax, label="Heating base temperature (°C)")
    ax.set_title("Heat use is set mainly by network size relative to the source", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sobol(T, path):
    plt = _mpl()
    shown = ["total_energy_mwh", "recoverable_heat_mwh", "source_heat_used_mwh",
             "recovered_heat_used_fraction"]
    shown = [o for o in shown if o in set(T["output"])]
    fig, ax = plt.subplots(1, len(shown), figsize=(4.2 * len(shown), 5.5),
                           constrained_layout=True, sharey=True)
    ax = np.atleast_1d(ax)
    names = list(RANGES)
    y = np.arange(len(names))
    for a, o in zip(ax, shown):
        t = T[T["output"] == o].set_index("input").loc[names]
        a.barh(y - 0.2, t["S1"], 0.4, xerr=t["S1_conf"], color="C0", label="S1 (first order)")
        a.barh(y + 0.2, t["ST"], 0.4, xerr=t["ST_conf"], color="C3", alpha=0.8, label="ST (total)")
        a.set_title(LABELS[o], fontsize=9)
        a.set_xlim(-0.05, 1.05)
        a.grid(alpha=0.3, axis="x")
    ax[0].set_yticks(y, [LABELS[k] for k in names], fontsize=8)
    ax[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Sobol indices with bootstrap 95 % intervals", fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tornado(T, base, path):
    plt = _mpl()
    shown = ["total_energy_mwh", "annual_pue", "recoverable_heat_mwh", "source_heat_used_mwh"]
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
    fig.suptitle("One-at-a-time sensitivity (each input to the ends of its range, others at default)",
                 fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000,
                    help="LHS runs, or Sobol base sample (runs = n·(d+2))")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--method", choices=["lhs", "sobol"], default="lhs")
    ap.add_argument("--synthetic", action="store_true",
                    help="offline synthetic weather (smoke test only; not for results)")
    ap.add_argument("--out", default=None, help="output folder (default validation/results)")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
    main(a.n, a.seed, a.method, a.synthetic)
