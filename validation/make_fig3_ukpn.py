"""
Fig. 3 of the DCEM SoftwareX paper: DCEM against UK Power Networks data,
model fitted to 2024 and scored on 2025.

Two steps:

1. From the raw UKPN data (run once, takes a few minutes, needs internet for ERA5):

       python validation/make_fig3_ukpn.py --from-raw

   This repeats the pipeline of validate_demand_ukpn.py (cleaning, calibration on
   2024, scoring on 2025) and writes the aggregated curves that the figure needs to
   validation/results/ukpn_fig3_data.csv. That file holds only medians, quartiles
   and model curves (no site-level series), so it can be committed.

2. Plot (seconds; also runs on its own once the CSV exists):

       python validation/make_fig3_ukpn.py

   writes validation/results/fig3_ukpn_validation.pdf (and a .png preview).

Panel (f) uses the committed files ukpn_site_metrics_2025.csv and
ukpn_metrics_comparison.csv; the RMSE labels come from ukpn_scores.csv.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
DATA_CSV = RES / "ukpn_fig3_data.csv"
TYPES = {"Co-located": "colocation", "Enterprise": "enterprise"}   # UKPN label -> preset


# ── Step 1: aggregated curves from the raw data ─────────────────────────────
def build_data(raw_path: str | None, calib_year: int, test_year: int) -> pd.DataFrame:
    sys.path.insert(0, str(HERE))
    import validate_demand_ukpn as v

    from dcem import DCParams

    raw = v.load_ukpn(raw_path)
    daily_t = v.daily_temperature([calib_year, test_year])
    data = {y: v.site_metrics(raw, y, daily_t)[:2] for y in (calib_year, test_year)}
    sites_c, curves_c = data[calib_year]
    sites_t, curves_t = data[test_year]

    weather = {y: v.model_metrics(DCParams(), y, daily_t)[1] for y in (calib_year, test_year)}
    rows = []

    def add(label, panel, series, values):
        for i, val in enumerate(np.asarray(values, float)):
            rows.append(dict(type=label, panel=panel, series=series, x=i, value=val))

    for label, preset in TYPES.items():
        base = replace(v.PRE_UKPN[preset], cooling_t_base_c=v.T_HINGE, cooling_slope_below=0.0,
                       temp_factor_min=0.5, temp_factor_max=2.0)
        cal = v.calibrate(v.target_for(sites_c, curves_c, label), base, calib_year, daily_t,
                          weather[calib_year])
        models = {
            "dcem_calibrated": v.model_metrics(cal, test_year, daily_t, weather[test_year])[0],
            "dcem_uncalibrated": v.model_metrics(v.PRE_UKPN[preset], test_year, daily_t,
                                                 weather[test_year])[0],
            "original_script": v.model_metrics(None, test_year, daily_t,
                                               total=v.legacy_total(test_year, weather[test_year]))[0],
            "persistence": v.persistence_model(sites_c, curves_c, label),
        }
        names = sites_t.loc[sites_t["dc_type"] == label, "site"]
        for panel in ("_profile", "_dow", "_month"):
            M = np.array([curves_t[n][panel] for n in names])
            add(label, panel, "measured_p25", np.nanpercentile(M, 25, axis=0))
            add(label, panel, "measured_median", np.nanmedian(M, axis=0))
            add(label, panel, "measured_p75", np.nanpercentile(M, 75, axis=0))
            for k, m in models.items():
                add(label, panel, k, m[panel])
        sc = v.score(models["dcem_calibrated"], sites_t, curves_t, label)
        print(f"{label}: n = {len(names)}, daily RMSE DCEM = {sc['rmse_daily_pct']:.2f}% "
              f"(paper: 0.34% co-located, 0.71% enterprise)")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_CSV, index=False, float_format="%.6f")
    print(f"wrote {DATA_CSV}")
    return df


# ── Step 2: the figure ──────────────────────────────────────────────────────
BLUE, BLUE_BAND, ORANGE = "#257de0", "#cfe2f8", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {   # series -> line style; measured data are drawn separately
    "dcem_calibrated": dict(color=ORANGE, lw=1.7, zorder=5, label="DCEM, calibrated on 2024"),
    "persistence": dict(color=INK, lw=0.9, ls=(0, (4, 2)), zorder=4,
                        label="Persistence (2024 median)"),
    "dcem_uncalibrated": dict(color="#9a9a9a", lw=0.9, ls=(0, (1, 1.5)), zorder=3,
                              label="DCEM before calibration"),
}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def plot(df: pd.DataFrame, out: Path, show_original: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
        "axes.edgecolor": "#999999", "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "pdf.fonttype": 42,
    })
    style = dict(STYLE)
    if show_original:
        style["original_script"] = dict(color="#b5b5b5", lw=0.8, ls=(0, (6, 2, 1, 2)), zorder=2,
                                        label="Original script (v1)")

    scores = pd.read_csv(RES / "ukpn_scores.csv")
    sites = pd.read_csv(RES / "ukpn_site_metrics_2025.csv")
    comp = pd.read_csv(RES / "ukpn_metrics_comparison.csv")
    test_year = int(scores["year"].max())
    sc = scores[scores["year"] == test_year]

    def curve(label, panel, series):
        g = df[(df["type"] == label) & (df["panel"] == panel) & (df["series"] == series)]
        return g.sort_values("x")["value"].to_numpy()

    def measured(ax, x, label, panel, marker=None):
        ax.fill_between(x, curve(label, panel, "measured_p25"), curve(label, panel, "measured_p75"),
                        color=BLUE_BAND, lw=0, zorder=1)
        ax.plot(x, curve(label, panel, "measured_median"), color=BLUE, lw=1.7, zorder=4,
                marker=marker, ms=3)

    def models(ax, x, label, panel, marker=None):
        for s, st in style.items():
            y = curve(label, panel, s)
            if len(y):
                ax.plot(x, y, marker=marker if s == "dcem_calibrated" else None, ms=3,
                        **{k: v for k, v in st.items() if k != "label"})

    def tidy(ax, title):
        ax.set_title(title, loc="left", color=INK, pad=4)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(1.0, color="#bdbdbd", lw=0.6, zorder=0)       # flat profile
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))

    def rmse_note(ax, label):
        g = sc[sc["type"] == label].set_index("model")
        dcem = g.loc["DCEM calibrated", "rmse_daily_pct"]
        pers = g.loc["persistence (calibration-year median)", "rmse_daily_pct"]
        flat = g.loc["DCEM calibrated", "rmse_flat_pct"]
        ax.text(0.03, 0.04, f"RMSE  DCEM {dcem:.2f}%\n"
                            f"persistence {pers:.2f}%,  flat {flat:.2f}%",
                transform=ax.transAxes, fontsize=6.5, color=INK, va="bottom",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d0d0d0", lw=0.5))

    def yrange(panel, labels=("Co-located", "Enterprise"), pad=0.35):
        """Axis range set by the measured band, DCEM and persistence; the much larger
        swing of the uncalibrated model is allowed to leave the axes (its RMSE is in
        ukpn_scores.csv)."""
        v = np.concatenate([curve(lab, panel, s) for lab in labels for s in
                            ("measured_p25", "measured_p75", "dcem_calibrated", "persistence")])
        lo, hi = np.nanmin(v), np.nanmax(v)
        m = (hi - lo) * pad
        return lo - m, hi + m

    n = sites.groupby("dc_type").size()
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.9))
    hours = np.arange(48) / 2 + 0.25

    # (a, b) weekday daily profiles; shared y range
    for col, (label, name) in enumerate([("Co-located", "Colocation"), ("Enterprise", "Enterprise")]):
        a = ax[0, col]
        measured(a, hours, label, "_profile")
        models(a, hours, label, "_profile")
        tidy(a, f"({'ab'[col]}) {name}, weekdays (n = {n[label]})")
        a.set(xlim=(0, 24), xticks=range(0, 25, 6), xlabel="Hour (UTC)")
        rmse_note(a, label)
    for a in ax[0, :2]:
        a.set_ylim(*yrange("_profile"))
    ax[0, 0].set_ylabel("Load / annual mean")

    # (c) monthly load, colocation sites, multi-year trend removed
    a = ax[0, 2]
    months = np.arange(1, 13)
    measured(a, months, "Co-located", "_month", marker="o")
    models(a, months, "Co-located", "_month", marker="o")
    tidy(a, "(c) Colocation, by month")
    a.set_ylim(*yrange("_month", labels=("Co-located",), pad=0.15))
    a.set(xticks=months, xticklabels=list("JFMAMJJASOND"), xlabel="Month (trend removed)")
    r = sc[(sc["type"] == "Co-located") & (sc["model"] == "DCEM calibrated")]["r_month"].iloc[0]
    a.text(0.03, 0.96, f"r = {r:.2f}", transform=a.transAxes, fontsize=6.5, va="top", color=INK)

    # (d, e) day of week; shared y range
    for col, (label, name) in enumerate([("Co-located", "Colocation"), ("Enterprise", "Enterprise")]):
        a = ax[1, col]
        measured(a, np.arange(7), label, "_dow", marker="o")
        models(a, np.arange(7), label, "_dow", marker="o")
        tidy(a, f"({'de'[col]}) {name}, by day of week")
        a.set(xticks=range(7), xticklabels=DAYS)
        r = sc[(sc["type"] == label) & (sc["model"] == "DCEM calibrated")]["r_dow"].iloc[0]
        a.text(0.03, 0.04, f"r = {r:.2f}", transform=a.transAxes, fontsize=6.5, color=INK)
    for a in ax[1, :2]:
        a.set_ylim(*yrange("_dow"))
    ax[1, 0].set_ylabel("Load / annual mean")

    # (f) short-term variability of each site, log scale
    a = ax[1, 2]
    rng = np.random.default_rng(1)
    for row, label in enumerate(["Enterprise", "Co-located"]):
        v = sites.loc[sites["dc_type"] == label, "resid_sd"].to_numpy()
        a.scatter(v, row + rng.uniform(-0.17, 0.17, len(v)), s=7, color=BLUE, alpha=0.45, lw=0,
                  zorder=3)
        a.plot([np.median(v)] * 2, [row - 0.3, row + 0.3], color=BLUE, lw=1.8, zorder=4)
        c = comp[(comp["year"] == comp["year"].max()) & (comp["type"] == label)].set_index("source")
        a.scatter(c.loc["DCEM calibrated", "resid_sd"], row, marker="D", s=26, color=ORANGE,
                  edgecolor="white", lw=0.6, zorder=6)
        a.scatter(c.loc["DCEM uncalibrated", "resid_sd"], row, marker="o", s=20, facecolor="white",
                  edgecolor="#8a8a8a", lw=0.9, zorder=5)
    a.set_xscale("log")
    a.set(yticks=[0, 1], yticklabels=["Enterprise", "Colocation"], ylim=(-0.6, 2.25),
          xlabel="Residual SD / mean (log scale)")
    a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    a.set_title("(f) Short-term variability", loc="left", color=INK, pad=4)
    a.grid(axis="x", color=GRID, lw=0.5, which="major")
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(axis="y", length=0)
    key = [Line2D([], [], color=BLUE, marker="o", ls="none", ms=3, alpha=0.6, label="Site"),
           Line2D([], [], color=BLUE, marker="|", ls="none", ms=8, mew=1.8, label="Median"),
           Line2D([], [], color=ORANGE, marker="D", ls="none", ms=4.5, mec="white", label="DCEM"),
           Line2D([], [], color="#8a8a8a", marker="o", ls="none", ms=4, mfc="white",
                  label="Before calibration")]
    a.legend(handles=key, loc="upper center", ncol=2, frameon=False, fontsize=6.2,
             handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)

    # one shared legend
    handles = [Line2D([], [], color=BLUE, lw=1.7, label="UKPN median, 2025"),
               Patch(color=BLUE_BAND, label="UKPN interquartile range")]
    handles += [Line2D([], [], **{k: v for k, v in st.items() if k != "zorder"})
                for st in style.values()]
    handles += [Line2D([], [], color="#bdbdbd", lw=0.6, label="Flat profile")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=1.4, w_pad=1.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight")
    print(f"wrote {out} and {out.with_suffix('.png')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from-raw", action="store_true", help="rebuild the aggregated CSV from raw UKPN data")
    ap.add_argument("--data", default=None, help="raw UKPN file (default: data/raw/ukpn/*)")
    ap.add_argument("--calib-year", type=int, default=2024)
    ap.add_argument("--test-year", type=int, default=2025)
    ap.add_argument("--show-original", action="store_true", help="also draw the original v1 script")
    ap.add_argument("--out", default=str(RES / "fig3_ukpn_validation.pdf"))
    a = ap.parse_args(argv)
    if a.from_raw or not DATA_CSV.exists():
        df = build_data(a.data, a.calib_year, a.test_year)
    else:
        df = pd.read_csv(DATA_CSV)
    plot(df, Path(a.out), show_original=a.show_original)


if __name__ == "__main__":
    main()
