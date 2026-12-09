"""Standard figures."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def _plt():
    import matplotlib
    if matplotlib.get_backend().lower() not in ("agg",) and not _has_display():
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _has_display() -> bool:
    import os
    import sys
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def plot_overview(result, save_path: Optional[Path] = None):
    """Four panels: year, a Monday-Sunday week in January and July, cooling vs temperature, heat."""
    import pandas as pd
    plt = _plt()
    df = result.profile
    s = result.summary
    loc = result.location
    fig, ax = plt.subplots(4, 1, figsize=(12, 13), constrained_layout=True)
    fig.suptitle(f"DCEM | {loc.name} | {result.metadata['year']} | "
                 f"annual PUE {s['annual_pue']:.3f}\n{result.metadata['weather']['description']}",
                 fontsize=10)

    daily = df.set_index("datetime")[["total_load_kw", "it_load_kw", "cooling_load_kw"]] \
        .resample("1D").mean()
    a = ax[0]
    a.plot(daily.index, daily["total_load_kw"], label="Total")
    a.plot(daily.index, daily["it_load_kw"], label="IT")
    a.plot(daily.index, daily["cooling_load_kw"], label="Cooling")
    a.set(ylabel="kW (daily mean)", title="Electricity demand")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    # first full Monday-Sunday week of January and of July
    a = ax[1]
    for month, style in ((1, "-"), (7, "--")):
        sub = df[df["datetime"].dt.month == month]
        mondays = sub[(sub["datetime"].dt.day_of_week == 0) & (sub["datetime"].dt.hour == 0)
                      & (sub["datetime"].dt.minute == 0)]
        if mondays.empty:
            continue
        start = mondays["datetime"].iloc[0]
        wk = df[(df["datetime"] >= start) & (df["datetime"] < start + pd.Timedelta(days=7))]
        x = (wk["datetime"] - start) / pd.Timedelta(hours=1)
        name = start.strftime("%b")
        a.plot(x, wk["total_load_kw"], style, label=f"Total ({name})")
        a.plot(x, wk["it_load_kw"], style, label=f"IT ({name})", alpha=0.7)
    a.set_xticks(range(0, 169, 24))
    a.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", ""])
    a.set(ylabel="kW", title="Typical week (UTC)")
    a.legend(fontsize=8, ncol=2)
    a.grid(alpha=0.3)

    a = ax[2]
    a.scatter(df["outdoor_temp_c"], df["cooling_load_kw"], s=1, alpha=0.2)
    a.set(xlabel="Outdoor temperature (°C)", ylabel="Cooling (kW)",
          title="Cooling power vs outdoor temperature")
    a.grid(alpha=0.3)

    heat = df.set_index("datetime")[["waste_heat_kw", "recoverable_heat_kw"]].resample("1D").mean()
    a = ax[3]
    a.plot(heat.index, heat["waste_heat_kw"], label="Waste heat")
    a.plot(heat.index, heat["recoverable_heat_kw"],
           label=f"Recoverable at ~{s['heat_source_temp_c']:.0f} °C")
    if "delivered_heat_kw" in df:
        d = df.set_index("datetime")["delivered_heat_kw"].resample("1D").mean()
        a.plot(d.index, d, label=f"Delivered by heat pump at {s['hp_supply_temp_c']:.0f} °C")
    a.set(ylabel="kW (daily mean)",
          title=f"Heat ({s['recoverable_heat_mwh']:,.0f} MWh/yr recoverable)")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        return Path(save_path)
    return fig
