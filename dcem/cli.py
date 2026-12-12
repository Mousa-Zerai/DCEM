"""
Command-line interface.

    dcem locations [--group ESES]
    dcem run "East Lothian" --year 2024 --timestep 0.5 --it-capacity 500 --pue 1.4 --out results
    dcem run --lat 55.969 --lon -2.965 --name Cockenzie --year 2024
    dcem group ESES --year 2024 --out results/eses
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .locations import GROUP_DESCRIPTIONS, list_locations
from .model import COOLING_TECH, DC_TYPES, DCParams


def _add_model_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("data centre")
    g.add_argument("--it-capacity", type=float, default=500.0, help="IT capacity, kW (default 500)")
    g.add_argument("--pue", type=float, default=1.4,
                   help="PUE in free cooling (outdoor <= 12 °C) at mean load (default 1.4); see --pue-mode")
    g.add_argument("--utilisation", type=float, default=0.65, help="mean IT utilisation 0-1")
    g.add_argument("--dc-type", choices=list(DC_TYPES), default="colocation")
    g.add_argument("--variability", choices=["median", "low", "high"], default="median",
                   help="site-to-site spread: 25th (low) / 75th (high) percentile UKPN site")
    g.add_argument("--idle-fraction", type=float, default=0.0,
                   help="server idle power as fraction of peak (0 = linear)")
    g.add_argument("--pue-mode", choices=["reference", "annual", "legacy"], default="reference")
    g.add_argument("--cooling-tech", choices=list(COOLING_TECH), default="air")
    g.add_argument("--recovery-fraction", type=float, default=0.40)
    g.add_argument("--hp-supply-temp", type=float, default=None,
                   help="add a heat pump delivering at this temperature, °C (e.g. 70)")
    g.add_argument("--hp-supply-curve", type=float, nargs=4, default=None,
                   metavar=("T_OUT_COLD", "T_SUP_COLD", "T_OUT_WARM", "T_SUP_WARM"),
                   help="weather-compensated supply temperature, e.g. -5 80 15 65")
    g.add_argument("--hp-capacity", type=float, default=None,
                   help="heat-pump output limit, kW (heat delivered to the network)")
    g.add_argument("--heat-demand-mwh", type=float, default=None,
                   help="annual district-heating demand; limits used heat to demand")
    g.add_argument("--seed", type=int, default=42)
    w = p.add_argument_group("time and weather")
    w.add_argument("--year", type=int, default=2024)
    w.add_argument("--timestep", type=float, default=1.0, help="hours: 1 or 0.5")
    w.add_argument("--weather", choices=["era5", "synthetic"], default="era5")
    w.add_argument("--future-method", choices=["analogue", "normals"], default="analogue")
    w.add_argument("--warming", type=float, default=0.0, help="future-year warming offset, °C")
    o = p.add_argument_group("output")
    o.add_argument("--out", default="dcem_results", help="output folder")
    o.add_argument("--no-csv", action="store_true")
    o.add_argument("--excel", action="store_true")
    o.add_argument("--plots", action="store_true")
    o.add_argument("--vhp", action="store_true",
                   help="also write *_vhp.csv: heat available per step for a VHP optimiser")


def _params(a) -> DCParams:
    return DCParams(it_capacity_kw=a.it_capacity, pue=a.pue, base_utilization=a.utilisation,
                    dc_type=a.dc_type, variability=a.variability, idle_fraction=a.idle_fraction,
                    pue_mode=a.pue_mode,
                    cooling_tech=a.cooling_tech, recovery_fraction=a.recovery_fraction,
                    hp_supply_temp_c=a.hp_supply_temp,
                    hp_supply_curve=tuple(a.hp_supply_curve) if a.hp_supply_curve else None,
                    hp_capacity_kw=a.hp_capacity, seed=a.seed)


def _print_summary(r) -> None:
    s, m = r.summary, r.metadata
    print(f"\n{r.location.name}  ({r.location.latitude:.4f}, {r.location.longitude:.4f})")
    print(f"  {m['year']}, step {m['timestep_hours']} h, {m['rows']:,} rows | {m['weather']['description']}")
    print(f"  Energy  IT {s['it_energy_mwh']:,.0f} | cooling {s['cooling_energy_mwh']:,.0f} | "
          f"infra {s['infrastructure_energy_mwh']:,.0f} | total {s['total_energy_mwh']:,.0f} MWh")
    print(f"  PUE     annual {s['annual_pue']:.3f} (range {s['min_pue']:.3f}-{s['max_pue']:.3f}) | "
          f"peak demand {s['peak_total_kw']:,.0f} kW")
    print(f"  Heat    recoverable {s['recoverable_heat_mwh']:,.0f} MWh/yr "
          f"at ~{s['heat_source_temp_c']:.0f} °C, "
          f"peak {s['peak_recoverable_kw']:,.0f} kW")
    if "used_heat_mwh" in s:
        print(f"  Network demand {s['heat_demand_mwh']:,.0f} MWh: used {s['used_heat_mwh']:,.0f} MWh "
              f"({s['recovered_heat_used_fraction']:.0%} of recovered heat, "
              f"{s['demand_covered_fraction']:.0%} of demand)")
        print(f"          energy reuse: ERF {s['erf']:.3f}, ERE {s['ere']:.3f} "
              f"(potential ERF {s['erf_potential']:.3f})")
    if "delivered_heat_mwh" in s:
        print(f"          heat pump to {s['hp_supply_temp_c']:.0f} °C (mean): "
              f"seasonal COP {s['hp_cop']:.2f}, "
              f"{s['delivered_heat_mwh']:,.0f} MWh delivered, {s['hp_electricity_mwh']:,.0f} MWh electricity")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dcem", description="Data Centre Energy Model")
    ap.add_argument("--version", action="version", version=f"dcem {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("locations", help="list built-in locations")
    pl.add_argument("--group", choices=list(GROUP_DESCRIPTIONS))

    pr = sub.add_parser("run", help="simulate one location")
    pr.add_argument("location", nargs="?", help="built-in or any place name")
    pr.add_argument("--lat", type=float)
    pr.add_argument("--lon", type=float)
    pr.add_argument("--name", help="label when using --lat/--lon")
    _add_model_args(pr)

    pg = sub.add_parser("group", help="simulate every location in a group")
    pg.add_argument("group", choices=list(GROUP_DESCRIPTIONS))
    _add_model_args(pg)

    a = ap.parse_args(argv)
    from .api import simulate, simulate_group, summary_table

    if a.cmd == "locations":
        groups = [a.group] if a.group else list(GROUP_DESCRIPTIONS)
        for g in groups:
            print(f"\n{g}: {GROUP_DESCRIPTIONS[g]}")
            for loc in list_locations(g):
                print(f"  {loc.key:<20} {loc.name:<32} {loc.latitude:8.4f} {loc.longitude:8.4f}")
        print("\nAny other place name is geocoded; or use --lat/--lon.")
        return 0

    kw = dict(weather_source=a.weather, future_method=a.future_method, warming_c=a.warming,
              heat_demand_mwh=a.heat_demand_mwh)
    if a.cmd == "run":
        if not a.location and (a.lat is None or a.lon is None):
            ap.error("give a location name or --lat and --lon")
        loc_name = a.name if a.lat is not None else a.location
        r = simulate(loc_name, a.year, a.timestep, _params(a), lat=a.lat, lon=a.lon, **kw)
        _print_summary(r)
        paths = r.save(a.out, csv=not a.no_csv, excel=a.excel, plots=a.plots, vhp=a.vhp)
        for k, p in paths.items():
            print(f"  saved {k}: {p}")
        return 0

    if a.cmd == "group":
        results = simulate_group(a.group, a.year, a.timestep, _params(a), **kw)
        for r in results.values():
            _print_summary(r)
            r.save(a.out, csv=not a.no_csv, excel=a.excel, plots=a.plots, vhp=a.vhp)
        table = summary_table(results)
        from pathlib import Path
        Path(a.out).mkdir(parents=True, exist_ok=True)
        tpath = Path(a.out) / f"summary_{a.group.lower()}_{a.year}.csv"
        table.to_csv(tpath, index=False, float_format="%.3f")
        print(f"\nSummary table: {tpath}")
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
