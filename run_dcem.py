"""
run_dcem.py: run DCEM by editing one CONFIG block (no command line needed).

    python run_dcem.py

For scripting use the package directly (``from dcem import simulate``) or the
command line (``dcem run ...``, ``dcem group ESES ...``). See README.md.
"""

# ─────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    # Location: a built-in name (run `dcem locations`), any place name, or set
    # "lat"/"lon" for a real site. Use "group" to run a whole set at once:
    # "ESES", "SCOTLAND_CITIES", "SCOTLAND_CLIMATE". Group overrides location.
    "location": "East Lothian",
    "lat": None,
    "lon": None,
    "group": None,               # e.g. "ESES"

    "year": 2024,                # past = ERA5, current = hybrid, future = analogue year
    "timestep_hours": 0.5,       # 1 = hourly, 0.5 = half-hourly

    # Data centre
    "it_capacity_kw": 500,       # 1 MW = 1000
    "pue": 1.4,                  # PUE in free cooling (outdoor <= 12 °C) at mean load (pue_mode="reference")
    "pue_mode": "reference",     # "reference" | "annual" (input = this site's annual PUE) | "legacy"
    "base_utilization": 0.65,    # mean IT load as fraction of IT capacity
    "dc_type": "colocation",     # colocation | enterprise (both UKPN-calibrated) | cloud | ai_training | hpc
    "cooling_tech": "air",       # air (~25 °C heat) | liquid (~45 °C) | immersion (~50 °C)
    "recovery_fraction": 0.40,   # share of waste heat captured for reuse
    "hp_supply_temp_c": None,    # e.g. 70 to add a heat pump to network temperature
    "hp_supply_curve": None,     # weather-compensated, e.g. (-5, 80, 15, 65): 80 °C at -5 °C, 65 °C at 15 °C
    "heat_demand_mwh": None,     # annual network demand; limits used heat to demand

    # Output
    "output_dir": "dcem_results",
    "csv": True,
    "excel": True,
    "plots": True,
}
# ─────────────────────────────────────────────────────────────────────────────

from dcem import DCParams, simulate, simulate_group, summary_table  # noqa: E402
from dcem.cli import _print_summary  # noqa: E402


def main(cfg):
    params = DCParams(
        it_capacity_kw=cfg["it_capacity_kw"], pue=cfg["pue"], pue_mode=cfg["pue_mode"],
        base_utilization=cfg["base_utilization"], dc_type=cfg["dc_type"],
        cooling_tech=cfg["cooling_tech"], recovery_fraction=cfg["recovery_fraction"],
        hp_supply_temp_c=cfg["hp_supply_temp_c"], hp_supply_curve=cfg["hp_supply_curve"],
    )
    out = dict(csv=cfg["csv"], excel=cfg["excel"], plots=cfg["plots"])
    if cfg.get("group"):
        results = simulate_group(cfg["group"], cfg["year"], cfg["timestep_hours"], params,
                                 heat_demand_mwh=cfg["heat_demand_mwh"])
        for r in results.values():
            _print_summary(r)
            r.save(cfg["output_dir"], **out)
        table = summary_table(results)
        print("\n", table.round(3).to_string(index=False))
        return results
    r = simulate(cfg["location"], cfg["year"], cfg["timestep_hours"], params,
                 lat=cfg["lat"], lon=cfg["lon"], heat_demand_mwh=cfg["heat_demand_mwh"])
    _print_summary(r)
    for k, p in r.save(cfg["output_dir"], **out).items():
        print(f"  saved {k}: {p}")
    return r


if __name__ == "__main__":
    main(CONFIG)
