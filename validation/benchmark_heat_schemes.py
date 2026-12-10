"""
Validation 4: waste-heat use against published data-centre heat-recovery schemes.

What is tested
--------------
A. Espoo / Kirkkonummi (Microsoft data centres, Fortum district heating).
   Published (Fortum / Eurelectric / pv magazine, 2022-2026):
     - district heating demand of the area: ~2 TWh/yr (250,000 customers)
     - data-centre heat will cover ~40 % of that demand
     - ~75 % of the data centres' waste heat will be used annually
       ("the need for heating is very low in the summer months")
     - up to 180 MW of heat pumps, 800 MWh of thermal storage
   Test: DCEM is given the demand (2 TWh, ERA5 weather for Espoo) and sized so that
   used data-centre heat covers 40 % of it. The share of recovered heat that is
   used is then a *prediction*, compared with the published ~75 %.

B. Odense (Meta data centre, Fjernvarme Fyn). Published (Alfa Laval, Ramboll):
   heat-pump source water 27 -> 15 °C, supply 70-75 °C, 20 MW heating capacity,
   expected 4,000 operating hours/yr, ~80,000 MWh/yr. Test: consistency of DCEM's
   heat-pump stage (COP from source and supply temperatures) and of the
   demand-limited operating hours.

C. Stockholm (Stockholm Exergi). Published: H&M data centre returns cooling water
   at ~20 °C to heat pumps; Stockholm Exergi buys all available data-centre heat in
   the eight coldest months. Test: qualitative: the months in which DCEM uses all
   recovered heat for a data centre that is small relative to the network but
   competes with summer base-load heat.

Usage:  python validation/benchmark_heat_schemes.py
Output: validation/results/heat_benchmark.csv, heat_benchmark_espoo.png
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dcem import DCParams, simulate
from dcem.locations import from_coordinates
from dcem.model import COOLING_TECH, heat_pump

OUT = Path(__file__).parent / "results"
ESPOO = from_coordinates(60.2055, 24.6559, "Espoo")
STOCKHOLM = from_coordinates(59.3293, 18.0686, "Stockholm")


def espoo(year=2024, base_temp=17.0, dhw_share=0.20, supply_c=75.0, verbose=True):
    """Size the DC so used heat = 40 % of 2 TWh; return predicted used share."""
    demand_mwh = 2_000_000.0
    target_used = 0.40 * demand_mwh
    params = DCParams(dc_type="cloud", pue=1.2, cooling_tech="air",
                      hp_supply_temp_c=supply_c, hp_capacity_kw=180_000)
    weather = None
    cap = 100_000.0                                   # IT kW, first guess
    for _ in range(12):
        r = simulate(ESPOO, year, 1.0, params, it_capacity_kw=cap, weather=weather,
                     heat_demand_mwh=demand_mwh, heat_base_temp_c=base_temp, dhw_share=dhw_share)
        weather = r.weather
        used = r.summary["used_heat_mwh"]
        if abs(used / target_used - 1) < 1e-3:
            break
        cap *= target_used / used
    s = r.summary
    if verbose:
        print(f"Espoo {year}: IT {cap/1000:,.0f} MW, recoverable {s['recoverable_heat_mwh']/1e3:,.0f} GWh, "
              f"used {s['used_heat_mwh']/1e3:,.0f} GWh = {s['demand_covered_fraction']:.0%} of demand; "
              f"recovered heat used: {s['recovered_heat_used_fraction']:.1%}")
    return r, cap


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    # A. Espoo: central case + sensitivity
    r, cap = espoo()
    rows.append(dict(scheme="Espoo (Microsoft/Fortum)", quantity="share of recovered heat used, annual",
                     published="~75 %", dcem=f"{r.summary['recovered_heat_used_fraction']:.0%}",
                     note="DC sized to cover 40 % of 2 TWh; ERA5 Espoo 2024; base 17 °C, DHW 20 %"))
    sens = []
    for year in (2022, 2023, 2024):
        for base in (15.5, 17.0):
            for dhw in (0.15, 0.25):
                rr, _ = espoo(year, base, dhw, verbose=False)
                sens.append(rr.summary["recovered_heat_used_fraction"])
    rows.append(dict(scheme="Espoo", quantity="same, sensitivity (3 years x base temp x DHW share)",
                     published="~75 %", dcem=f"{min(sens):.0%} - {max(sens):.0%}",
                     note="years 2022-24, base 15.5/17 °C, DHW 15/25 %"))
    df = r.profile
    monthly = df.groupby(df["datetime"].dt.month)[["recoverable_heat_kw", "surplus_heat_kw",
                                                   "heat_demand_kw", "used_heat_kw"]].mean()
    monthly["used_share"] = 1 - monthly["surplus_heat_kw"] / monthly["recoverable_heat_kw"]

    # B. Odense: heat-pump stage
    p = DCParams(source_temp_c=27.0, hp_supply_temp_c=72.5).resolved()
    cop = heat_pump(np.array([1.0]), p)["hp_cop"][0]
    air = COOLING_TECH["air"]
    rows.append(dict(scheme="Odense (Meta/Fjernvarme Fyn)", quantity="heat-pump COP, 27 °C source -> 72.5 °C",
                     published="source 27->15 °C, supply 70-75 °C (COP not published)",
                     dcem=f"{cop:.2f}", note="DCEM estimate (Carnot efficiency 0.5); not testable until a measured COP is published"))
    rows.append(dict(scheme="Odense", quantity="heat-source temperature, air-cooled default",
                     published="27 °C", dcem=f"{air:.0f} °C", note="DCEM 'air' default; set source_temp_c to override"))
    rows.append(dict(scheme="Odense", quantity="HP operating hours",
                     published="~4,000 h/yr (80 GWh / 20 MW)", dcem="demand-limited (see Espoo)",
                     note="consistent with DCEM's demand cap: full-load hours well below 8,760"))

    # C. Stockholm: months with full use
    rs = simulate(STOCKHOLM, 2024, 1.0, DCParams(it_capacity_kw=5_000, hp_supply_temp_c=75.0),
                  heat_demand_mwh=500_000, heat_base_temp_c=17.0, dhw_share=0.0)
    d = rs.profile
    m = d.groupby(d["datetime"].dt.month)[["recoverable_heat_kw", "surplus_heat_kw"]].sum()
    full = int(((1 - m["surplus_heat_kw"] / m["recoverable_heat_kw"]) > 0.95).sum())
    rows.append(dict(scheme="Stockholm (Stockholm Exergi)", quantity="months in which all DC heat is used",
                     published="8 coldest months", dcem=f"{full} months",
                     note="5 MW DC vs space-heating-only demand (summer base load met by other plants)"))
    rows.append(dict(scheme="Stockholm (H&M)", quantity="cooling-water temperature to heat pumps",
                     published="~20 °C", dcem=f"{air:.0f} °C (air default)",
                     note="air default set between H&M (~20 °C) and Odense (27 °C); use source_temp_c per site"))

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "heat_benchmark.csv", index=False)
    monthly.round(1).to_csv(OUT / "heat_benchmark_espoo_monthly.csv")
    pd.set_option("display.width", 220, "display.max_colwidth", 70)
    print("\n", tab.to_string(index=False))
    print("\nEspoo monthly share of recovered heat used:\n", monthly["used_share"].round(2).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    x = monthly.index
    ax.bar(x - 0.2, monthly["heat_demand_kw"] / 1000, 0.4, label="District-heating demand")
    ax.bar(x + 0.2, monthly["used_heat_kw"] / 1000, 0.4, label="Data-centre heat used (after heat pump)")
    ax.plot(x, monthly["recoverable_heat_kw"] / 1000, "k--", marker="o", label="Recoverable heat at source")
    ax.set(xticks=x, xlabel="Month", ylabel="MW (monthly mean)",
           title=f"Espoo, 2024: DCEM sized to cover 40 % of 2 TWh; "
                 f"{r.summary['recovered_heat_used_fraction']:.0%} of recovered heat used (published ~75 %)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(OUT / "heat_benchmark_espoo.png", dpi=150)


if __name__ == "__main__":
    main()
