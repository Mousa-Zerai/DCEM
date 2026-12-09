# DCEM: Data Centre Energy Model

An open-source, physics-based Python tool that generates hourly or half-hourly profiles of
data centre **electricity demand, cooling, PUE, waste heat and recoverable heat**, driven by
real **ERA5 weather** for any location. It needs no operational data, so researchers can
add a realistic data centre, existing or planned, to energy-system, grid, district-heating
and Virtual Heat Plant (VHP) models.

Developed as part of Virtual Heat Plant research at the University of Edinburgh.

![Example: East Lothian, 2024](docs/example_east_lothian_2024.png)

## What it does

- **Any location**: built-in Scottish locations (below), any place name worldwide
  (geocoded), or exact site coordinates.
- **Real weather**: ERA5 reanalysis via Open-Meteo (no API key), in UTC, cached locally.
  Past years use observed weather; the current year is completed with climatology; future
  years use a re-dated real year with an optional warming offset.
- **Hourly or half-hourly** (GB settlement periods), full calendar years incl. leap years.
- **Electricity**: IT load with daily, weekly and stochastic variation (workload presets),
  temperature-dependent cooling, fixed infrastructure, instantaneous and annual PUE.
- **Heat**: waste heat, recoverable heat and its temperature, optional heat-pump upgrade to
  district-heating temperature with its electricity use.
- **Outputs**: CSV, Excel, JSON metadata, figures; summary tables across many locations.

## Built-in locations

| Group | Locations |
|---|---|
| `ESES`: Edinburgh and South East Scotland City Region | City of Edinburgh, East Lothian (Haddington), Fife (Glenrothes), Midlothian (Dalkeith), Scottish Borders (Galashiels), West Lothian (Livingston) |
| `ESES_SITES` | Cockenzie (East Lothian) |
| `SCOTLAND_CITIES` | Edinburgh, Glasgow, Aberdeen, Dundee, Inverness, Stirling |
| `SCOTLAND_CLIMATE` | Edinburgh (east central belt), Glasgow (west central belt), Aberdeen (north east), Dumfries (south west), Aviemore (inland Highlands), Stornoway (Western Isles) |

Run `dcem locations` to list them with coordinates.

## Installation

Python 3.10 or newer, on macOS, Windows or Linux.

```bash
git clone https://github.com/Mousa-Zerai/DCEM.git
cd DCEM
pip install -e .            # or: pip install -e ".[dev]" for tests and Excel output
```

With conda:

```bash
conda create -n dcem-env python=3.12 -y
conda activate dcem-env
pip install -e ".[dev]"
```

## Quick start

**Command line**

```bash
dcem run "East Lothian" --year 2024 --timestep 0.5 --it-capacity 500 --pue 1.4 --plots --excel
dcem run --lat 55.969 --lon -2.965 --name "Cockenzie" --year 2024 --hp-supply-temp 70
dcem run "Stockholm" --year 2023
dcem group ESES --year 2024 --timestep 0.5 --out results/eses
```

**Python**

```python
from dcem import simulate, simulate_group, summary_table

r = simulate("East Lothian", year=2024, timestep_hours=0.5,
             it_capacity_kw=10_000, pue=1.3, hp_supply_temp_c=70)
r.summary["annual_pue"], r.summary["recoverable_heat_mwh"]
r.profile.head()                       # time series (pandas DataFrame)
r.save("results", csv=True, excel=True, plots=True)

table = summary_table(simulate_group("ESES", 2024, 0.5))
```

**Edit-and-run script**: open `run_dcem.py`, edit the CONFIG block, run
`python run_dcem.py`.

## Model

At each time step (UTC):

1. **IT utilisation**
   `u(t) = u0·(1 − w·weekend) + A·cos(2π(h − h_peak)/24) + ε(t)`, clipped to `[u_min, u_max]`,
   where `h` is local solar time, `w` the weekend reduction, `ε` an AR(1) process.
2. **IT power** `P_IT = C·(idle + (1 − idle)·u)` (default `idle = 0`).
3. **Cooling** `P_cool = k·P_IT·f(T)`, `f(T) = clip(1 + 0.02(T − 15), 0.7, 1.5)`.
4. **Infrastructure** constant, `P_inf = s·(PUE − 1)·C`.
5. **PUE** `PUE(t) = (P_IT + P_cool + P_inf)/P_IT`; `k` is set by `pue_mode`:
   - `reference` (default): the PUE you enter holds at 15 °C and mean load; climate moves
     the annual value, so locations can be compared;
   - `annual`: the annual energy-weighted PUE equals the input (when a site's measured PUE
     is known);
   - `legacy`: the original equations.
6. **Waste heat** `Q_w = 0.98·P_IT + 0.10·P_cool`; **recoverable** `Q_r = 0.40·Q_w`, available
   at ~30 °C (air), ~45 °C (liquid) or ~50 °C (immersion).
7. **Heat pump (optional)** `COP = η·T_sup/(T_sup − T_src)` (K, η = 0.5),
   `P_hp = Q_r/(COP − 1)`, delivered heat `Q_r + P_hp`.

All parameters are in `dcem.DCParams`; workload presets in `dcem.DC_TYPES`.

## Output columns

| Column | Unit | Meaning |
|---|---|---|
| `datetime` | UTC | start of step; values are means over the step |
| `utilisation` | 0–1 | IT utilisation |
| `it_load_kw`, `cooling_load_kw`, `infrastructure_kw`, `total_load_kw` | kW | electricity |
| `outdoor_temp_c`, `relative_humidity_pct` | °C, % | ERA5 weather |
| `waste_heat_kw`, `recoverable_heat_kw` | kW | heat |
| `actual_pue` | – | instantaneous PUE |
| `hp_cop`, `hp_electricity_kw`, `delivered_heat_kw`, `total_load_with_hp_kw` | –, kW | only with a heat pump |

Multiply kW by the step length (h) for kWh.

## Validation

See [`validation/`](validation/README.md). ERA5 temperature against 8 Met Office stations
in Scotland (2015–2024): monthly mean bias +0.43 °C, RMSE 0.78 °C, r = 0.988. Demand
shape is validated against UK Power Networks data-centre profiles; cooling and heat against
the NREL ESIF data centre (in progress).

## Tests

```bash
pytest                    # all tests (downloads a little ERA5 data)
pytest -m "not network"   # offline only
```

## Data and licences

Weather: ERA5 (Hersbach et al., 2020) via [Open-Meteo](https://open-meteo.com) (CC BY 4.0).
Code: MIT licence, see `LICENSE`.

## Author

Mousa Zerai, University of Edinburgh
