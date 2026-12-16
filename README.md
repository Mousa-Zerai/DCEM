# DCEM: Data Centre Energy Model

An open-source, **semi-empirical** Python tool that generates hourly or half-hourly profiles of
data centre **electricity demand, cooling, PUE, waste heat and recoverable heat**, driven by
real **ERA5 weather** for any location. It combines an energy-balance structure (IT, cooling,
infrastructure, PUE, heat) with an IT load profile and cooling response **calibrated to metered
data from 82 UK data centres** and tested on sites and a year not used for calibration. It
needs no operational data from your site, so researchers can add a realistic data centre,
existing or planned, to energy-system, grid, district-heating and Virtual Heat Plant (VHP) models.

Developed at the University of Edinburgh, first for Virtual Heat Plant research and then within the
project *A City-Region Approach to Energy Transition and Economic Growth*, for East Lothian Council
and the Edinburgh and South East Scotland (ESES) City Region partners.

![Example: East Lothian, 2024](docs/example_east_lothian_2024.png)

## What it does

- **Any location**: built-in Scottish locations (below), any place name worldwide
  (geocoded), or exact site coordinates.
- **Real weather**: ERA5 reanalysis via Open-Meteo (no API key), in UTC, cached locally.
  Past years use observed weather; the current year is completed with climatology; future
  years use a re-dated real year with an optional warming offset.
- **Hourly or half-hourly** (GB settlement periods), full calendar years incl. leap years.
- **Electricity**: IT load with daily, weekly and stochastic variation calibrated to UK metered
  data (UKPN, 82 data centres) for colocation and enterprise sites,
  cooling with a free-cooling threshold, fixed infrastructure, instantaneous and annual PUE.
- **Heat**: waste heat, recoverable heat and its temperature, optional heat-pump upgrade to
  district-heating temperature with its electricity use, and a **district-heating demand limit**
  (your demand series, or a built-in degree-hour generator) so only heat the network can take
  is counted as used.
- **Energy-reuse KPIs**: ERF (ISO/IEC 30134-6, as reported under the EU Energy Efficiency
  Directive) and ERE, from the heat the network actually takes.
- **VHP hand-off**: `r.vhp_table()` / `--vhp` gives the heat the site *can* supply each step
  (at source and at network temperature, with the heat-pump COP), ready for an optimiser.
- **Ensembles**: `simulate_ensemble()` runs many load-noise realisations (and optionally the
  low/median/high site spread) on the same weather and returns P10/P50/P90 bands.
- **Your own data**: pass a measured IT power series (`it_kw=`) instead of the synthetic profile.
- **Outputs**: CSV, Excel, JSON metadata, figures; summary tables across many locations.

## Examples

Notebooks in [`examples/`](examples/):

1. [Half-hourly UK site](examples/01_half_hourly_uk_site.ipynb): one site and the whole ESES region.
2. [Heat pump, heat demand and the VHP hand-off](examples/02_heat_pump_and_vhp_handoff.ipynb):
   weather-compensated heat pump, demand-limited heat use, CSV for a VHP optimiser.
3. [Bring your own IT data](examples/03_bring_your_own_it_data.ipynb): measured IT power in,
   cooling, PUE and heat out.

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
dcem run "Edinburgh" --dc-type enterprise --year 2024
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

# district-heating demand limit: 10 MW IT site, 40 GWh/yr network, heat pump to 70 °C
r = simulate("East Lothian", 2024, 1.0, it_capacity_kw=10_000, hp_supply_temp_c=70,
             heat_demand_mwh=40_000)
r.summary["recovered_heat_used_fraction"], r.summary["erf"]

# heat the site can supply each hour, for a VHP / heat-network optimiser
vhp = r.vhp_table()                     # or r.save("results", vhp=True)

# 50 noise realisations plus the spread between real sites: P10/P50/P90 bands
from dcem import simulate_ensemble
e = simulate_ensemble("East Lothian", 2024, 0.5, n=50, spread=True, it_capacity_kw=10_000)
e.bands["total_load_kw"][0.9]          # P90 half-hourly demand
e.summary_quantiles().loc["peak_total_kw"]
```

**Edit-and-run script**: open `run_dcem.py`, edit the CONFIG block, run
`python run_dcem.py`.

## Model

At each time step (UTC):

1. **IT utilisation**
   `u(t) = u0 · D(day) · (1 + S(h)) + x(t) + e(t)`, clipped to `[u_min, u_max]`, where
   `h` is local mean solar time, `S(h) = a1 cos ωh + b1 sin ωh + a2 cos 2ωh + b2 sin 2ωh`
   (ω = 2π/24), `D` the Monday–Sunday multipliers, `x` an AR(1) drift and `e` white noise.
2. **IT power** `P_IT = C·(idle + (1 − idle)·u)` (default `idle = 0`).
3. **Cooling** `P_cool = k·P_IT·f(T)` with a free-cooling threshold:
   `f(T) = 1 + s·max(T − T_b, 0)`, `T_b = 12 °C`, `s = 0.027 /°C`. Weather is taken at the middle
   of each step (rows are means over the step).
4. **Infrastructure** constant, `P_inf = 0.2·(PUE − 1)·mean(P_IT)`: a fixed power sized as a share
   of the overhead at mean load, so cooling keeps responding at low utilisation.
5. **PUE** `PUE(t) = (P_IT + P_cool + P_inf)/P_IT`; `k` is set by `pue_mode`:
   - `reference` (default): the PUE you enter holds in free cooling (T ≤ 12 °C) at mean load;
     warmer climates have a higher annual PUE;
   - `annual`: the annual energy-weighted PUE equals the input (when a site's measured PUE
     is known);
   - `legacy`: the original equations.
6. **Waste heat** `Q_w = P_IT + 0.10·P_cool` (all IT electricity ends as heat; 10 % of cooling
   electricity is fans and pumps inside the captured loop); **recoverable** `Q_r = 0.40·Q_w`, available
   at ~25 °C (air), ~45 °C (liquid) or ~50 °C (immersion). The 0.10 and 0.40 are design
   assumptions (ranges 0–0.3 and 0.3–0.9): set them per site.
7. **Heat pump (optional)** `COP = η·T_sup/(T_sup − T_src)` (K, η = 0.5),
   `P_hp = Q_r/(COP − 1)`, delivered heat `Q_r + P_hp`, capped by `hp_capacity_kw`. The supply
   temperature is fixed (`hp_supply_temp_c`) or weather-compensated (`hp_supply_curve`), so the
   COP varies with outdoor temperature.
8. **District-heating demand (optional)** used heat = min(available, demand) in every step;
   `source_heat_used_kw` is the data-centre heat this takes, and gives the ERF.

Every parameter, its default, the range used in the sensitivity analysis and the evidence
behind it is listed in [`docs/assumptions.md`](docs/assumptions.md).

The daily shape, weekly profile, noise and cooling response of the `colocation` and
`enterprise` presets are calibrated to UK Power Networks metered data (2024) and tested on
2025 (see Validation). `variability="low"` / `"high"` gives the 25th / 75th percentile UKPN
site instead of the median, to show the spread between real sites.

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
| `hp_supply_temp_c`, `hp_cop`, `hp_electricity_kw`, `delivered_heat_kw`, `total_load_with_hp_kw` | °C, –, kW | only with a heat pump |
| `heat_demand_kw`, `used_heat_kw`, `source_heat_used_kw`, `unmet_demand_kw`, `surplus_heat_kw` | kW | only with a heat demand; `used_heat_kw` is at network temperature and includes heat-pump electricity, `source_heat_used_kw` is the data-centre heat taken |

Annual summary (`r.summary`) adds energy totals, annual and min/max PUE, peak demand, heat
totals, and the energy-reuse KPIs `erf`, `ere` (with a heat demand) and `erf_potential`.

Multiply kW by the step length (h) for kWh.

## Validation

See [`validation/`](validation/README.md).

- **Weather input**: ERA5 vs 8 Met Office stations in Scotland (2015–2024), monthly mean
  bias +0.43 °C, RMSE 0.78 °C, r = 0.988.
- **Electricity demand**: UK Power Networks metered data from 82 data centres (83 in the 2025 test year). Calibrated
  on 2024, tested on 2025: whole-site daily profile within 0.34 % RMSE (colocation) and
  0.71 % (enterprise); day-of-week r = 0.90–0.96; seasonal r = 0.86–0.93; short-term
  variability within 8–21 %.
- **Transfer to unseen sites** (30 random 50/50 site splits): colocation sites not used for
  calibration, in a later year, 0.34 % RMSE (10–90 %: 0.22–0.49 %). The enterprise preset (16
  sites) transfers less well: 0.82 % (0.59–2.06 %); use `variability="low"` / `"high"` to show
  the range.
- **Sensitivity analysis** (Latin hypercube with rank regression, and Sobol indices): electricity
  and PUE are driven by the user's PUE and utilisation; recoverable heat by utilisation and the
  heat recovery fraction (an assumption); the share of heat actually used by the size of the heat
  network relative to the source; the heat pump by its efficiency and source temperature.
- **Heat use**: against published schemes. Espoo: 82 % of recovered heat used (published
  ~75 %); Stockholm: all heat used in 7 months (published: 8 coldest months).
- **Cooling and energy balance**: ESIF data centre at the US National Laboratory of the Rockies (formerly NREL): sub-meters close the overhead to 0.1 %; weak free-cooling threshold at 11.0 °C wet-bulb; annual overhead in an unseen year comparable to a persistence baseline. See validation/README.md.

## Scope and limitations

DCEM is **semi-empirical**: an energy-balance structure (IT → cooling → infrastructure → heat)
whose load shape, variability and cooling-temperature response are calibrated to whole-site
metered data. What that does and does not cover:

- Validated: the *shape* of whole-site demand (daily, weekly, seasonal, temperature response,
  variability) for UK colocation and enterprise sites, on sites and a year not used for
  calibration. Not validated: the absolute level (set by your PUE and utilisation inputs), the
  IT/cooling split at air-cooled sites, and other countries' operating patterns. One sub-metered,
  liquid-cooled HPC site (ESIF, National Laboratory of the Rockies) closes DCEM's energy balance and gives measured heat reuse,
  but its overhead barely follows weather, so it does not test the cooling response.
- The heat-side parameters (`recovery_fraction`, `cooling_heat_fraction`, source temperature) are
  design assumptions; set them from the site where possible.
- The `cloud`, `ai_training` and `hpc` presets are literature-based and not validated.
  Large AI-training sites can swing by tens of per cent within seconds to minutes; DCEM's
  half-hourly means do not represent that.
- The district-heating demand generator is for screening; pass a real demand series for
  network studies.

## Tests

```bash
pytest                    # all tests (downloads a little ERA5 data)
pytest -m "not network"   # offline only
```

## Citing DCEM

Please cite the software using [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository"
button). A Zenodo DOI will be added with the first archived release.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Bug reports and validation data are welcome.

## Repository layout

| Folder | Contents |
|---|---|
| `dcem/` | the package |
| `tests/` | unit tests (`pytest -m "not network"` runs offline) |
| `validation/` | validation scripts, results and data sources |
| `examples/` | notebooks |
| `legacy/` | the original 2025 scripts, kept for reference only: **not maintained or supported** |

## Data and licences

Weather: ERA5 (Hersbach et al., 2020) via [Open-Meteo](https://open-meteo.com) (CC BY 4.0).
Code: MIT licence, see `LICENSE`.

## Authors

Mousa Zerai (lead developer), University of Edinburgh; with Mustafa F. Abdelwahed (University of
St Andrews), Kaixuan Wang (University of St Andrews and University of Oxford), Anas Algarei,
Desen Kirli and Andrew Lyden (University of Edinburgh).

## Acknowledgements and funding

DCEM is part of the project *A City-Region Approach to Energy Transition and Economic Growth*,
led by the University of Edinburgh for East Lothian Council and the ESES City Region partners.
Validation data: UK Power Networks, National Laboratory of the Rockies, Met Office.
Weather: ECMWF ERA5 via Open-Meteo.
