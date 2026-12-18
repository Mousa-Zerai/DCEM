# Changelog

## 0.3.0

### From review (December 2026)
- **Energy-reuse KPIs**: `summary["erf"]` (ISO/IEC 30134-6, as reported under the EU EED) and
  `summary["ere"]` with a heat demand, `erf_potential` always. New column
  `source_heat_used_kw` (data-centre heat taken by the network); `used_heat_kw` is unchanged
  (heat at network temperature, including heat-pump electricity).
- **VHP hand-off**: `Result.vhp_table()`, `Result.save(vhp=True)` and CLI `--vhp` write the heat
  the site *can* supply per step (source and supply side, COP), not heat already dispatched.
- **Ensembles**: `simulate_ensemble(n=..., spread=...)` returns P10/P50/P90 bands and per-member
  annual summaries on shared weather.
- **Heat-pump capacity** now caps delivered heat with or without a heat demand (was ignored
  without one, with a warning); CLI `--hp-capacity`.
- **Fixed**: white noise is defined on half-hour means and now scales with √(0.5/Δt), so hourly
  runs no longer carry half-hourly noise (√2 too much). Half-hourly results are unchanged.
- More input checks (`hp_supply_curve` order and length, heat fractions, heat-pump efficiency
  and capacity, `u_min`/`u_max`).
- Validation: flat-profile and persistence baselines, skill score and per-site RMSE in
  `validate_demand_ukpn.py` and `crossval_sites_ukpn.py`.
- Sensitivity analysis: wider, sourced ranges; network demand as an input; Sobol indices
  (`--method sobol`, SALib); convergence check; heat-use figure; `--synthetic` smoke test.
- `docs/assumptions.md`: every parameter with default, range, status and evidence.
- README: scope and limitations section. 101 offline tests, coverage 96 %.
- Validation rerun with these changes (see `validation/README.md`): on unseen sites in an unseen
  year DCEM beats a persistence baseline (co-located 0.34 % vs 0.42 % daily RMSE; monthly r 0.93
  vs 0.89), and its error for one site (0.89 %) is at the site-to-site floor (0.92 %). Sobol and
  rank regression agree: heat use is driven mainly by network size, ERF by the recovery fraction.
  Calibrated model labelled "DCEM calibrated" (was "v0.1 calibrated").
- ESIF validation on the published NREL/NLR data (2017–2022 and 2024–25): loader adapted to the
  real file format (outdoor_* columns, `ere`, UTC, 1970 rows). Sub-meters close the energy balance;
  overhead energy in an unseen year +11.7 % (2019) and −1.2 % (2025) vs persistence +5.2 % and
  +8.6 % (one year each); a weak wet-bulb hinge (11 °C, 5–95 % 10–13.5 °C) explains 7 % of the
  hourly overhead in 2017–22 and none is identifiable in 2024–25; measured heat reuse 2–13 % of IT
  energy (mean 5.8 %) with no consistent seasonal pattern; none recorded after 2023 (to be
  confirmed with the data authors).
- ESIF after review: hinge vs straight line and block-bootstrap intervals; driver and hinge fitted on
  the fit year only (no test-year leakage); persistence baseline; reuse per month within each year.
- `vhp_table()` with a heat demand returned the heat dispatched, not the heat available: fixed.
- `vhp_table()` now respects the heat exchanger capacity limit for direct heat use.
- Sobol rerun with N = 1,024 (15,360 runs): intervals at most ±0.07 (from ±0.13), same ranking.
- Example notebooks saved with their outputs.

### Validation
- Transfer to unseen sites: 30 random 50/50 splits of the UKPN sites. Co-located: 0.34 %
  daily-profile RMSE on unseen sites in an unseen year (10–90 %: 0.22–0.49 %); enterprise
  0.82 % (0.59–2.06 %), weakly constrained (`validation/crossval_sites_ukpn.py`).
- Global sensitivity analysis, 1,000-run Latin hypercube over 12 inputs
  (`validation/sensitivity_analysis.py`): heat outputs are dominated by the heat recovery
  fraction; electricity and PUE by the user's PUE and utilisation.

### New
- `DCParams(variability="low" | "median" | "high")` and CLI `--variability`: the 25th / 75th
  percentile UKPN site of the type (noise and daily amplitude), to show the spread between sites.
- `calibrate_spread()` in `validation/validate_demand_ukpn.py` reproduces those presets.

### Changed
- Described as semi-empirical (energy-balance structure with load profile and cooling response
  calibrated to metered data) rather than physics-based.

## 0.2.0

Changes from an independent code review (December 2026).

### Fixed
- **Cooling no longer switches off at low utilisation.** Infrastructure power is now sized as
  a share of the PUE overhead at mean IT load, not of full capacity. Before, at ≤ 20 %
  utilisation (typical of UK sites) the cooling coefficient fell to zero. Cooling slope
  recalibrated on UKPN 2024: 0.027 /°C (was 0.030); test-year results unchanged in substance.
- **Weather at the middle of each step.** Rows are means over [t, t + step); temperature is now
  interpolated to t + step/2 (was the value at t).

### New
- Weather-compensated heat-pump supply temperature (`hp_supply_curve`, CLI
  `--hp-supply-curve`): COP varies with outdoor temperature; summary reports the seasonal COP.
- CLI `--heat-demand-mwh`; `run_dcem.py` gains `hp_supply_curve` and `heat_demand_mwh`.
- `simulate_group(..., vary_seed=True)` gives each location its own load noise.
- Example notebooks, CITATION.cff, CONTRIBUTING.md, issue templates, pre-commit and ruff.

### Changed
- `it_heat_fraction` 0.98 → 1.0 (all IT electricity ends as heat); heat constants documented
  as assumptions with ranges.
- Air-cooled heat-source default 30 → 25 °C (H&M Stockholm ~20 °C, Meta Odense 27 °C).
- Tests: offline weather tests with faked downloads (coverage 76 % → 95 %); network tests
  skip immediately when Open-Meteo is unreachable; CI adds a lint job and uses
  actions/checkout@v6 and actions/setup-python@v6 (Node 24).

## 0.1.0 (in development)

Restructured from the single script `DC_energy_modelling_v2.py` (now in `legacy/`)
into the installable `dcem` package.

### New
- `dcem` package with Python API (`simulate`, `simulate_group`), command line (`dcem`),
  and `run_dcem.py` for CONFIG-style use.
- Built-in Scottish locations: ESES City Region (City of Edinburgh, East Lothian, Fife,
  Midlothian, Scottish Borders, West Lothian) plus the Cockenzie case-study site; six main
  cities; six climate-zone points. Any other place is geocoded; coordinates accepted.
- Workload presets (`dc_type`): enterprise, colocation, cloud, ai_training, hpc.
- Optional server idle power (`idle_fraction`).
- Optional heat-pump stage (`hp_supply_temp_c`): COP from source and supply temperature,
  heat-pump electricity and delivered heat.
- Heat source temperature by cooling technology (air / liquid / immersion).
- JSON metadata file with every output (version, parameters, weather source).
- Unit tests and CI on macOS, Windows and Linux.
- Validation folder; ERA5 checked against 8 Met Office stations in Scotland.

### Heat use and own data
- District-heating demand limit (`heat_demand=` series or `heat_demand_mwh=` generator):
  used, unmet and surplus heat; the heat pump runs only for used heat; optional
  `hp_capacity_kw`. Benchmarked: Espoo 82 % of recovered heat used vs ~75 % published.
- `it_kw=`: run with a measured IT power series.
- ESIF validation script (cooling vs dry/wet-bulb, split, driven prediction, heat reuse),
  tested on stand-in data.

### Calibrated against UKPN (96 sites), tested out of sample
- Two-harmonic daily shape and Monday–Sunday profile; AR(1) + white noise; free-cooling
  threshold in the cooling response (flat below 12 °C, +2.7 %/°C of cooling power above; 3.0 %/°C before the 0.2.0 fix).
  Calibrated on 2024, tested on 2025: daily-profile RMSE 6.1 % → 0.34 % (co-located) and
  5.8 % → 0.71 % (enterprise) versus the April 2025 model; see `validation/README.md`.
- Default workload type is now `colocation` (78 of 96 UKPN sites).
- Reference PUE is defined in free-cooling conditions (outdoor T ≤ 12 °C).

### Changed
- **PUE**: three modes. `reference` (default): input PUE applies in free cooling (≤ 12 °C) at mean load,
  climate moves the annual PUE. `annual`: annual energy-weighted PUE equals the input.
  `legacy`: original equations. Previously the output PUE did not match the input.
- **Seasonal IT term removed** (default). UKPN data are whole-site meter readings, so their
  winter/summer difference is not evidence of seasonal IT demand; the cooling physics
  already makes total load seasonal.
- **Weekly cycle** uses the real day of the week. The old 168-h sine placed the lowest
  load on Friday morning in 2024.
- **Daily cycle** set by `peak_hour` (default 14:00 local solar time) instead of a phase
  constant whose comments disagreed with the code.
- **Noise**: AR(1) process (standard deviation + correlation time) instead of white noise.
- **Weather in UTC** (was local time with daylight-saving shifts), ERA5 model fixed for
  citation, cached on disk.
- **Time grid**: full calendar year, correct for leap years; half-hourly runs no longer drop
  the last step (17,567 → 17,568 rows in 2024).
- **Future years**: analogue year (a real ERA5 year re-dated) instead of independent
  Gaussian noise per hour, which gave unrealistic hour-to-hour jumps; optional warming offset.
- Separate random generators for load and weather.

### Removed
- Unused `cooling_fraction`; hard-coded output paths.
