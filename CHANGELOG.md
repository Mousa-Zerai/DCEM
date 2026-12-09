# Changelog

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
  threshold in the cooling response (flat below 12 °C, +3 %/°C of cooling power above).
  Calibrated on 2024, tested on 2025: daily-profile RMSE 6.1 % → 0.34 % (co-located) and
  5.8 % → 0.71 % (enterprise) versus the April 2025 model; see `validation/README.md`.
- Default workload type is now `colocation` (78 of 96 UKPN sites).
- Reference PUE is defined in free-cooling conditions (outdoor T ≤ 12 °C).

### Changed
- **PUE**: three modes. `reference` (default): input PUE applies at 15 °C and mean load,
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
