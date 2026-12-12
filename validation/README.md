# Validation

Each script is self-contained and writes to `validation/results/`.
Run from the repository root with the package installed (`pip install -e .`).

| # | What is tested | Data | Script | Status |
|---|---|---|---|---|
| 1 | ERA5 temperature (the weather input) | Met Office historic station data, 8 Scottish stations, 2015–2024 (public) | `validate_weather_metoffice.py` | **Done** |
| 2 | Electricity demand: daily and weekly shape, seasonality, temperature response, variability. Calibrate 2024, test 2025 | UKPN Data Centre Demand Profiles (96 sites: 18 enterprise, 78 co-located; half-hourly, Jan 2023 – Oct 2026; CC BY 4.0, free login) | `validate_demand_ukpn.py` | **Done** |
| 2b | Transfer to unseen sites | UKPN, repeated random 50/50 site splits | `crossval_sites_ukpn.py` | **Done** |
| 5 | Which assumptions drive the outputs | Model only (1,000-run Latin hypercube) | `sensitivity_analysis.py` | **Done** |
| 3 | Cooling vs dry/wet-bulb temperature, IT/cooling split, driven PUE prediction, heat reuse | NREL/NLR ESIF data-centre PUE time series (public, DOI 10.7799/3015212) | `validate_esif.py` | Script ready and tested on stand-in data; **data needed** |
| 4 | Demand-limited heat use, heat-pump stage | Published schemes: Espoo (Microsoft/Fortum), Odense (Meta/Fjernvarme Fyn), Stockholm (Stockholm Exergi, H&M) | `benchmark_heat_schemes.py` | **Done** |

## 1. ERA5 vs Met Office stations (done)

Monthly mean daily maximum and minimum temperature, 2015–2024, 960 station-months.

| | Bias (°C) | RMSE (°C) | r |
|---|---|---|---|
| Monthly mean temperature, all stations | +0.43 | 0.78 | 0.988 |

Per station (`results/weather_metoffice_stats.csv`): ERA5 under-estimates daily maxima
(−0.1 to −1.1 °C; Stornoway +0.6) and over-estimates daily minima (+0.9 to +2.2 °C), i.e.
the diurnal range is compressed, a known reanalysis property at ~31 km resolution and
strongest at coastal stations (Tiree, Leuchars, Lerwick). Because cooling responds only above
the 12 °C free-cooling threshold, and Scottish sites spend most hours below it, the mean bias has
a small effect on annual cooling energy; warm-afternoon peaks are slightly under-estimated.

## 2. UKPN demand: calibrate on 2024, test on 2025

**Data**: UKPN *Data Centre Demand Profiles*, downloaded 9 Dec 2026 (Parquet, whole dataset,
6,168,270 rows, 96 sites, 1 Jan 2023 – 26 Oct 2026).
https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-data-centre-demand-profiles/export/
Save as `data/raw/ukpn/ukpn-data-centre-demand-profiles.parquet` and run
`python validation/validate_demand_ukpn.py --calib-year 2024 --test-year 2025`.

`hh_utilisation_ratio` = observed apparent import (kVA) / maximum import capacity: a
**whole-site** quantity, compared with DCEM `total_load_kw`. It validates shape, timing,
seasonality, temperature response and variability. It does not validate the absolute level
(spare import capacity) or the IT/cooling split.

**Cleaning** (per site and year): zeros removed (offline / not energised; 189,819 in 2024),
spikes above Q3 + 5·IQR removed (13,244), sites with < 300 valid days dropped →
**82 sites in 2024** (16 enterprise, 66 co-located), **83 in 2025**. Each site normalised by its
own mean. For the temperature analysis, multi-year trends are removed with a centred 365-day
rolling mean.

### What the data showed, and what was changed in the model

| Finding in UKPN | Model change |
|---|---|
| Daily profile: ramp 05–10 UTC, broad plateau ~10–16, slow evening decline. One cosine R² 0.95; two harmonics R² 0.99 | Two-harmonic daily shape (`daily_fourier`) |
| Monday slightly below Tue–Thu; Sat/Sun lower (co-located −1 %, enterprise −2 to −3 %) | Monday–Sunday multipliers (`dow_profile`) |
| Whole-site load is **flat with temperature below ~12 °C** (daily mean) and rises 0.54 %/°C above | Free-cooling threshold: cooling responds only above `cooling_t_base_c` (12 °C), +2.7 %/°C of cooling power above |
| Detrended seasonality: summer +2.5 %, winter −2 %. The April 2025 conclusion (winter 7–8 % higher) is **not confirmed**; it came from multi-year downward trends (median site −2 to −4 %/yr, enterprise −6 %/yr) | No seasonal IT term; seasonality comes from cooling |
| Short-term variability: residual sd 3–6 %, half-hour step sd ~2 %, correlation time ~4–5 h; one AR(1) cannot match both step and drift | AR(1) drift + white noise (`noise_sd`, `noise_tau_h`, `white_sd`) |
| 78 of 96 sites co-located | Default `dc_type` = `colocation` |

### Results on the test year (2025, not used for calibration)

| Metric | Co-located: April 2025 model / v0.1 pre-UKPN / **v0.1 calibrated** | Enterprise: April 2025 / pre-UKPN / **calibrated** |
|---|---|---|
| Daily profile RMSE (% of mean) | 6.09 / 2.34 / **0.34** | 5.81 / 6.17 / **0.71** |
| Daily profile correlation r | 0.984 / 0.986 / **0.993** | 0.974 / 0.966 / 0.964 |
| Daily timing error (first-harmonic phase) | +0.13 h / −0.12 h / **+0.02 h** | −0.11 h / −0.46 h / +0.60 h |
| Day-of-week correlation r | 0.57 / 0.94 / **0.96** | 0.53 / 0.90 / 0.90 |
| Monthly (detrended) correlation r | **−0.88** / 0.90 / **0.93** | **−0.69** / 0.90 / 0.86 |
| Residual sd error | −64 % / −54 % / **−10 %** | −83 % / −68 % / **−19 %** |
| Half-hour step sd error | −50 % / −83 % / **+9 %** | −67 % / −77 % / **−8 %** |
| Correlation time error | +25 % / +107 % / −21 % | +18 % / +60 % / **−2 %** |
| Temperature slope above 12 °C, error | −160 % (wrong sign) / +4 % / +22 % | −141 % (wrong sign) / −30 % / **−11 %** |

Full tables: `results/ukpn_scores.csv`, `results/ukpn_metrics_comparison.csv`; figure
`results/ukpn_validation_2024_2025.png`; calibrated values `results/ukpn_calibrated_presets.json`
(copied into `dcem.DC_TYPES`).

### Baselines (added after review; rerun the script to fill in)
A daily swing of only a few per cent makes any small RMSE look good, so `ukpn_scores.csv` now
also reports, for each model and type:

| Column | Meaning |
|---|---|
| `rmse_flat_pct` | RMSE of a flat profile (no daily cycle) against the same median curve |
| `skill_vs_flat` | 1 − RMSE / RMSE(flat): 0 = no better than flat, 1 = perfect |
| `rmse_site_median_pct` | median over sites of the RMSE between each *individual* site and the model |
| `rmse_site_floor_pct` | median over sites of the RMSE between each site and its group's median curve: the best any single profile can do for one unknown site |

and a **persistence** row: the calibration year's median site used, unchanged, as the
prediction for the test year. DCEM is calibrated to that same median, so on shape it should
match persistence; what it adds is the weather response, other locations and years, the
IT/cooling split and the heat side. Report the per-site numbers alongside the median-curve
RMSE in the paper: the median-curve RMSE (0.34 %) describes the typical UK site, the per-site
RMSE (≈ the floor) what a user should expect for one particular site.

### Notes for interpretation
* The hour of the maximum is not a robust timing metric: the top of the median profile is a
  plateau 2–3.5 h wide. The first-harmonic phase is used instead.
* With the calibrated cooling response, about half of the whole-site daily swing comes from
  cooling following the afternoon temperature, and the IT swing is ±1–1.5 %. Meter data cannot
  separate the two; sub-metered data (e.g. ESIF) is needed to confirm the split.
* Enterprise results rest on 16 sites and vary more between years (daily amplitude 0.020 in
  2024, 0.029 in 2025); the co-located preset (66 sites) is the better-constrained one.
* **Method check**: on synthetic sites generated with known parameters plus planted zeros
  and spikes, the calibration recovers the cooling slope, Fourier coefficients, day-of-week
  profile and noise parameters (`tests/test_validation_ukpn.py`).

## 3. ESIF: cooling, IT/cooling split, heat reuse (data needed)

**Data**: Clark, S. and Strelka, J. (2025). *NLR HPC Facility Power Usage Effectiveness (PUE)
Data*. NLR Data Catalog, Golden, CO. DOI 10.7799/3015212 (https://doi.org/10.7799/3015212).
Download the README, the power-metrics Parquet (~105 MB) and the weather-station Parquet
(~56 MB) into `data/raw/esif/`. (On 9 Dec 2026 the catalogue was offline for maintenance and the
old data.nrel.gov file links no longer resolved.) Check the README for the time zone of `ts`.

**Run**: `python validation/validate_esif.py --tz America/Denver` (use the README's time zone).

Tests: (1) cooling overhead / IT vs dry-bulb and wet-bulb temperature, hinge fit of threshold and
slopes, compared with DCEM's free-cooling hinge; (2) split of non-IT power into cooling, pumps,
HVAC, plug & light, and whether "infrastructure" is constant; (3) DCEM driven by measured IT power
and temperature, fitted on one year and tested on the next (hourly overhead R², PUE RMSE, bias);
(4) reused heat = (PUE − ERE) × IT, by month, against DCEM's recoverable heat.
Temperature in °F is detected and converted. ESIF is warm-water liquid cooled (PUE ≈ 1.03–1.06).

**Method check** (`tests/test_validation_esif.py`): on stand-in files with a known wet-bulb hinge
(8 °C), °F temperatures, local timestamps and a seasonal reuse pattern, the script recovers the
threshold (8.0 °C), chooses wet-bulb over dry-bulb, recovers the reuse pattern, and the driven
prediction reaches R² 0.98 out of sample.

## 4. Heat use against published schemes (done)

`python validation/benchmark_heat_schemes.py`. DCEM limits used heat to the network's demand in
each step (`heat_demand=` series or `heat_demand_mwh=` with the built-in degree-hour generator).

| Scheme | Published | DCEM | Note |
|---|---|---|---|
| Espoo / Kirkkonummi (Microsoft, Fortum): share of DC waste heat used per year | ~75 % | **82 %** (75–92 % over 2022–24 weather, base 15.5/17 °C, DHW 15/25 %) | DC sized so its heat covers 40 % of the area's ~2 TWh/yr; the used share is a prediction. DCEM ignores competing summer heat sources (e.g. wastewater heat pumps), so a slight over-estimate is expected |
| Stockholm (Stockholm Exergi): months in which all DC heat is bought | 8 coldest months | **7 months** | Small DC vs space-heating demand; summer base load assumed met by other plants |
| Odense (Meta, Fjernvarme Fyn): heat-pump source 27→15 °C, supply 70–75 °C | COP not published | COP 3.8 | Consistency only |
| Stockholm (H&M): cooling water to heat pumps | ~20 °C | 25 °C ("air" default) | Default set between H&M (~20 °C) and Odense (27 °C); set `source_temp_c` per site |

Sources: Fortum / Eurelectric (Espoo 40 %, ~75 % used annually, low summer demand); pv magazine
2026 (2 TWh/yr, 180 MW heat pumps, 800 MWh storage); Alfa Laval (Odense heat-pump data sheet);
Axios 2022 (Stockholm Exergi buys all available DC heat in the eight coldest months); Stockholm
Exergi (H&M cooling water ~20 °C).

## 2b. Transfer to unseen sites (done)

`python validation/crossval_sites_ukpn.py --splits 30`. The sites of each type are split at random
into halves, 30 times: calibrate on one half (2024), score on the other half. Median [10th, 90th
percentile] over splits:

| Type | Test | Daily RMSE (%) | Monthly r | Residual sd error (%) | Step sd error (%) |
|---|---|---|---|---|---|
| Co-located | seen sites, unseen year | 0.28 [0.23, 0.34] | 0.91 [0.85, 0.96] | −14 [−22, +5] | +1 [−7, +13] |
| Co-located | unseen sites, same year | 0.29 [0.20, 0.41] | 0.93 [0.89, 0.95] | +2 [−25, +40] | 0 [−20, +36] |
| Co-located | **unseen sites, unseen year** | **0.34 [0.22, 0.49]** | **0.93 [0.86, 0.96]** | −7 [−29, +11] | +4 [−16, +27] |
| Enterprise | seen sites, unseen year | 0.75 [0.51, 1.35] | 0.82 [0.17, 0.92] | −15 [−32, +7] | +9 [−18, +108] |
| Enterprise | unseen sites, same year | 0.56 [0.40, 0.91] | 0.39 [−0.16, 0.77] | −1 [−44, +56] | +9 [−57, +134] |
| Enterprise | **unseen sites, unseen year** | **0.82 [0.59, 2.06]** | **0.79 [0.30, 0.89]** | −17 [−49, +54] | −7 [−52, +117] |

The co-located calibration (66 sites) transfers to unseen sites with little loss of accuracy. The
enterprise preset (16 sites, 8 per half) is weakly constrained: use it with care, and show the
range with `variability="low"` / `"high"`. The fitted temperature slope varies widely between
splits (`results/ukpn_crossval_summary.csv`), but the sensitivity analysis shows it has little
effect on annual results in Scottish climates.

**Site-to-site spread.** `results/ukpn_variability_presets.json` gives noise and daily-amplitude
scale for the 25th and 75th percentile sites of each type (`DCParams(variability=...)`), from
`calibrate_spread()` in `validate_demand_ukpn.py`; the 75th-percentile site is 2–3 times as
variable as the 25th.

## 5. Global sensitivity analysis (rerun needed after review changes)

```bash
python validation/sensitivity_analysis.py --n 1000                 # LHS + rank regression
python validation/sensitivity_analysis.py --method sobol --n 1024  # Sobol S1/ST (pip install SALib)
```

Case: 10 MW (IT) colocation, City of Edinburgh, ERA5 2024, hourly, weather-compensated heat pump.
Thirteen uncertain inputs; ranges and the reason for each are written to
`results/sensitivity_ranges.csv` (and `docs/assumptions.md`).

Changes after review (December 2026), so the results committed for v0.3.0 are out of date until
the script is rerun with ERA5:

* **Ranges widened to cover real sites**: PUE 1.15–1.70 (EU national averages 1.15–1.66),
  utilisation 0.25–0.85 (German register: ~35 % of capacity used on average), cooling slope
  0.010–0.050 (cross-validation spread), source temperature 18–32 °C.
* **Network demand is now an input** (20–120 GWh/yr) instead of fixed at 60 GWh. In an offline
  smoke test it becomes the main driver of the share of recovered heat used, ahead of the recovery
  fraction: heat use is set mainly by the size of the network relative to the source
  (`sensitivity_heat_use.png`).
* **Outputs**: `source_heat_used_mwh` (data-centre heat taken) and `erf` replace `used_heat_mwh`,
  which includes heat-pump electricity and so rose when the heat pump got *less* efficient.
* **Sobol indices** (`--method sobol`): first-order and total indices with bootstrap intervals,
  to confirm the rank-regression ranking and show interactions (recovery fraction × utilisation).
* **Convergence**: `sensitivity_convergence.csv` compares SRRC from N/4 and N/2 runs with N.

Previous results (v0.3.0 ranges, fixed 60 GWh network), for reference:

| Output | Main drivers (SRRC) |
|---|---|
| Total electricity, peak demand | mean utilisation (0.92), PUE (0.35); site variability (0.21) for peak only |
| Annual PUE | PUE input (1.00); cooling threshold and slope < 0.1 |
| Recoverable heat | heat recovery fraction (0.82), utilisation (0.56) |
| Share of recovered heat used | recovery fraction (−0.74), utilisation (−0.51), heating base temperature (0.34), hot-water share (0.24) |
| Seasonal COP | heat-pump Carnot efficiency (0.87), source temperature (0.46) |

The heat recovery fraction is still the largest single source of uncertainty in recoverable heat;
see "Data to validate heat reuse" below for where to test it.

## 6. Data to validate heat reuse (next step)

| Source | What it gives | Use in DCEM |
|---|---|---|
| NREL/NLR ESIF data-centre time series (DOI 10.7799/3015212) | IT, cooling, HVAC power and an `energy_reuse` (ERE) column, plus an on-site weather station | Sub-metered test of the IT/cooling split *and* a measured heat-reuse time series: the only open dataset with both. `validate_esif.py` is ready. |
| EU data-centre database (EED Art. 12, Delegated Regulation 2024/1364); Commission report COM(2026) 500 | ERF per reporting site (aggregated publicly): ~770 sites, 67 reusing any heat, ~1.8 % of EU data-centre heat reused | Distribution check: DCEM's `erf` for sites with a known network connection should fall in the reported range of reusing sites (country averages 0.006–0.46). |
| German data-centre register (EnEfG §13–14, published Aug 2026) | Per-site annual energy, PUE, heat reused, connected and used capacity for ~319 sites | Site-level annual test of ERF and of `base_utilization` (sites use ~35 % of capacity). Check data quality first: UBA found ~4 % of records report more heat than electricity. |
| Operator / utility figures (Fortum Espoo, Fjernvarme Fyn Odense, Stockholm Exergi) | Annual heat delivered, heat-pump size, source temperatures | Annual benchmarks (already in §4); ask the utilities for monthly delivered heat, which tests the seasonal shape of heat use. |
