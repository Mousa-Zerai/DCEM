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

## 5. Global sensitivity analysis (done)

`python validation/sensitivity_analysis.py --n 1000`. Case: 10 MW (IT) colocation, City of
Edinburgh, 2024, weather-compensated heat pump, 60 GWh/yr network. Twelve uncertain inputs sampled
over plausible ranges (Latin hypercube); standardised rank regression coefficients (rank
R² 0.95–1.00) and a one-at-a-time tornado (`results/sensitivity_*.csv`, `*.png`).

| Output | Main drivers (SRRC) |
|---|---|
| Total electricity, peak demand | mean utilisation (0.92), PUE (0.35); site variability (0.21) for peak only |
| Annual PUE | PUE input (1.00); cooling threshold and slope < 0.1 |
| Recoverable heat, heat used | heat recovery fraction (0.82), utilisation (0.56) |
| Share of recovered heat used | recovery fraction (−0.74), utilisation (−0.51), heating base temperature (0.34), hot-water share (0.24) |
| Seasonal COP | heat-pump Carnot efficiency (0.87), source temperature (0.46) |

Over the sampled ranges the 5–95 % output range is: annual PUE 1.23–1.60; recoverable heat
17–58 GWh; share of recovered heat used 65–94 %; seasonal COP 3.0–4.7. The heat recovery
fraction, an assumption, is the largest single source of uncertainty in the heat outputs (0.4 →
0.9 raises recoverable heat by 125 %), so measured heat-reuse data (ESIF) is the most valuable
next validation. Users should set it from their own site's design where known.
