# Validation

Each script is self-contained and writes to `validation/results/`.
Run from the repository root with the package installed (`pip install -e .`).

| # | What is tested | Data | Script | Status |
|---|---|---|---|---|
| 1 | ERA5 temperature (the weather input) | Met Office historic station data, 8 Scottish stations, 2015–2024 (public) | `validate_weather_metoffice.py` | **Done** |
| 2 | Electricity demand: daily and weekly shape, seasonality, temperature response, variability. Calibrate 2024, test 2025 | UKPN Data Centre Demand Profiles (96 sites: 18 enterprise, 78 co-located; half-hourly, Jan 2023 – Oct 2026; CC BY 4.0, free login) | `validate_demand_ukpn.py` | **Done** |
| 2b | Transfer to unseen sites | UKPN, repeated random 50/50 site splits | `crossval_sites_ukpn.py` | **Done** |
| 5 | Which assumptions drive the outputs | Model only (1,000-run Latin hypercube + Sobol) | `sensitivity_analysis.py` | **Done** |
| 3 | Cooling vs dry/wet-bulb temperature, IT/cooling split, driven PUE prediction, heat reuse | NREL/NLR ESIF data-centre PUE time series (public, DOI 10.7799/3015212) | `validate_esif.py` | **Done** (2017–2022; 2024–25 as a second regime) |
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

| Metric | Co-located: April 2025 model / DCEM uncalibrated / **DCEM calibrated** | Enterprise: April 2025 / uncalibrated / **calibrated** |
|---|---|---|
| Daily profile RMSE (% of mean) | 6.09 / 2.34 / **0.34** | 5.81 / 6.17 / **0.71** |
| Skill vs a flat profile (1 = perfect, 0 = no better than flat) | −2.45 / −0.33 / **0.81** | −1.79 / −1.96 / **0.66** |
| One individual site vs the model, RMSE (median over sites) | 6.26 / 2.90 / **0.93** | 6.60 / 7.01 / **2.66** |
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

### Baselines (test year 2025)
A daily swing of only a few per cent makes any small RMSE look good, so each model is also
compared with two naive baselines and with the spread between individual sites:

| | Co-located | Enterprise |
|---|---|---|
| Flat profile (no daily cycle): RMSE | 1.77 % | 2.08 % |
| Persistence (2024 median site, unchanged): RMSE / skill | 0.42 % / 0.76 | 0.72 % / 0.66 |
| **DCEM calibrated**: RMSE / skill | **0.34 % / 0.81** | **0.71 % / 0.66** |
| Persistence / DCEM: day-of-week r | 0.93 / **0.96** | 0.92 / 0.90 |
| Persistence / DCEM: monthly (detrended) r | 0.91 / **0.93** | 0.84 / **0.86** |
| One individual site: persistence / DCEM | 0.96 % / **0.93 %** | 2.70 % / 2.66 % |
| Site-to-site spread: individual sites vs their own group's median curve | 1.02 % | 2.33 % |

* Both earlier models were **worse than a flat profile** (negative skill); after calibration DCEM
  removes 81 % (co-located) and 66 % (enterprise) of the flat profile's error.
* DCEM matches or beats persistence, the strongest naive baseline, and is better on the seasonal
  pattern because it responds to the test year's weather. Persistence cannot be used for other
  locations, years or sizes, or for cooling, PUE and heat.
* The median-curve RMSE (0.34 %) describes the *typical* UK site. For one particular site the
  error is about 0.9 % (co-located) and 2.7 % (enterprise), the same size as the spread of
  individual sites around their group's median curve (1.0 % and 2.3 %). This spread is a
  reference, not a strict floor: a profile with a slightly smaller daily swing than the median
  curve can sit closer to the average site, as DCEM does for co-located sites. Without a site's
  own data, no single profile can be expected to do much better. Report both numbers.
* DCEM's daily swing is smaller than that of the typical *individual* site (first-harmonic
  amplitude −25 % co-located, −58 % enterprise; the persistence baseline shows the same), because
  the median curve averages out sites whose peaks fall at different times. Use
  `variability="high"` when the size of the daily swing matters, e.g. for peak or flexibility studies.

Columns in `results/ukpn_scores.csv`: `rmse_flat_pct`, `skill_vs_flat` (1 − RMSE / RMSE of the flat
profile), `rmse_site_median_pct`, `rmse_site_floor_pct` (the site-to-site spread above; the name is kept for compatibility).

### Notes for interpretation
* The hour of the maximum is not a robust timing metric: the top of the median profile is a
  plateau 2–3.5 h wide. The first-harmonic phase is used instead.
* With the calibrated cooling response, about half of the whole-site daily swing comes from
  cooling following the afternoon temperature, and the IT swing is ±1–1.5 %. Meter data cannot
  separate the two. The sub-metered ESIF site (§3) confirms the structure but, being liquid
  cooled at PUE 1.03, cannot calibrate the UK air-cooled split.
* Enterprise results rest on 16 sites and vary more between years (daily amplitude 0.020 in
  2024, 0.029 in 2025); the co-located preset (66 sites) is the better-constrained one.
* **Method check**: on synthetic sites generated with known parameters plus planted zeros
  and spikes, the calibration recovers the cooling slope, Fourier coefficients, day-of-week
  profile and noise parameters (`tests/test_validation_ukpn.py`).

## 3. ESIF: cooling, IT/cooling split, heat reuse (done)

**Data**: Clark, S. and Strelka, J. (2025). *NLR HPC Facility Power Usage Effectiveness (PUE)
Data*. NLR Data Catalog, Golden, CO. DOI 10.7799/3015212 (https://doi.org/10.7799/3015212),
last updated 29 Jan 2026. Download the README and the two Parquet files (power metrics ~105 MB,
outside weather ~56 MB) into `data/raw/esif/` (not committed). One-minute data, Nov 2015 – Aug 2025.

**The published files differ from the catalogue README** (checked December 2026), and the script
handles this: weather columns are `outdoor_air_temp` / `outdoor_air_humidity` (°F); ERE is in
`ere` (complete for every year), while `energy_reuse` is empty before 2023 and holds impossible
negative values after, so it is ignored; a few logger rows are stamped 1970-01-01 and dropped.
Timestamps are **UTC** (the warmest hour of the day is 21 UTC, 14:00 in Colorado).

**Two operating regimes.** 2016–2022: IT 0.8–1.3 MW, overhead ~30 kW, PUE 1.03. 2023–25: a new
HPC system, IT 2.1–2.7 MW, HVAC up from ~9 to 110–140 kW, PUE 1.07–1.12. The main analysis uses
2017–2022 (fit 2018, test 2019, both with complete weather); 2024–25 is run separately.

**Run**:
```bash
python validation/validate_esif.py --years 2017-2022 --fit-year 2018 --test-year 2019
python validation/validate_esif.py --years 2024-2025 --fit-year 2024 --test-year 2025 \
    --out validation/results/esif_2024_2025
```

**Results, 2017–2022** (46,706 hours; `results/esif_*.csv`, `results/esif_validation.png`)

| Test | ESIF | DCEM / comment |
|---|---|---|
| Cooling overhead vs **wet-bulb**: threshold [5–95 %], slope above, R² (straight line) | 11.0 °C [10.0, 13.5], +5.9 %/°C, **0.066** (0.026) | A weak but identifiable free-cooling hinge, close to DCEM's 12 °C. Weather explains 7 % of the hourly overhead |
| Cooling overhead vs dry-bulb | 15.5 °C [13.5, 18.0], +2.0 %/°C, 0.036 (0.020) | Same order as DCEM's +2.7 %/°C; wet-bulb fits better in this regime |
| Split of the overhead (~3 % of IT) | cooling 30 %, pumps 36 %, HVAC 25 %, lights and plugs 9 %, **unaccounted 0.1 %** | Sub-meters close the balance. DCEM's infrastructure share is 20 % (includes UPS losses, which ESIF's PUE does not) |
| Driven prediction, hinge fitted on 2018 only, test 2019: annual PUE | observed **1.0297**; DCEM 1.0331; persistence (2018 PUE) 1.0312 | Overhead energy **+11.7 % (DCEM) vs +5.2 % (persistence)**: persistence is better here. At PUE ≈ 1.03 the PUE error looks tiny; the overhead error is the meaningful one |
| Driven prediction: hourly overhead | R² −0.04 (persistence −0.01), RMSE 11 kW on ~33 kW | No hourly skill for either: overhead swings are operational (pumps, HVAC), not temperature-driven |
| Reused heat / IT energy (mean reused heat) | 2017 **12.6 %** (115 kW), 2018 7.9 % (85 kW), 2019 5.3 % (63 kW), 2020 3.8 % (40 kW), 2021 2.0 % (25 kW), 2022 3.0 % (36 kW); mean **5.8 %** | DCEM's default recoverable share is 40 % |
| Seasonality of reuse within each year (`esif_heat_reuse_month_by_year.csv`) | peak month differs every year: Oct (2017), Apr (2018), Oct (2019), Feb (2020), Nov (2021), Jun (2022); some months 0 | No consistent winter (space-heating) peak |

**Results, 2024–25** (`results/esif_2024_2025/`): HVAC is 70 % of the overhead. No hinge is
identifiable: the threshold's 5–95 % interval spans −0.5 to 25 °C (dry-bulb) and −4.5 to 12.5 °C
(wet-bulb), and the hinge adds less than 0.002 to the straight line's R² (0.04). Annual
prediction, fitted on 2024, test 2025: observed PUE 1.0650, DCEM 1.0642, persistence 1.0706, i.e.
overhead energy **−1.2 % (DCEM) vs +8.6 % (persistence)**: DCEM is better here. Hourly R² −6.7
(persistence −1.7). Reused heat is 0.4–0.8 kW on average (ERE equals PUE): **no heat reuse is
recorded** for the new system. This could be real or an artefact of the metering change that also
broke the `energy_reuse` column; confirm with the dataset authors before citing it as a result.

**What ESIF shows**
* DCEM's energy balance is consistent with a sub-metered site: the sub-meters close the overhead
  to 0.1 %. Driven by measured IT power, DCEM predicts the unseen year's overhead energy to
  +11.7 % (2019) and −1.2 % (2025); carrying the previous year's PUE forward gives +5.2 % and
  +8.6 %. One year each: at this site the annual overhead is a near-constant share of IT, which
  any reasonable method captures to within about 10 %.
* At a warm-water liquid-cooled site with PUE ~1.03–1.07 the overhead is almost independent of
  weather. A weak free-cooling hinge is identifiable in 2017–22 (wet-bulb 11 °C, 5–95 % 10–13.5 °C),
  close to DCEM's UK-calibrated 12 °C, but it explains only 7 % of the hourly variation, and none
  is identifiable in 2024–25. DCEM's hourly cooling response (calibrated on UK air-cooled sites)
  therefore cannot be tested hour by hour here, and should not be applied to such sites without
  `cooling_slope_above` ≈ 0.
* **Realised heat reuse is a small fraction of the heat available.** With liquid cooling most IT
  heat reaches warm water, yet the building used 2–13 % of it per year (5.8 % on average). This is
  consistent with the sensitivity finding (§5) that the heat sink, not the source, limits reuse,
  and it is why DCEM separates heat *available* (`recovery_fraction`) from heat *used*
  (`source_heat_used_kw`, ERF). It is **not a test of the demand limit itself**: reuse fell about
  five-fold in absolute terms (115 kW in 2017 to 25–36 kW in 2021–22) while the building's heat
  demand should be roughly stable, and within each year the peak month differs (October, April,
  February, November, June) with no consistent winter peak. Changes in ESIF's heat uses,
  operation or metering are the likelier cause.

**Method** (after review): the hinge is compared with a straight line (`r2_linear`,
`r2_gain_over_linear`) and given 5–95 % block-bootstrap intervals by calendar month
(`--bootstrap 200`); the driven prediction fits its driver and hinge on the fit year only, and
reports a persistence baseline (the fit year's overhead / IT ratio); heat reuse is also given per
month within each year and in kW.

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

| Type | Test | Model | Daily RMSE (%) | Skill vs flat | One site, RMSE (%) | Monthly r |
|---|---|---|---|---|---|---|
| Co-located | seen sites, unseen year | DCEM | 0.28 [0.23, 0.34] | 0.83 [0.80, 0.87] | 0.87 [0.73, 1.00] | 0.91 [0.85, 0.96] |
| Co-located | unseen sites, same year | DCEM | 0.29 [0.20, 0.41] | 0.79 [0.73, 0.85] | 0.68 [0.60, 0.83] | 0.93 [0.89, 0.95] |
| | | persistence | 0.24 [0.18, 0.38] | 0.83 [0.70, 0.87] | 0.70 [0.60, 0.81] | 0.94 [0.90, 0.97] |
| Co-located | **unseen sites, unseen year** | **DCEM** | **0.34 [0.22, 0.49]** | **0.78 [0.71, 0.86]** | **0.89 [0.76, 1.07]** | **0.93 [0.86, 0.96]** |
| | | persistence | 0.42 [0.21, 0.60] | 0.76 [0.67, 0.86] | 0.91 [0.79, 1.06] | 0.89 [0.81, 0.94] |
| Enterprise | seen sites, unseen year | DCEM | 0.75 [0.51, 1.35] | 0.64 [0.44, 0.75] | 2.38 [1.22, 2.84] | 0.82 [0.17, 0.92] |
| Enterprise | unseen sites, same year | DCEM | 0.56 [0.40, 0.91] | 0.64 [0.41, 0.74] | 1.32 [1.01, 1.51] | 0.39 [−0.16, 0.77] |
| | | persistence | 0.63 [0.46, 0.93] | 0.60 [0.40, 0.70] | 1.34 [1.07, 1.49] | 0.38 [0.01, 0.63] |
| Enterprise | **unseen sites, unseen year** | **DCEM** | **0.82 [0.59, 2.06]** | **0.62 [0.33, 0.70]** | **2.35 [1.77, 2.94]** | **0.79 [0.30, 0.89]** |
| | | persistence | 0.92 [0.62, 2.09] | 0.57 [0.33, 0.67] | 2.34 [1.81, 2.94] | 0.68 [0.22, 0.83] |

Persistence = the calibration half's own median site (2024), used unchanged. The site-to-site
spread for one site on unseen sites in the unseen year is 0.92 % (co-located) and 2.28 %
(enterprise). Noise metrics (`err_resid_sd`, `err_step_sd`, `err_tau_h`) are in
`results/ukpn_crossval_summary.csv`; the model's drift is slightly shorter-lived than the data's
(correlation time about −18 %).

When the year changes, DCEM beats persistence for both types, most clearly in the seasonal
pattern (monthly r 0.93 vs 0.89 co-located, 0.79 vs 0.68 enterprise). Compared split by split
(the same 30 splits), DCEM has the lower median-curve RMSE in 83 % of co-located and 63 % of
enterprise splits, and the higher monthly r in 77 % and 63 %. For a single unseen site the two are
level (DCEM better in 50 % and 53 % of splits): its per-site error is at the site-to-site spread,
where any single profile ends up. Within the same year persistence is slightly better on
shape and weekly pattern, as expected: it uses that year's own data, which DCEM never sees.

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

```bash
python validation/sensitivity_analysis.py --n 1000                 # LHS + rank regression
python validation/sensitivity_analysis.py --method sobol --n 1024  # Sobol S1/ST (pip install SALib)
```

Case: 10 MW (IT) colocation, City of Edinburgh, ERA5 2024, hourly, weather-compensated heat pump
(80 °C at −5 °C, 65 °C at 15 °C), network demand 20–120 GWh/yr from the built-in generator.
Thirteen uncertain inputs, with ranges chosen to cover real sites; the range and reason for each
are in `results/sensitivity_ranges.csv` and `docs/assumptions.md`. Two methods: a 1,000-run Latin
hypercube with standardised rank regression coefficients (SRRC, rank R² 0.86–1.00), and Sobol
indices (Saltelli sampling, N = 1,024, 15,360 runs; S1 first-order, ST total, bootstrap 95 %
intervals at most ±0.07). A first Sobol run with N = 256 gave the same ranking, with intervals up
to ±0.13.

| Output | Main drivers: SRRC (LHS) | Main drivers: Sobol ST |
|---|---|---|
| Total electricity | utilisation 0.93, PUE 0.31 | utilisation 0.88, PUE 0.13 |
| Annual PUE | PUE input 1.00; cooling threshold and slope < 0.06 | PUE input 1.00 |
| Peak demand | utilisation 0.90, PUE 0.36, site variability 0.16 | utilisation 0.80, PUE 0.17, variability 0.04 |
| Recoverable heat | utilisation 0.75, recovery fraction 0.65 | utilisation 0.56, recovery fraction 0.48 |
| Data-centre heat used by the network | utilisation 0.63, recovery fraction 0.56, network demand 0.36 | utilisation 0.46, recovery fraction 0.37, network demand 0.26 |
| **Share of recovered heat used** | **network demand 0.68**, utilisation −0.47, recovery fraction −0.41, heating base temperature 0.22, hot-water share 0.19 | **network demand 0.59**, utilisation 0.22, recovery fraction 0.20 |
| **Energy reuse factor (ERF)** | **recovery fraction 0.73**, network demand 0.40, PUE −0.28, utilisation −0.27 | **recovery fraction 0.58**, network demand 0.27, PUE 0.12, utilisation 0.10 |
| Seasonal COP | Carnot efficiency 0.77, source temperature 0.59 | Carnot efficiency 0.61, source temperature 0.39 |

Cooling threshold and slope, infrastructure share and cooling-heat share have Sobol ST ≤ 0.01 for
every output.

**Findings**
* The two methods rank the inputs the same way.
* Electricity and PUE are set by the user's inputs (utilisation and PUE); the calibrated cooling
  parameters barely matter in Edinburgh's climate.
* Recoverable heat is set by utilisation and the heat recovery fraction (an assumption).
* **How much of that heat is used is set mainly by the size of the network relative to the
  source** (`sensitivity_heat_use.png`), not by data-centre parameters: the value of the heat is
  decided on the network side.
* The ERF is driven most by the recovery fraction, so measured heat-reuse data (§6) is the most
  valuable next validation.
* Interactions are small: ST − S1 ≤ 0.08 for every input (largest: network demand for the heat
  used, 0.076), and inputs acting alone explain 90–100 % of the variance of every output (92 % for
  the ERF, 93 % for the share of heat used). The rest comes mostly from recovery fraction × network
  demand, because heat used is the minimum of supply and demand.
* Convergence: SRRC from 250 and 500 runs differ from 1,000 runs by at most 0.06 and 0.03, and
  the top driver of every output is unchanged (`results/sensitivity_convergence.csv`).

5–95 % output ranges over the sampled inputs: total electricity 34–112 GWh; annual PUE 1.18–1.70;
peak demand 5.2–14.9 MW; recoverable heat 13–56 GWh; share of recovered heat used 52–99 %;
ERF 0.20–0.56; seasonal COP 3.0–4.9. These ERF values are for a site **connected** to a heat
network: for comparison, EU data centres that reuse any heat report country averages of
0.006–0.46, and only about 1.8 % of EU data-centre heat is reused overall (COM(2026) 500).

## 6. Data to validate heat reuse (next step)

| Source | What it gives | Use in DCEM |
|---|---|---|
| NREL/NLR ESIF data-centre time series (DOI 10.7799/3015212) | IT, cooling, HVAC power and an `energy_reuse` (ERE) column, plus an on-site weather station | Sub-metered test of the IT/cooling split *and* a measured heat-reuse time series: the only open dataset with both. **Done (§3)**: 2–13 % of IT used; not a test of the demand limit (see §3). |
| EU data-centre database (EED Art. 12, Delegated Regulation 2024/1364); Commission report COM(2026) 500 | ERF per reporting site (aggregated publicly): ~770 sites, 67 reusing any heat, ~1.8 % of EU data-centre heat reused | Distribution check: DCEM's `erf` for sites with a known network connection should fall in the reported range of reusing sites (country averages 0.006–0.46). |
| German data-centre register (EnEfG §13–14, published Aug 2026) | Per-site annual energy, PUE, heat reused, connected and used capacity for ~319 sites | Site-level annual test of ERF and of `base_utilization` (sites use ~35 % of capacity). Check data quality first: UBA found ~4 % of records report more heat than electricity. |
| Operator / utility figures (Fortum Espoo, Fjernvarme Fyn Odense, Stockholm Exergi) | Annual heat delivered, heat-pump size, source temperatures | Annual benchmarks (already in §4); ask the utilities for monthly delivered heat, which tests the seasonal shape of heat use. |
