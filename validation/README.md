# Validation

Each script is self-contained and writes to `validation/results/`.
Run from the repository root with the package installed (`pip install -e .`).

| # | What is tested | Data | Script | Status |
|---|---|---|---|---|
| 1 | ERA5 temperature (the weather input) | Met Office historic station data, 8 Scottish stations, 2015–2024 (public) | `validate_weather_metoffice.py` | **Done** |
| 2 | Electricity demand shape: daily, weekly, variability; calibration of enterprise and colocation presets | UKPN Data Centre Demand Profiles (96 sites: 18 enterprise, 78 co-located; half-hourly, Jan 2023 – Oct 2026; CC BY 4.0, free login) | `validate_demand_ukpn.py` | Script ready; method verified on synthetic sites |
| 3 | Cooling vs outdoor temperature, PUE, heat reuse | NREL/NLR ESIF data-centre PUE time series (public) | `validate_heat_esif.py` | Data needed |
| 4 | Heat-pump stage and recovered-heat magnitude | Published schemes (Meta Odense, Fortum/Microsoft Espoo, Stockholm Data Parks) | in paper table | Started |

## 1. ERA5 vs Met Office stations (done)

Monthly mean daily maximum and minimum temperature, 2015–2024, 960 station-months.

| | Bias (°C) | RMSE (°C) | r |
|---|---|---|---|
| Monthly mean temperature, all stations | +0.43 | 0.78 | 0.988 |

Per station (`results/weather_metoffice_stats.csv`): ERA5 under-estimates daily maxima
(−0.1 to −1.1 °C; Stornoway +0.6) and over-estimates daily minima (+0.9 to +2.2 °C), i.e.
the diurnal range is compressed, a known reanalysis property at ~31 km resolution and
strongest at coastal stations (Tiree, Leuchars, Lerwick). For DCEM's linear cooling term
(2 %/°C) the mean bias implies ≈ +0.9 % cooling energy (≈ +0.2 % total facility energy);
peak cooling is slightly under-estimated on warm afternoons.

## 2. UKPN demand

**Download** (free login): https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-data-centre-demand-profiles/export/
→ *Parquet, whole dataset* (~49 MB, 6.17 M rows). Save as `data/raw/ukpn/ukpn-data-centre-demand-profiles.parquet`.
Record the download date: the dataset is updated quarterly.

**Run**: `python validation/validate_demand_ukpn.py --year 2024`

`hh_utilisation_ratio` = observed apparent import (kVA) / maximum import capacity, summed over
a site's meters: a **whole-site** quantity, so it is compared with DCEM `total_load_kw`. It
validates **shape and variability**, not the absolute level (which reflects spare import
capacity) and not the IT/cooling split.

Cleaning (per site, analysis year): zero readings removed (offline / not energised); spikes
above Q3 + 5·IQR removed; sites with < 300 valid days dropped. Each site is normalised by its
own annual mean.

Metrics, identical for data and model: weekday daily profile (UTC) with peak hour (parabolic
refinement) and relative amplitude; weekend/weekday ratio; monthly profile and winter/summer
ratio; residual after removing the mean week and a 7-day rolling mean: sd, half-hour step sd,
correlation time (ACF = 1/e). The enterprise and colocation presets are then calibrated so
DCEM matches the UKPN median site of that type.

**Method check**: on synthetic sites generated with known parameters (plus planted zeros and
spikes), the procedure recovers them: amplitude 0.040 → 0.041, peak 13:00 → 13:00, weekend
drop 0.030 → 0.030, noise sd 0.020 → 0.020, correlation time 8 h → 8.2 h (enterprise);
30 h → 27 h (colocation). This is an automated test (`tests/test_validation_ukpn.py`).

## 3. ESIF (needs data)

Place the ESIF parquet/CSV in `data/raw/esif/`. Tests the temperature sensitivity of cooling
power, the PUE range, and heat reuse vs IT power. ESIF is warm-water liquid cooled
(PUE ≈ 1.03–1.06), so it tests the low-PUE, liquid-cooled end of the model.
