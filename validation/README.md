# Validation

Each script is self-contained and writes to `validation/results/`.
Run from the repository root with the package installed (`pip install -e .`).

| # | What is tested | Data | Script | Status |
|---|---|---|---|---|
| 1 | ERA5 temperature (the weather input) | Met Office historic station data, 8 Scottish stations, 2015–2024 (public) | `validate_weather_metoffice.py` | **Done** |
| 2 | Electricity demand shape: daily, weekly, variability | UKPN Data Centre Demand Profiles (96 sites, half-hourly, CC BY 4.0; free login) | `validate_demand_ukpn.py` | Data needed |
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

## 2. UKPN demand (needs data)

Place the UKPN download (CSV or ZIP) in `data/raw/ukpn/` and run the script.
Metrics: daily-shape correlation and peak hour, weekday/weekend ratio, step-change and
detrended standard deviation per site; calibration of `daily_amplitude`, `weekend_drop`,
`noise_sd`, `noise_tau_h`. UKPN reports whole-site import as a fraction of the site's
maximum import capacity, so it validates **shape and variability, not the absolute level
and not the IT/cooling split**.

## 3. ESIF (needs data)

Place the ESIF parquet/CSV in `data/raw/esif/`. Tests the temperature sensitivity of cooling
power, the PUE range, and heat reuse vs IT power. ESIF is warm-water liquid cooled
(PUE ≈ 1.03–1.06), so it tests the low-PUE, liquid-cooled end of the model.
