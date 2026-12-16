# DCEM parameters: defaults, ranges and evidence

Every number DCEM uses, where it comes from, and how much to trust it. "Status" says
how each value was set:

- **calibrated**: fitted to UKPN metered data (2024) and tested on other sites and 2025;
- **design input**: describes *your* site; set it if you know it;
- **assumption**: a physically reasonable value with no site-level data behind it yet;
- **literature**: taken from published values, not yet validated by DCEM.

The "range" column is the range used in the global sensitivity analysis
(`validation/sensitivity_analysis.py`), chosen to cover real sites.

## Facility and load

| Parameter | Default | Range | Status | Evidence and notes |
|---|---|---|---|---|
| `it_capacity_kw` | 500 | any | design input | Outputs scale linearly with it. |
| `pue` (reference mode) | 1.4 | 1.15–1.70 | design input | PUE in free cooling (outdoor ≤ 12 °C) at mean load. EU 2024 reporting: national averages 1.15–1.66, EU mean 1.36 (COM(2026) 500). Uptime Institute global annual mean 1.52 (2026 survey; 1.54 in 2025). The annual PUE DCEM returns is higher than the reference value in warm climates. |
| `base_utilization` | 0.65 | 0.25–0.85 | design input | Mean IT power / IT capacity (an IT *power* fraction, not CPU utilisation). Real sites are often well below design load: the German data-centre register (2026) shows sites using ~35 % of their capacity on average; UKPN import ratios are 0.2–0.3 of import capacity. Use 0.3–0.5 for a typical existing site, 0.65–0.85 for a mature, well-filled one. |
| `dc_type` | colocation | 5 types | calibrated (colocation, enterprise); literature (cloud, ai_training, hpc) | UKPN: 66 colocation and 16 enterprise sites after cleaning. |
| `variability` | median | low / median / high | calibrated | 25th / 75th percentile UKPN site (noise and daily swing). |
| `daily_fourier`, `dow_profile` | preset | – | calibrated | UKPN 2024 median curve; two harmonics, R² 0.99. |
| `noise_sd`, `noise_tau_h`, `white_sd` | preset | – | calibrated | UKPN half-hourly residuals. `white_sd` is defined on half-hour means and scaled by √(0.5/Δt) for other steps. |
| `idle_fraction` | 0 | 0–0.5 | assumption | 0 = utilisation is already an IT power fraction. |

## Cooling and infrastructure

| Parameter | Default | Range | Status | Evidence and notes |
|---|---|---|---|---|
| `cooling_t_base_c` | 12 °C | 8–16 °C | calibrated | Hinge in UKPN whole-site load vs daily-mean temperature. Applied to hourly temperature in the model; the slope is calibrated through the same daily pipeline, so the two are consistent. ESIF (sub-metered, liquid cooled, cooling towers), 2017–22: a weak hinge at 11 °C wet-bulb (5–95 % 10–13.5 °C; 15.5 °C dry-bulb), consistent with 12 °C, but weather explains only 7 % of its hourly overhead; none identifiable in 2024–25. |
| `cooling_slope_above` | 0.027 /°C | 0.010–0.050 | calibrated | UKPN 2024. Poorly constrained year to year (cross-validation error −40 % to +110 %), hence the wide range. |
| `infra_share` | 0.2 | 0.1–0.3 | assumption | UPS losses, lighting and security as a share of the overhead at mean load. |
| `pue_mode` | reference | – | – | `annual` when the site's measured annual PUE is known. |

## Heat

| Parameter | Default | Range | Status | Evidence and notes |
|---|---|---|---|---|
| `it_heat_fraction` | 1.0 | – | physics | All IT electricity ends as heat in the data hall. |
| `cooling_heat_fraction` | 0.10 | 0–0.3 | assumption | Fans and pumps inside the captured loop. |
| `recovery_fraction` | 0.40 | 0.3–0.9 | assumption (largest heat uncertainty) | Share of waste heat captured for reuse. It mixes two things: how much heat reaches a water loop (high for chilled-water and liquid-cooled sites) and how much of it the heat pump and connection are sized to take. Retrofitted air-cooled sites with part-sized heat pumps sit near 0.3–0.5; chilled-water sites with full-sized heat pumps can approach 0.9. Set it from the site design. It is heat *available*; heat actually *used* depends on the network (`source_heat_used_kw`, ERF). Measured at ESIF (liquid cooled, building heat only): 2–13 % of IT energy *used* in 2017–22 (mean 5.8 %), none recorded after 2023 (validation README §3). This is heat used, not heat recoverable, so it does not set this parameter. |
| `source_temp_c` / `cooling_tech` | 25 °C (air) | 18–32 °C | literature | H&M Stockholm ~20 °C, Meta Odense 27 → 15 °C; liquid 45 °C, immersion 50 °C. |
| `hp_carnot_efficiency` | 0.5 | 0.4–0.6 | literature | Large district-heating heat pumps. |
| `hp_supply_temp_c` / `hp_supply_curve` | none | – | design input | E.g. (−5, 80, 15, 65) for a 3rd-generation network. |
| `hp_capacity_kw` | none | – | design input | Caps heat delivered to the network (with or without a demand series). |

## District-heating demand (screening generator)

| Parameter | Default | Range | Status | Evidence and notes |
|---|---|---|---|---|
| `heat_demand_mwh` | – | 20–120 GWh (10 MW case) | design input | The ratio of network demand to recoverable heat is the main driver of how much heat is used (sensitivity analysis). Pass a real demand series (`heat_demand=`) for VHP studies. |
| `heat_base_temp_c` | 15.5 °C | 14–17 °C | literature | UK degree-day convention. |
| `dhw_share` | 0.15 | 0.10–0.30 | assumption | Domestic hot water share of annual demand. |

## Energy-reuse KPIs

`summary["erf"]` is the Energy Reuse Factor (ISO/IEC 30134-6; the KPI EU data centres
report under Delegated Regulation 2024/1364): data-centre heat taken by the network divided
by the facility's total energy. `summary["ere"]` is The Green Grid's Energy Reuse
Effectiveness, (total − reused) / IT. The heat pump is counted on the network side, so its
electricity is not in the data centre's energy and the reused energy is the source heat
(`source_heat_used_mwh`), not the heat delivered at network temperature. Without a heat
demand only `erf_potential` (all recoverable heat counted as reused, an upper bound) is
reported. For scale: EU data centres reported reusing ~1.8 % of their heat in the first
reporting period (67 of ~770 reporting sites reused any).
