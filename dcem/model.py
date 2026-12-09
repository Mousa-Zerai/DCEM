"""
DCEM core physics.

Chain evaluated at every time step (UTC):

    utilisation u(t) → IT power → cooling power (outdoor temperature) →
    infrastructure → total power and PUE → waste heat → recoverable heat →
    (optional) heat-pump upgrade to network temperature.

All power and heat columns are mean rates over the step in kW; multiply by the
step length in hours to get kWh.

Notes on choices that differ from the 2024/25 script (``legacy/``)
------------------------------------------------------------------
* Daily cycle uses an explicit ``peak_hour`` in local mean solar time
  (UTC + longitude/15), instead of a phase constant. The 2025 UKPN validation
  found a 14:00 peak for UK data centres, which is the default.
* Weekly cycle uses the real day of the week (weekend reduction), not a
  168-hour sine that started on 1 January.
* No seasonal term on IT load by default. UKPN data are whole-site meter
  readings (IT + cooling + infrastructure); their winter/summer difference is
  not evidence of seasonal IT demand, and the cooling physics already makes the
  total load seasonal. ``seasonal_amplitude`` is kept as an option (default 0).
* Stochastic variation is an AR(1) process with a stationary standard deviation
  and a correlation time, so that step-to-step changes and slower drifts can be
  matched to metered data at any time step. Independent white noise cannot do
  both.
* PUE input, three modes:
    - ``'reference'`` (default): the PUE you enter is the facility's PUE at the
      reference outdoor temperature (``t_ref_c``, 15 °C) and mean utilisation.
      Climate then moves the annual PUE up or down, so sites can be compared.
    - ``'annual'``: the cooling coefficient is calibrated so that the
      energy-weighted annual PUE (The Green Grid / ISO/IEC 30134-2) for this
      site and year equals the input. Use it when a site's measured annual PUE
      is known. Climate then changes the *timing* of cooling, not the total.
    - ``'legacy'``: the original equations (cooling 0.8(PUE-1)·IT·f(T),
      infrastructure 8 % of IT capacity × PUE).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, asdict, replace
from typing import Optional

import numpy as np
import pandas as pd

# ── Workload presets ────────────────────────────────────────────────────────
# Shape parameters of the IT utilisation profile. These are starting values
# chosen from the literature and the UKPN validation (enterprise); they are
# meant to be checked against data for each type (see validation/).
DC_TYPES: dict[str, dict] = {
    "enterprise": dict(daily_amplitude=0.07, peak_hour=14.0, weekend_drop=0.035,
                       noise_sd=0.015, noise_tau_h=11.0,
                       description="Corporate/enterprise: business-hours peak, "
                                   "weekend dip. Calibrated to UKPN 2024."),
    "colocation": dict(daily_amplitude=0.03, peak_hour=14.0, weekend_drop=0.01,
                       noise_sd=0.010, noise_tau_h=24.0,
                       description="Multi-tenant colocation: flatter aggregate load."),
    "cloud": dict(daily_amplitude=0.05, peak_hour=15.0, weekend_drop=0.01,
                  noise_sd=0.010, noise_tau_h=12.0,
                  description="Hyperscale/cloud: user-driven daily cycle, small weekly effect."),
    "ai_training": dict(daily_amplitude=0.01, peak_hour=14.0, weekend_drop=0.0,
                        noise_sd=0.020, noise_tau_h=48.0,
                        description="AI training: high, steady utilisation; job-level drifts."),
    "hpc": dict(daily_amplitude=0.02, peak_hour=14.0, weekend_drop=0.0,
                noise_sd=0.050, noise_tau_h=24.0,
                description="Academic HPC: queue-driven, more variable."),
}

COOLING_TECH = {
    # typical temperature at which waste heat is available (°C)
    "air": 30.0,        # hot-aisle / return air
    "liquid": 45.0,     # warm-water direct liquid cooling
    "immersion": 50.0,
}


@dataclass
class DCParams:
    """All model parameters. Defaults reproduce the validated 2025 setup."""

    # Facility
    it_capacity_kw: float = 500.0
    pue: float = 1.4
    base_utilization: float = 0.65
    dc_type: str = "enterprise"

    # IT load shape (None = take from dc_type preset)
    daily_amplitude: Optional[float] = None
    peak_hour: Optional[float] = None          # local mean solar time, 0-24
    weekend_drop: Optional[float] = None       # relative reduction on Sat/Sun
    noise_sd: Optional[float] = None           # stationary sd of utilisation noise
    noise_tau_h: Optional[float] = None        # correlation time of noise (h)
    seasonal_amplitude: float = 0.0            # off by default (see module notes)
    seasonal_peak_doy: int = 15
    u_min: float = 0.05
    u_max: float = 1.0

    # Server power curve: P_IT = C * (idle + (1 - idle) * u). 0 = linear in u
    # (u is then the IT power fraction, as in the original model).
    idle_fraction: float = 0.0

    # Cooling and infrastructure
    pue_mode: str = "reference"                # 'reference' | 'annual' | 'legacy'
    temp_sensitivity: float = 0.02             # per °C above t_ref
    t_ref_c: float = 15.0
    temp_factor_min: float = 0.7
    temp_factor_max: float = 1.5
    infra_share: float = 0.2                   # share of design overhead that is fixed

    # Heat
    it_heat_fraction: float = 0.98
    cooling_heat_fraction: float = 0.10
    recovery_fraction: float = 0.40
    cooling_tech: str = "air"
    source_temp_c: Optional[float] = None      # None = from cooling_tech
    hp_supply_temp_c: Optional[float] = None   # set (e.g. 70) to add a heat pump
    hp_carnot_efficiency: float = 0.5

    seed: int = 42

    def resolved(self) -> "DCParams":
        """Copy with preset values filled in and inputs checked."""
        if self.dc_type not in DC_TYPES:
            raise ValueError(f"dc_type must be one of {list(DC_TYPES)}")
        preset = DC_TYPES[self.dc_type]
        p = replace(self)
        for k in ("daily_amplitude", "peak_hour", "weekend_drop", "noise_sd", "noise_tau_h"):
            if getattr(p, k) is None:
                setattr(p, k, preset[k])
        if p.source_temp_c is None:
            if p.cooling_tech not in COOLING_TECH:
                raise ValueError(f"cooling_tech must be one of {list(COOLING_TECH)}")
            p.source_temp_c = COOLING_TECH[p.cooling_tech]
        _check(p)
        return p

    def to_dict(self) -> dict:
        return asdict(self)


def _check(p: DCParams) -> None:
    if p.it_capacity_kw <= 0:
        raise ValueError("it_capacity_kw must be > 0")
    if not 1.0 <= p.pue <= 3.0:
        raise ValueError("pue must be between 1.0 and 3.0")
    if not 0.0 < p.base_utilization <= 1.0:
        raise ValueError("base_utilization must be in (0, 1]")
    if not 0.0 <= p.idle_fraction < 1.0:
        raise ValueError("idle_fraction must be in [0, 1)")
    if not 0.0 <= p.recovery_fraction <= 1.0:
        raise ValueError("recovery_fraction must be in [0, 1]")
    if p.pue_mode not in ("reference", "annual", "legacy"):
        raise ValueError("pue_mode must be 'reference', 'annual' or 'legacy'")
    if not 0.0 <= p.infra_share < 1.0:
        raise ValueError("infra_share must be in [0, 1)")


# ── Building blocks ─────────────────────────────────────────────────────────

def ar1_noise(n: int, sd: float, tau_h: float, dt_h: float,
              rng: np.random.Generator) -> np.ndarray:
    """Stationary AR(1) series with standard deviation ``sd`` and e-folding time ``tau_h``."""
    if sd <= 0 or n == 0:
        return np.zeros(n)
    phi = float(np.exp(-dt_h / tau_h)) if tau_h > 0 else 0.0
    e = rng.normal(0.0, sd * np.sqrt(1.0 - phi ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, sd)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def utilisation_profile(index: pd.DatetimeIndex, p: DCParams, longitude: float = 0.0,
                        dt_h: Optional[float] = None) -> np.ndarray:
    """IT utilisation u(t) on a UTC index. ``p`` must be resolved."""
    if dt_h is None:
        dt_h = (index[1] - index[0]) / pd.Timedelta(hours=1) if len(index) > 1 else 1.0
    rng = np.random.default_rng(p.seed)
    # local mean solar time: UTC shifted by longitude/15 h
    local = index + pd.to_timedelta(longitude / 15.0, unit="h")
    # use the middle of each step for the daily cycle
    hour = (np.asarray(local.hour) + np.asarray(local.minute) / 60.0 + dt_h / 2.0) % 24.0
    weekend = np.asarray(local.day_of_week) >= 5

    u = np.full(len(index), p.base_utilization, dtype=float)
    u = u * np.where(weekend, 1.0 - p.weekend_drop, 1.0)
    u = u + p.daily_amplitude * np.cos(2 * np.pi * (hour - p.peak_hour) / 24.0)
    if p.seasonal_amplitude:
        doy = np.asarray(local.day_of_year)
        u = u + p.seasonal_amplitude * np.cos(2 * np.pi * (doy - p.seasonal_peak_doy) / 365.25)
    u = u + ar1_noise(len(index), p.noise_sd, p.noise_tau_h, dt_h, rng)
    return np.clip(u, p.u_min, p.u_max)


def it_power(u: np.ndarray, p: DCParams) -> np.ndarray:
    return p.it_capacity_kw * (p.idle_fraction + (1.0 - p.idle_fraction) * u)


def temperature_factor(t_c: np.ndarray, p: DCParams) -> np.ndarray:
    f = 1.0 + p.temp_sensitivity * (np.asarray(t_c, dtype=float) - p.t_ref_c)
    return np.clip(f, p.temp_factor_min, p.temp_factor_max)


def cooling_and_infra(it_kw: np.ndarray, t_c: np.ndarray, p: DCParams):
    """Return (cooling_kw, infrastructure_kw, info)."""
    f = temperature_factor(t_c, p)
    n = len(it_kw)
    if p.pue_mode == "legacy":
        cool = 0.8 * (p.pue - 1.0) * it_kw * f
        infra = np.full(n, 0.08 * p.it_capacity_kw * p.pue)
        return cool, infra, {"cooling_coefficient": 0.8 * (p.pue - 1.0)}

    infra_kw = p.infra_share * (p.pue - 1.0) * p.it_capacity_kw
    if p.pue_mode == "reference":
        # PUE = target when f(T) = 1 (T = t_ref) at mean IT power
        it_mean = float(it_kw.mean())
        k = (p.pue - 1.0) - infra_kw / it_mean
        if k < 0:
            warnings.warn("Fixed infrastructure exceeds the PUE overhead at mean "
                          "load; infrastructure reduced so the reference PUE holds.")
            infra_kw, k = (p.pue - 1.0) * it_mean, 0.0
        return k * it_kw * f, np.full(n, infra_kw), {"cooling_coefficient": k}

    target_overhead = (p.pue - 1.0) * it_kw.sum()
    cool_budget = target_overhead - infra_kw * n
    if cool_budget < 0:
        warnings.warn("Fixed infrastructure exceeds the PUE overhead at this "
                      "utilisation; infrastructure reduced so PUE can be met.")
        infra_kw = target_overhead / n
        cool_budget = 0.0
    k = cool_budget / float((it_kw * f).sum()) if (it_kw * f).sum() > 0 else 0.0
    cool = k * it_kw * f
    infra = np.full(n, infra_kw)
    return cool, infra, {"cooling_coefficient": k}


def heat_pump(rec_kw: np.ndarray, p: DCParams):
    """Optional upgrade of recovered heat to ``hp_supply_temp_c``."""
    if p.hp_supply_temp_c is None:
        return None
    t_src, t_sup = p.source_temp_c, p.hp_supply_temp_c
    if t_sup <= t_src:   # direct use: no lift needed
        cop = np.inf
        return {"hp_cop": np.full(len(rec_kw), np.nan),
                "hp_electricity_kw": np.zeros(len(rec_kw)),
                "delivered_heat_kw": rec_kw.copy()}
    cop = p.hp_carnot_efficiency * (t_sup + 273.15) / (t_sup - t_src)
    cop = float(np.clip(cop, 1.5, 8.0))
    elec = rec_kw / (cop - 1.0)
    return {"hp_cop": np.full(len(rec_kw), cop),
            "hp_electricity_kw": elec,
            "delivered_heat_kw": rec_kw + elec}


# ── Main simulation ─────────────────────────────────────────────────────────

def simulate_profile(index: pd.DatetimeIndex, outdoor_temp_c: np.ndarray,
                     params: DCParams, longitude: float = 0.0,
                     relative_humidity_pct: Optional[np.ndarray] = None
                     ) -> tuple[pd.DataFrame, dict]:
    """
    Run the model on a given UTC time grid and temperature series.

    Returns (DataFrame, info). Use :func:`dcem.simulate` for the full workflow
    with weather download.
    """
    p = params.resolved()
    t = np.asarray(outdoor_temp_c, dtype=float)
    if len(t) != len(index):
        raise ValueError("outdoor_temp_c must have one value per time step")
    if np.isnan(t).any():
        raise ValueError("outdoor temperature contains NaN")
    dt_h = (index[1] - index[0]) / pd.Timedelta(hours=1) if len(index) > 1 else 1.0

    u = utilisation_profile(index, p, longitude, dt_h)
    it_kw = it_power(u, p)
    cool_kw, infra_kw, info = cooling_and_infra(it_kw, t, p)
    total_kw = it_kw + cool_kw + infra_kw
    waste_kw = p.it_heat_fraction * it_kw + p.cooling_heat_fraction * cool_kw
    rec_kw = p.recovery_fraction * waste_kw

    df = pd.DataFrame({
        "datetime": index,
        "time_h": np.arange(len(index)) * dt_h,
        "utilisation": u,
        "it_load_kw": it_kw,
        "cooling_load_kw": cool_kw,
        "infrastructure_kw": infra_kw,
        "total_load_kw": total_kw,
        "outdoor_temp_c": t,
        "waste_heat_kw": waste_kw,
        "recoverable_heat_kw": rec_kw,
        "actual_pue": total_kw / it_kw,
    })
    if relative_humidity_pct is not None:
        df.insert(df.columns.get_loc("outdoor_temp_c") + 1, "relative_humidity_pct",
                  np.asarray(relative_humidity_pct, dtype=float))
    hp = heat_pump(rec_kw, p)
    if hp is not None:
        for k, v in hp.items():
            df[k] = v
        df["total_load_with_hp_kw"] = total_kw + hp["hp_electricity_kw"]

    info.update({"timestep_hours": dt_h, "params": p.to_dict()})
    return df, info


def annual_summary(df: pd.DataFrame, params: DCParams, dt_h: float) -> dict:
    """Energy totals and headline metrics for one simulated year."""
    p = params.resolved()
    mwh = lambda col: float(df[col].sum() * dt_h / 1000.0)   # noqa: E731
    it, cool, inf, tot = (mwh(c) for c in ("it_load_kw", "cooling_load_kw",
                                            "infrastructure_kw", "total_load_kw"))
    s = {
        "hours": float(len(df) * dt_h),
        "it_energy_mwh": it,
        "cooling_energy_mwh": cool,
        "infrastructure_energy_mwh": inf,
        "total_energy_mwh": tot,
        "annual_pue": tot / it,
        "mean_instantaneous_pue": float(df["actual_pue"].mean()),
        "min_pue": float(df["actual_pue"].min()),
        "max_pue": float(df["actual_pue"].max()),
        "mean_it_kw": float(df["it_load_kw"].mean()),
        "mean_total_kw": float(df["total_load_kw"].mean()),
        "peak_total_kw": float(df["total_load_kw"].max()),
        "load_factor": float(df["total_load_kw"].mean() / df["total_load_kw"].max()),
        "mean_utilisation": float(df["utilisation"].mean()),
        "mean_temp_c": float(df["outdoor_temp_c"].mean()),
        "min_temp_c": float(df["outdoor_temp_c"].min()),
        "max_temp_c": float(df["outdoor_temp_c"].max()),
        "waste_heat_mwh": mwh("waste_heat_kw"),
        "recoverable_heat_mwh": mwh("recoverable_heat_kw"),
        "mean_recoverable_kw": float(df["recoverable_heat_kw"].mean()),
        "peak_recoverable_kw": float(df["recoverable_heat_kw"].max()),
        "heat_source_temp_c": p.source_temp_c,
    }
    if "delivered_heat_kw" in df:
        s["hp_electricity_mwh"] = mwh("hp_electricity_kw")
        s["delivered_heat_mwh"] = mwh("delivered_heat_kw")
        s["hp_cop"] = float(np.nanmean(df["hp_cop"])) if df["hp_cop"].notna().any() else None
        s["hp_supply_temp_c"] = p.hp_supply_temp_c
    return s
