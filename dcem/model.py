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
* Daily cycle: two harmonics in local mean solar time (UTC + longitude/15),
  fitted to UKPN data (R^2 0.99 vs 0.95 for one cosine); a single cosine set by
  ``daily_amplitude``/``peak_hour`` is still available.
* Weekly cycle: Monday-Sunday multipliers from the real day of the week
  (UKPN: Monday slightly below mid-week, weekend lower), not a 168-hour sine.
* Cooling responds to temperature only above a free-cooling threshold T_b
  (UKPN whole-site load is flat below ~12 °C daily mean and rises above it).
* No seasonal term on IT load by default. UKPN data are whole-site meter
  readings (IT + cooling + infrastructure); their winter/summer difference is
  not evidence of seasonal IT demand, and the cooling physics already makes the
  total load seasonal. ``seasonal_amplitude`` is kept as an option (default 0).
* Stochastic variation = AR(1) drift (sd, correlation time) + white noise, so
  that half-hour step changes and multi-hour drifts can both be matched to
  metered data. A single process cannot do both (UKPN).
* PUE input, three modes:
    - ``'reference'`` (default): the PUE you enter is the facility's PUE in
      free-cooling conditions (outdoor T <= T_b) at mean utilisation.
      Climate then moves the annual PUE up or down, so sites can be compared.
    - ``'annual'``: the cooling coefficient is calibrated so that the
      energy-weighted annual PUE (The Green Grid / ISO/IEC 30134-2) for this
      site and year equals the input. Use it when a site's measured annual PUE
      is known. Climate then changes the *timing* of cooling, not the total.
    - ``'legacy'``: the original equations (cooling 0.8(PUE-1)·IT·f(T) with
      f = clip(1 + 0.02(T - 15), 0.7, 1.5), infrastructure 8 % of IT capacity × PUE).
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
    # daily_fourier: (a1, b1, a2, b2), relative to base utilisation, hour h in
    # local mean solar time: S(h) = a1 cos(wh) + b1 sin(wh) + a2 cos(2wh) + b2 sin(2wh),
    # w = 2*pi/24. dow_profile: Monday..Sunday multipliers.
    # enterprise and colocation: calibrated to UKPN 2024 and tested on 2025
    # (validation/validate_demand_ukpn.py). cloud, ai_training, hpc: literature-based
    # starting values, not yet validated.
    "enterprise": dict(daily_amplitude=0.013, peak_hour=13.0, weekend_drop=0.028,
                       noise_sd=0.04381, noise_tau_h=5.336, white_sd=0.00279,
                       daily_fourier=(-0.00658, -0.00786, 0.0029, -0.00136),
                       dow_profile=(1.00491, 1.0095, 1.01154, 1.00638, 1.00574, 0.98211, 0.97982),
                       description="Corporate/enterprise. Calibrated to UKPN 2024 (16 sites), tested on 2025."),
    "colocation": dict(daily_amplitude=0.012, peak_hour=13.0, weekend_drop=0.015,
                       noise_sd=0.02128, noise_tau_h=4.383, white_sd=0.00785,
                       daily_fourier=(-0.00996, -0.00461, 0.00349, -0.00099),
                       dow_profile=(1.00181, 1.00591, 1.00538, 1.0039, 1.00262, 0.99103, 0.98936),
                       description="Multi-tenant colocation. Calibrated to UKPN 2024 (66 sites), tested on 2025."),
    "cloud": dict(daily_amplitude=0.05, peak_hour=15.0, weekend_drop=0.01,
                  noise_sd=0.010, noise_tau_h=12.0, white_sd=0.0,
                  daily_fourier=None, dow_profile=None,
                  description="Hyperscale/cloud: user-driven daily cycle, small weekly effect."),
    "ai_training": dict(daily_amplitude=0.01, peak_hour=14.0, weekend_drop=0.0,
                        noise_sd=0.020, noise_tau_h=48.0, white_sd=0.0,
                        daily_fourier=None, dow_profile=None,
                        description="AI training: high, steady utilisation; job-level drifts."),
    "hpc": dict(daily_amplitude=0.02, peak_hour=14.0, weekend_drop=0.0,
                noise_sd=0.050, noise_tau_h=24.0, white_sd=0.0,
                daily_fourier=None, dow_profile=None,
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
    dc_type: str = "colocation"               # most UK sites (UKPN: 78 of 96)

    # IT load shape (None = take from dc_type preset)
    # Daily cycle: give daily_amplitude/peak_hour (one cosine) to override the
    # preset's two-harmonic shape, or daily_fourier directly.
    daily_amplitude: Optional[float] = None    # absolute utilisation amplitude
    peak_hour: Optional[float] = None          # local mean solar time, 0-24
    daily_fourier: Optional[tuple] = None      # (a1, b1, a2, b2), relative to base
    # Weekly cycle: weekend_drop (Sat/Sun reduced) or a full Mon..Sun profile
    weekend_drop: Optional[float] = None
    dow_profile: Optional[tuple] = None
    # Stochastic variation: AR(1) drift + white noise (utilisation units)
    noise_sd: Optional[float] = None           # stationary sd of the AR(1) part
    noise_tau_h: Optional[float] = None        # correlation time of the AR(1) part (h)
    white_sd: Optional[float] = None           # sd of the uncorrelated part
    seasonal_amplitude: float = 0.0            # off by default (see module notes)
    seasonal_peak_doy: int = 15
    u_min: float = 0.05
    u_max: float = 1.0

    # Server power curve: P_IT = C * (idle + (1 - idle) * u). 0 = linear in u
    # (u is then the IT power fraction, as in the original model).
    idle_fraction: float = 0.0

    # Cooling and infrastructure
    pue_mode: str = "reference"                # 'reference' | 'annual' | 'legacy'
    # Cooling response to outdoor temperature (hourly):
    #   f(T) = 1 + slope_above*max(T - T_b, 0) + slope_below*min(T - T_b, 0)
    # Below T_b the plant is in free cooling and cooling power is ~flat (UKPN).
    cooling_t_base_c: float = 12.0
    cooling_slope_above: float = 0.030         # per °C above T_b (UKPN 2024)
    cooling_slope_below: float = 0.0           # per °C below T_b
    temp_factor_min: float = 0.5
    temp_factor_max: float = 2.0
    infra_share: float = 0.2                   # share of design overhead that is fixed

    # Heat
    it_heat_fraction: float = 0.98
    cooling_heat_fraction: float = 0.10
    recovery_fraction: float = 0.40
    cooling_tech: str = "air"
    source_temp_c: Optional[float] = None      # None = from cooling_tech
    hp_supply_temp_c: Optional[float] = None   # set (e.g. 70) to add a heat pump
    hp_carnot_efficiency: float = 0.5
    hp_capacity_kw: Optional[float] = None     # heat-pump (or heat-exchanger) output limit

    seed: int = 42

    def resolved(self) -> "DCParams":
        """Copy with preset values filled in and inputs checked."""
        if self.dc_type not in DC_TYPES:
            raise ValueError(f"dc_type must be one of {list(DC_TYPES)}")
        preset = DC_TYPES[self.dc_type]
        p = replace(self)
        if not 0.0 < p.base_utilization <= 1.0:
            raise ValueError("base_utilization must be in (0, 1]")
        # daily shape: explicit fourier > explicit cosine > preset fourier > preset cosine
        if p.daily_fourier is None:
            if p.daily_amplitude is None and p.peak_hour is None and preset["daily_fourier"]:
                p.daily_fourier = tuple(preset["daily_fourier"])
            else:
                amp = preset["daily_amplitude"] if p.daily_amplitude is None else p.daily_amplitude
                pk = preset["peak_hour"] if p.peak_hour is None else p.peak_hour
                rel = amp / p.base_utilization
                w = 2 * np.pi * pk / 24.0
                p.daily_fourier = (rel * np.cos(w), rel * np.sin(w), 0.0, 0.0)
        a1, b1 = p.daily_fourier[0], p.daily_fourier[1]
        p.daily_amplitude = float(np.hypot(a1, b1) * p.base_utilization)
        p.peak_hour = float((np.degrees(np.arctan2(b1, a1)) / 15.0) % 24.0)
        # weekly shape: explicit profile > explicit weekend_drop > preset profile > preset drop
        if p.dow_profile is None:
            if p.weekend_drop is None and preset["dow_profile"]:
                p.dow_profile = tuple(preset["dow_profile"])
            else:
                wd = preset["weekend_drop"] if p.weekend_drop is None else p.weekend_drop
                p.dow_profile = (1.0,) * 5 + (1.0 - wd,) * 2
        if len(p.dow_profile) != 7:
            raise ValueError("dow_profile needs 7 values (Monday..Sunday)")
        p.weekend_drop = float(1.0 - np.mean(p.dow_profile[5:]) / np.mean(p.dow_profile[:5]))
        for k in ("noise_sd", "noise_tau_h", "white_sd"):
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

    dow = np.asarray(local.day_of_week)
    w = 2 * np.pi * hour / 24.0
    a1, b1, a2, b2 = p.daily_fourier
    shape = a1 * np.cos(w) + b1 * np.sin(w) + a2 * np.cos(2 * w) + b2 * np.sin(2 * w)
    u = p.base_utilization * np.asarray(p.dow_profile)[dow] * (1.0 + shape)
    if p.seasonal_amplitude:
        doy = np.asarray(local.day_of_year)
        u = u + p.seasonal_amplitude * np.cos(2 * np.pi * (doy - p.seasonal_peak_doy) / 365.25)
    u = u + ar1_noise(len(index), p.noise_sd, p.noise_tau_h, dt_h, rng)
    if p.white_sd:
        u = u + rng.normal(0.0, p.white_sd, len(index))
    return np.clip(u, p.u_min, p.u_max)


def it_power(u: np.ndarray, p: DCParams) -> np.ndarray:
    return p.it_capacity_kw * (p.idle_fraction + (1.0 - p.idle_fraction) * u)


def temperature_factor(t_c: np.ndarray, p: DCParams) -> np.ndarray:
    """Cooling power multiplier: 1 in free cooling (T <= T_b), rising above."""
    t = np.asarray(t_c, dtype=float)
    if p.pue_mode == "legacy":
        return np.clip(1.0 + 0.02 * (t - 15.0), 0.7, 1.5)
    d = t - p.cooling_t_base_c
    f = 1.0 + p.cooling_slope_above * np.maximum(d, 0.0) + p.cooling_slope_below * np.minimum(d, 0.0)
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
        # PUE = target when f(T) = 1 (free cooling, T <= T_b) at mean IT power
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
                     relative_humidity_pct: Optional[np.ndarray] = None,
                     it_kw: Optional[np.ndarray] = None,
                     heat_demand_kw: Optional[np.ndarray] = None
                     ) -> tuple[pd.DataFrame, dict]:
    """
    Run the model on a given UTC time grid and temperature series.

    it_kw           measured or externally modelled IT power (kW per step); replaces
                    the synthetic IT profile ("bring your own IT load")
    heat_demand_kw  district-heating demand (kW per step); limits used heat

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

    if it_kw is None:
        u = utilisation_profile(index, p, longitude, dt_h)
        it_kw = it_power(u, p)
    else:
        it_kw = np.asarray(it_kw, dtype=float)
        if len(it_kw) != len(index) or np.isnan(it_kw).any() or (it_kw <= 0).any():
            raise ValueError("it_kw must be positive, one value per step, no NaN")
        u = it_kw / p.it_capacity_kw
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
    if heat_demand_kw is not None:
        from .heat import apply_heat_demand
        cop = float(df["hp_cop"].iloc[0]) if hp is not None and df["hp_cop"].notna().any() else None
        df = apply_heat_demand(df, heat_demand_kw, dt_h, cop=cop, hp_capacity_kw=p.hp_capacity_kw)
    elif p.hp_capacity_kw is not None and hp is not None:
        warnings.warn("hp_capacity_kw only applies when a heat demand is given")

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
    if "used_heat_kw" in df:
        from .heat import heat_use_summary
        s.update(heat_use_summary(df, dt_h))
    if "delivered_heat_kw" in df:
        s["hp_electricity_mwh"] = mwh("hp_electricity_kw")
        s["delivered_heat_mwh"] = mwh("delivered_heat_kw")
        s["hp_cop"] = float(np.nanmean(df["hp_cop"])) if df["hp_cop"].notna().any() else None
        s["hp_supply_temp_c"] = p.hp_supply_temp_c
    return s
