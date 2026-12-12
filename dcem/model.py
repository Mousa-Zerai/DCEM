"""
DCEM core model: an energy-balance structure (IT, cooling, infrastructure, PUE,
heat) with an IT load profile and cooling response calibrated to metered data.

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

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

# ── Workload presets ────────────────────────────────────────────────────────
# Shape parameters of the IT utilisation profile for each workload type.
DC_TYPES: dict[str, dict] = {
    # daily_fourier: (a1, b1, a2, b2), relative to base utilisation, hour h in
    # local mean solar time: S(h) = a1 cos(wh) + b1 sin(wh) + a2 cos(2wh) + b2 sin(2wh),
    # w = 2*pi/24. dow_profile: Monday..Sunday multipliers.
    # enterprise and colocation: calibrated to UKPN 2024 and tested on 2025
    # (validation/validate_demand_ukpn.py). cloud, ai_training, hpc: literature-based
    # starting values, not yet validated.
    "enterprise": dict(daily_amplitude=0.013, peak_hour=13.0, weekend_drop=0.028,
                       noise_sd=0.04242, noise_tau_h=5.336, white_sd=0.00268,
                       daily_fourier=(-0.00596, -0.00817, 0.00266, -0.00119),
                       dow_profile=(1.00474, 1.0092, 1.01118, 1.00617, 1.00557, 0.98268, 0.98047),
                       description="Enterprise. Calibrated to UKPN 2024 (16 sites), tested on 2025."),
    "colocation": dict(daily_amplitude=0.012, peak_hour=13.0, weekend_drop=0.015,
                       noise_sd=0.0206, noise_tau_h=4.38, white_sd=0.00759,
                       daily_fourier=(-0.00929, -0.00495, 0.00325, -0.00085),
                       dow_profile=(1.00174, 1.00573, 1.00521, 1.00377, 1.00254, 0.99131, 0.98969),
                       description="Colocation. Calibrated to UKPN 2024 (66 sites), tested on 2025."),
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
    # Site-to-site spread: the 25th ('low') and 75th ('high') percentile UKPN sites of each
    # type (2024), from validation/validate_demand_ukpn.py:calibrate_spread. 'median' is the
    # preset itself. shape_scale multiplies the daily cycle; noise values replace the preset's.
DC_VARIABILITY: dict[str, dict] = {
    "enterprise": {
        "low": {"noise_sd": 0.02227, "noise_tau_h": 3.937, "white_sd": 0.00405, "shape_scale": 0.87},
        "high": {"noise_sd": 0.06846, "noise_tau_h": 12.87, "white_sd": 0.0279, "shape_scale": 1.657},
    },
    "colocation": {
        "low": {"noise_sd": 0.01463, "noise_tau_h": 1.185, "white_sd": 0.0, "shape_scale": 0.751},
        "high": {"noise_sd": 0.04348, "noise_tau_h": 10.595, "white_sd": 0.01692, "shape_scale": 1.572},
    },
}

# Step length (h) on which white_sd is defined: the UKPN half-hourly settlement period.
WHITE_NOISE_REF_STEP_H = 0.5

COOLING_TECH = {
    # typical temperature at which waste heat is available (°C)
    "air": 25.0,        # chilled-water return / hot aisle (H&M Stockholm ~20 °C, Meta Odense 27 °C)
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
    # site-to-site spread for calibrated presets: 'median' (default), 'low' or 'high'
    # = the 25th / 75th percentile UKPN site of the type (variability and daily swing)
    variability: str = "median"
    # IT load shape (None = take from dc_type preset)
    # Daily cycle: give daily_amplitude/peak_hour (one cosine) to override the
    # preset's two-harmonic shape, or daily_fourier directly.
    daily_amplitude: float | None = None    # absolute utilisation amplitude
    peak_hour: float | None = None          # local mean solar time, 0-24
    daily_fourier: tuple | None = None      # (a1, b1, a2, b2), relative to base
    # Weekly cycle: weekend_drop (Sat/Sun reduced) or a full Mon..Sun profile
    weekend_drop: float | None = None
    dow_profile: tuple | None = None
    # Stochastic variation: AR(1) drift + white noise (utilisation units)
    noise_sd: float | None = None           # stationary sd of the AR(1) part
    noise_tau_h: float | None = None        # correlation time of the AR(1) part (h)
    white_sd: float | None = None           # sd of the uncorrelated part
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
    cooling_slope_above: float = 0.027         # per °C above T_b (UKPN 2024, site-weighted)
    cooling_slope_below: float = 0.0           # per °C below T_b
    temp_factor_min: float = 0.5
    temp_factor_max: float = 2.0
    infra_share: float = 0.2                   # fixed share of the PUE overhead at mean load

    # Heat. it_heat_fraction: by energy conservation essentially all IT electricity
    # is dissipated as heat in the data hall (no net work leaves the building).
    # cooling_heat_fraction: share of cooling electricity (fans and pumps inside the
    # captured loop) that adds to the recoverable stream; assumption, range 0-0.3.
    # recovery_fraction: share of that heat captured for reuse; a design assumption,
    # ~0.3-0.5 for retrofitted air-cooled sites, higher for liquid cooling. Set per site.
    it_heat_fraction: float = 1.0
    cooling_heat_fraction: float = 0.10
    recovery_fraction: float = 0.40
    cooling_tech: str = "air"
    source_temp_c: float | None = None      # None = from cooling_tech
    hp_supply_temp_c: float | None = None   # set (e.g. 70) to add a heat pump
    # weather-compensated supply temperature: (T_out_cold, T_sup_cold, T_out_warm,
    # T_sup_warm), linear in between, flat outside; e.g. (-5, 80, 15, 65). Overrides
    # hp_supply_temp_c, so COP varies with outdoor temperature.
    hp_supply_curve: tuple | None = None
    hp_carnot_efficiency: float = 0.5
    hp_capacity_kw: float | None = None     # heat-pump (or heat-exchanger) output limit

    seed: int = 42

    def resolved(self) -> DCParams:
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
        # site-to-site spread: 'low' / 'high' = 25th / 75th percentile UKPN site
        if p.variability not in ("median", "low", "high"):
            raise ValueError("variability must be 'median', 'low' or 'high'")
        spread = None
        if p.variability != "median":
            spread = DC_VARIABILITY.get(p.dc_type, {}).get(p.variability)
            if spread is None:
                raise ValueError(f"variability='{p.variability}' is only available for "
                                 f"{sorted(DC_VARIABILITY)} (calibrated presets)")
        own_shape = (self.daily_fourier is not None or self.daily_amplitude is not None
                     or self.peak_hour is not None)
        if spread and not own_shape:
            p.daily_fourier = tuple(v * spread["shape_scale"] for v in p.daily_fourier)
            a1, b1 = p.daily_fourier[0], p.daily_fourier[1]
            p.daily_amplitude = float(np.hypot(a1, b1) * p.base_utilization)
        for k in ("noise_sd", "noise_tau_h", "white_sd"):
            if getattr(p, k) is None:
                setattr(p, k, spread[k] if spread else preset[k])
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
    if not 0.0 < p.it_heat_fraction <= 1.0:
        raise ValueError("it_heat_fraction must be in (0, 1]")
    if not 0.0 <= p.cooling_heat_fraction <= 1.0:
        raise ValueError("cooling_heat_fraction must be in [0, 1]")
    if not 0.0 < p.hp_carnot_efficiency <= 1.0:
        raise ValueError("hp_carnot_efficiency must be in (0, 1]")
    if p.hp_capacity_kw is not None and p.hp_capacity_kw <= 0:
        raise ValueError("hp_capacity_kw must be > 0")
    if not 0.0 <= p.u_min < p.u_max <= 1.0:
        raise ValueError("need 0 <= u_min < u_max <= 1")
    if p.hp_supply_curve is not None:
        if len(p.hp_supply_curve) != 4:
            raise ValueError("hp_supply_curve needs 4 values: (T_out_cold, T_sup_cold, "
                             "T_out_warm, T_sup_warm)")
        t_cold, _, t_warm, _ = p.hp_supply_curve
        if not t_cold < t_warm:
            raise ValueError("hp_supply_curve: T_out_cold must be below T_out_warm")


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
                        dt_h: float | None = None) -> np.ndarray:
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
        # white_sd is calibrated on half-hourly means (UKPN); a mean over a step of
        # dt_h hours averages 2*dt_h independent half-hours, so its sd scales with
        # sqrt(0.5/dt_h). Without this, hourly runs would carry the half-hourly noise.
        sd = p.white_sd * np.sqrt(WHITE_NOISE_REF_STEP_H / dt_h)
        u = u + rng.normal(0.0, sd, len(index))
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

    # Infrastructure (UPS losses, lighting, security) is a fixed power, sized as a
    # share of the PUE overhead at the site's mean IT load. Sizing it from full
    # capacity instead would let it consume the whole overhead at low utilisation
    # (UK sites run at ~20-30 % of import capacity) and switch cooling off.
    it_mean = float(it_kw.mean())
    infra_kw = p.infra_share * (p.pue - 1.0) * it_mean
    if p.pue_mode == "reference":
        # PUE = target when f(T) = 1 (free cooling, T <= T_b) at mean IT power
        k = (1.0 - p.infra_share) * (p.pue - 1.0)
        return k * it_kw * f, np.full(n, infra_kw), {"cooling_coefficient": k}

    target_overhead = (p.pue - 1.0) * it_kw.sum()
    cool_budget = target_overhead - infra_kw * n          # = (1 - infra_share) x overhead
    k = cool_budget / float((it_kw * f).sum()) if (it_kw * f).sum() > 0 else 0.0
    cool = k * it_kw * f
    infra = np.full(n, infra_kw)
    return cool, infra, {"cooling_coefficient": k}


def supply_temperature(p: DCParams, outdoor_temp_c=None):
    """Network supply temperature per step (°C), or None without a heat pump."""
    if p.hp_supply_curve is not None:
        if outdoor_temp_c is None:
            raise ValueError("hp_supply_curve needs the outdoor temperature")
        t_cold, s_cold, t_warm, s_warm = p.hp_supply_curve
        return np.interp(np.asarray(outdoor_temp_c, float), [t_cold, t_warm], [s_cold, s_warm])
    if p.hp_supply_temp_c is not None:
        n = 1 if outdoor_temp_c is None else len(outdoor_temp_c)
        return np.full(n, float(p.hp_supply_temp_c))
    return None


def heat_pump_cop(t_sup, p: DCParams) -> np.ndarray:
    """COP per step; +inf where no lift is needed (direct use)."""
    t_sup = np.asarray(t_sup, float)
    lift = t_sup - p.source_temp_c
    with np.errstate(divide="ignore", invalid="ignore"):
        cop = p.hp_carnot_efficiency * (t_sup + 273.15) / lift
    return np.where(lift > 0, np.clip(cop, 1.5, 8.0), np.inf)


def heat_pump(rec_kw: np.ndarray, p: DCParams, outdoor_temp_c=None):
    """Optional upgrade of recovered heat to the network supply temperature."""
    t_sup = supply_temperature(p, outdoor_temp_c)
    if t_sup is None:
        return None
    if len(t_sup) == 1 and len(rec_kw) > 1:
        t_sup = np.full(len(rec_kw), t_sup[0])
    cop = heat_pump_cop(t_sup, p)
    lifted = np.isfinite(cop)
    safe = np.where(lifted, cop, 2.0)
    delivered = np.where(lifted, rec_kw * safe / (safe - 1.0), rec_kw)
    if p.hp_capacity_kw is not None:            # the heat pump cannot deliver more
        delivered = np.minimum(delivered, p.hp_capacity_kw)
    elec = np.where(lifted, delivered / safe, 0.0)
    return {"hp_supply_temp_c": t_sup,
            "hp_cop": np.where(lifted, cop, np.nan),
            "hp_electricity_kw": elec,
            "delivered_heat_kw": delivered}


# ── Main simulation ─────────────────────────────────────────────────────────

def simulate_profile(index: pd.DatetimeIndex, outdoor_temp_c: np.ndarray,
                     params: DCParams, longitude: float = 0.0,
                     relative_humidity_pct: np.ndarray | None = None,
                     it_kw: np.ndarray | None = None,
                     heat_demand_kw: np.ndarray | None = None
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
    hp = heat_pump(rec_kw, p, t)
    if hp is not None:
        for k, v in hp.items():
            df[k] = v
        df["total_load_with_hp_kw"] = total_kw + hp["hp_electricity_kw"]
    if heat_demand_kw is not None:
        from .heat import apply_heat_demand
        cop = None if hp is None else np.where(np.isnan(hp["hp_cop"]), np.inf, hp["hp_cop"])
        df = apply_heat_demand(df, heat_demand_kw, dt_h, cop=cop, hp_capacity_kw=p.hp_capacity_kw)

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
        e = df["hp_electricity_kw"].sum()
        # seasonal COP = heat delivered / electricity used (over lifted steps)
        lifted = df["hp_cop"].notna()
        s["hp_cop"] = float(df.loc[lifted, "delivered_heat_kw"].sum() / e) if e > 0 else None
        s["hp_supply_temp_c"] = float(df["hp_supply_temp_c"].mean())
    s.update(reuse_kpis(s))
    return s


def reuse_kpis(s: dict) -> dict:
    """
    Energy-reuse KPIs from an annual summary.

    ERF (ISO/IEC 30134-6, EU Delegated Regulation 2024/1364): reused energy / total
    data-centre energy. ERE (The Green Grid): (total - reused) / IT energy.
    The data-centre boundary is the facility meter (``total_load_kw``); the heat
    pump is on the network side (as in Odense and Stockholm), so the reused energy
    is the data-centre heat taken by the network, ``source_heat_used``.
    Without a heat demand only the potential is known: ``erf_potential`` counts all
    recoverable heat as reused (an upper bound).
    """
    tot, it = s["total_energy_mwh"], s["it_energy_mwh"]
    out = {"erf_potential": s["recoverable_heat_mwh"] / tot if tot > 0 else np.nan}
    if "source_heat_used_mwh" in s:
        reused = s["source_heat_used_mwh"]
        out["erf"] = reused / tot if tot > 0 else np.nan
        out["ere"] = (tot - reused) / it if it > 0 else np.nan
    return out
