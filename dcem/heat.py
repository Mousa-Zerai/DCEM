"""
District-heating side: heat demand and how much recovered heat is actually used.

Without a demand limit every kWh of recoverable heat is counted as useful, which
overstates heat reuse in summer, when space-heating demand is low. Schemes in
operation confirm this: Fortum reports that only about 75 % of the waste heat from
Microsoft's Espoo data centres is used over a year because summer heat demand is
very low. This module limits used heat to the network's demand in every time step.

Two ways to give the network's demand
-------------------------------------
1. Your own series (recommended for VHP studies): kW per time step, e.g. from a
   heat-network model or metered data.
2. :func:`heat_demand_profile`: a simple generator for screening studies. Space
   heating follows heating degree-hours of a 24-hour running mean temperature
   (building thermal inertia), with a two-peak daily shape; domestic hot water is a
   constant share with its own daily shape. Scaled to an annual demand in MWh.

Heat balance per step (heat pump case; without a heat pump COP is infinite)
-------------------------------------------------------------------------
    available at network temperature  A = Q_rec · COP/(COP − 1)   (≤ heat-pump capacity)
    used                              U = min(A, demand)
    heat-pump electricity             P_hp = U / COP
    source heat taken from the DC     S = U − P_hp      (≤ Q_rec)
    surplus (rejected to air)         Q_rec − S

Columns: ``used_heat_kw`` is U (heat delivered to the network, at network
temperature, *including* the heat-pump electricity); ``source_heat_used_kw`` is S
(data-centre heat actually taken). Use S for the data centre's energy reuse (ERF)
and U for the network's heat supply.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def heat_demand_profile(index: pd.DatetimeIndex, outdoor_temp_c, annual_mwh: float,
                        base_temp_c: float = 15.5, dhw_share: float = 0.15,
                        longitude: float = 0.0) -> np.ndarray:
    """
    Screening-level district-heating demand (kW per step), scaled to ``annual_mwh``.

    base_temp_c  heating base temperature (15.5 °C is the UK degree-day convention)
    dhw_share    share of annual demand that is domestic hot water (not weather-driven)
    """
    if annual_mwh <= 0:
        raise ValueError("annual_mwh must be > 0")
    if not 0 <= dhw_share < 1:
        raise ValueError("dhw_share must be in [0, 1)")
    t = pd.Series(np.asarray(outdoor_temp_c, float), index=index)
    dt_h = (index[1] - index[0]) / pd.Timedelta(hours=1) if len(index) > 1 else 1.0
    t24 = t.rolling(f"{24}h", min_periods=1).mean()
    local = index + pd.to_timedelta(longitude / 15.0, unit="h")
    h = np.asarray(local.hour) + np.asarray(local.minute) / 60.0 + dt_h / 2
    # two-peak daily shapes (morning ~07:00, evening ~18:00), mean 1
    sh_shape = 1 + 0.10 * np.cos(2 * np.pi * (h - 7) / 24) + 0.10 * np.cos(4 * np.pi * (h - 7) / 24)
    dhw_shape = 1 + 0.35 * np.cos(2 * np.pi * (h - 8) / 24) + 0.30 * np.cos(4 * np.pi * (h - 7.5) / 24)
    hdh = np.maximum(base_temp_c - t24.to_numpy(), 0.0) * sh_shape
    dhw = dhw_shape.astype(float)
    total_kwh = annual_mwh * 1000.0 * (len(index) * dt_h / (8760.0 if len(index) * dt_h < 8784 else 8784.0))
    sh_kwh, dhw_kwh = (1 - dhw_share) * total_kwh, dhw_share * total_kwh
    sh = hdh / (hdh.sum() * dt_h) * sh_kwh if hdh.sum() > 0 else np.zeros(len(index))
    dw = dhw / (dhw.sum() * dt_h) * dhw_kwh
    return sh + dw


def apply_heat_demand(df: pd.DataFrame, demand_kw, dt_h: float, cop=None,
                      hp_capacity_kw: float | None = None) -> pd.DataFrame:
    """
    Add demand-limited heat columns to a DCEM profile (returns a copy).
    ``cop``: None (no heat pump), a number, or one value per step (+inf = direct use).
    """
    out = df.copy()
    d = np.asarray(demand_kw, float)
    if len(d) != len(out):
        raise ValueError("heat demand must have one value per time step")
    if np.isnan(d).any() or (d < 0).any():
        raise ValueError("heat demand must be non-negative and contain no NaN")
    q_rec = out["recoverable_heat_kw"].to_numpy()
    if cop is None:                                    # no heat pump: direct use
        cop_arr = np.full(len(q_rec), np.inf)
    else:
        cop_arr = np.broadcast_to(np.asarray(cop, float), q_rec.shape)
    lifted = np.isfinite(cop_arr)
    safe = np.where(lifted, cop_arr, 2.0)
    avail = np.where(lifted, q_rec * safe / (safe - 1.0), q_rec)
    if hp_capacity_kw is not None:
        avail = np.minimum(avail, hp_capacity_kw)
    used = np.minimum(avail, d)
    p_hp = np.where(lifted, used / safe, 0.0)
    source = used - p_hp
    out["heat_demand_kw"] = d
    out["used_heat_kw"] = used
    out["source_heat_used_kw"] = source
    out["unmet_demand_kw"] = d - used
    out["surplus_heat_kw"] = q_rec - source
    if cop is not None:
        out["hp_electricity_kw"] = p_hp
        out["delivered_heat_kw"] = used
        out["total_load_with_hp_kw"] = out["total_load_kw"] + p_hp
    return out


def heat_use_summary(df: pd.DataFrame, dt_h: float) -> dict:
    mwh = lambda c: float(df[c].sum() * dt_h / 1000.0)  # noqa: E731
    rec = mwh("recoverable_heat_kw")
    surplus = mwh("surplus_heat_kw")
    dem = mwh("heat_demand_kw")
    used = mwh("used_heat_kw")
    src = mwh("source_heat_used_kw") if "source_heat_used_kw" in df else rec - surplus
    return {
        "heat_demand_mwh": dem,
        "used_heat_mwh": used,
        "source_heat_used_mwh": src,
        "surplus_heat_mwh": surplus,
        "recovered_heat_used_fraction": (rec - surplus) / rec if rec > 0 else np.nan,
        "demand_covered_fraction": used / dem if dem > 0 else np.nan,
        "peak_heat_demand_kw": float(df["heat_demand_kw"].max()),
    }
