"""Saving results: CSV, JSON metadata, Excel workbook, plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _stem(result) -> str:
    ts = result.timestep_hours
    ts_label = f"{int(round(ts * 60))}min" if ts < 1 else f"{ts:g}h"
    return f"dcem_{result.location.key}_{result.metadata['year']}_{ts_label}"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def save_result(result, output_dir=".", csv=True, excel=False, plots=False,
                stem: str | None = None, vhp: bool = False) -> dict:
    """Write the requested outputs; always writes a ``.json`` metadata file."""
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or _stem(result)
    paths = {}

    meta = {"metadata": result.metadata, "summary": result.summary}
    p = out / f"{stem}.json"
    p.write_text(json.dumps(_jsonable(meta), indent=2, default=str))
    paths["json"] = p

    if csv:
        p = out / f"{stem}.csv"
        df = result.profile.copy()
        df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        df.to_csv(p, index=False, float_format="%.4f")
        paths["csv"] = p
    if vhp:
        p = out / f"{stem}_vhp.csv"
        v = result.vhp_table()
        v["datetime_utc"] = v["datetime_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        v.to_csv(p, index=False, float_format="%.4f")
        paths["vhp"] = p
    if excel:
        paths["excel"] = save_excel(result, out / f"{stem}.xlsx")
    if plots:
        from .plotting import plot_overview
        paths["png"] = plot_overview(result, save_path=out / f"{stem}.png")
    return paths


def save_excel(result, path: Path) -> Path:
    """Workbook with Summary, Profile and Monthly sheets."""
    try:
        from openpyxl.styles import Font, PatternFill
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Excel output needs 'openpyxl': pip install openpyxl") from exc

    dt = result.timestep_hours
    df = result.profile.copy()
    df["datetime"] = df["datetime"].dt.tz_localize(None)          # Excel: naive UTC
    df = df.rename(columns={"datetime": "datetime_utc"})

    m = result.metadata
    rows = [
        ("DCEM version", m["dcem_version"]),
        ("Location", f"{m['location']['name']} ({m['location']['latitude']:.4f}, "
                     f"{m['location']['longitude']:.4f})"),
        ("Year", m["year"]),
        ("Time step (h)", dt),
        ("Time basis", m["time_basis"]),
        ("Weather", m["weather"]["description"]),
    ]
    for k in ("it_capacity_kw", "pue", "pue_mode", "base_utilization", "dc_type",
              "idle_fraction", "recovery_fraction", "cooling_tech", "source_temp_c",
              "hp_supply_temp_c", "hp_supply_curve"):
        rows.append((k, m["params"].get(k)))
    rows.append(("", ""))
    for k, v in result.summary.items():
        rows.append((k, round(v, 4) if isinstance(v, float) else v))
    summary = pd.DataFrame(rows, columns=["Item", "Value"])

    month = df["datetime_utc"].dt.month
    monthly = pd.DataFrame({
        "it_mwh": df.groupby(month)["it_load_kw"].sum() * dt / 1000,
        "cooling_mwh": df.groupby(month)["cooling_load_kw"].sum() * dt / 1000,
        "total_mwh": df.groupby(month)["total_load_kw"].sum() * dt / 1000,
        "recoverable_heat_mwh": df.groupby(month)["recoverable_heat_kw"].sum() * dt / 1000,
        "mean_temp_c": df.groupby(month)["outdoor_temp_c"].mean(),
    })
    monthly["pue"] = monthly["total_mwh"] / monthly["it_mwh"]
    monthly.index.name = "month"
    monthly = monthly.round(3).reset_index()

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        df.to_excel(xw, sheet_name="Profile", index=False)
        monthly.to_excel(xw, sheet_name="Monthly", index=False)
        head = PatternFill("solid", fgColor="1F4E79")
        for ws in xw.book.worksheets:
            for c in ws[1]:
                c.fill, c.font = head, Font(bold=True, color="FFFFFF")
            ws.freeze_panes = "A2"
        xw.book["Summary"].column_dimensions["A"].width = 30
        xw.book["Summary"].column_dimensions["B"].width = 70
        for col in "ABCDEFGHIJKLMNOP":
            xw.book["Profile"].column_dimensions[col].width = 20
    return path
