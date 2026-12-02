"""Build data/climate.db from the raw Open-Meteo snapshots (Phase 1).

Tables:
  daily       one row per city-day: mean/max/min temperature, precipitation
  annual      per city-year aggregates: mean temperature, temperature
              anomaly vs the 1991-2020 baseline, total precipitation,
              extreme-hot days (tmax >= 35 C)
  city_stats  per-city warming trend (linear regression of annual mean
              temperature on year, deg C per decade), precipitation trend
              (mm per decade), and baseline means

The anomaly baseline is 1991-2020, the WMO standard reference period.

Run:  python src/build_db.py
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "climate.db"

BASELINE_START, BASELINE_END = 1991, 2020
HOT_DAY_THRESHOLD_C = 35.0


def load_daily() -> pd.DataFrame:
    frames = []
    for path in sorted(RAW_DIR.glob("*.json")):
        city = path.stem.replace("_", " ").title()
        data = json.loads(path.read_text(encoding="utf-8"))
        d = data["daily"]
        df = pd.DataFrame({
            "city": city,
            "date": pd.to_datetime(d["time"]),
            "tmean": d["temperature_2m_mean"],
            "tmax": d["temperature_2m_max"],
            "tmin": d["temperature_2m_min"],
            "precip_mm": d["precipitation_sum"],
        })
        frames.append(df)
    daily = pd.concat(frames, ignore_index=True)
    daily = daily.sort_values(["city", "date"]).reset_index(drop=True)
    return daily


def linregress_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Slope of y on x (ordinary least squares)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def main() -> None:
    daily = load_daily()
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    print(f"daily rows: {len(daily):,} | "
          f"{daily['date'].min().date()} .. {daily['date'].max().date()}")

    # --- annual aggregates ------------------------------------------------
    annual = (daily.groupby(["city", "year"])
              .agg(tmean=("tmean", "mean"),
                   tmax_mean=("tmax", "mean"),
                   tmin_mean=("tmin", "mean"),
                   precip_total=("precip_mm", "sum"),
                   hot_days=("tmax", lambda s: int((s >= HOT_DAY_THRESHOLD_C).sum())),
                   days=("date", "count"))
              .reset_index())

    # Baseline 1991-2020 mean temperature per city, then anomaly.
    baseline = (annual[(annual["year"] >= BASELINE_START)
                       & (annual["year"] <= BASELINE_END)]
                .groupby("city")["tmean"].mean()
                .rename("baseline_tmean"))
    annual = annual.merge(baseline, on="city")
    annual["tmean_anomaly"] = annual["tmean"] - annual["baseline_tmean"]

    # --- per-city trends ---------------------------------------------------
    # Trends use complete years only (>= 360 days); the final partial
    # year (ERA5 lags ~3 weeks) would bias precipitation totals and
    # hot-day counts downward.
    stats = []
    for city, g in annual.groupby("city"):
        g = g.sort_values("year")
        complete = g[g["days"] >= 360]
        stats.append({
            "city": city,
            "baseline_tmean": float(g["baseline_tmean"].iloc[0]),
            "warming_per_decade_c": round(
                linregress_slope(complete["year"].values,
                                 complete["tmean"].values) * 10, 3),
            "precip_trend_mm_per_decade": round(
                linregress_slope(complete["year"].values,
                                 complete["precip_total"].values) * 10, 1),
            "mean_annual_precip_mm": round(
                float(complete["precip_total"].mean()), 1),
            "first_year": int(g["year"].min()),
            "last_year": int(complete["year"].max()),
            "years": int(len(complete)),
        })
    city_stats = pd.DataFrame(stats)

    # --- write SQLite ------------------------------------------------------
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    daily[["city", "date", "tmean", "tmax", "tmin", "precip_mm"]].to_sql(
        "daily", con, index=False)
    annual.to_sql("annual", con, index=False)
    city_stats.to_sql("city_stats", con, index=False)
    con.close()

    print(city_stats.to_string(index=False))
    print(f"Wrote {DB_PATH}")


if __name__ == "__main__":
    main()
