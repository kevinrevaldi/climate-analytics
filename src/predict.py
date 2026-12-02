"""CLI demo for the Phase 2 climate forecast models.

Predicts next month's temperature anomaly and/or total precipitation
for a city, using the latest monthly data in data/climate.db and the
best model saved by src/train_model.py.

Usage:
  python src/predict.py --city Surabaya
  python src/predict.py --city Malang --target precip_total
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "climate.db"
MODEL_DIR = ROOT / "models"

BASELINE_START, BASELINE_END = 1991, 2020


def load_monthly(city: str) -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    daily = pd.read_sql_query(
        "SELECT date, tmean, precip_mm FROM daily WHERE city = ?",
        con, params=(city,), parse_dates=["date"])
    con.close()
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    monthly = (daily.groupby(["year", "month"])
               .agg(tmean=("tmean", "mean"),
                    precip_total=("precip_mm", "sum"))
               .reset_index())
    monthly["date"] = pd.to_datetime(
        monthly[["year", "month"]].assign(day=1))
    base = (monthly[(monthly["year"] >= BASELINE_START)
                    & (monthly["year"] <= BASELINE_END)]
            .groupby("month")["tmean"].mean().rename("baseline_tmean"))
    monthly = monthly.merge(base, on="month")
    monthly["temp_anomaly"] = monthly["tmean"] - monthly["baseline_tmean"]
    return monthly.sort_values("date").reset_index(drop=True)


def predict_next(city: str, target: str) -> None:
    bundle = joblib.load(MODEL_DIR / f"{target}_best.joblib")
    model, feature_cols = bundle["model"], bundle["feature_cols"]
    monthly = load_monthly(city)
    y = monthly[target]
    last = monthly.iloc[-1]
    row = {
        "lag1": y.iloc[-1],
        "lag3": y.iloc[-3],
        "lag12": y.iloc[-12],
        "roll3": y.iloc[-3:].mean(),
    }
    next_month = last["date"] + pd.offsets.MonthBegin(1)
    row["month_sin"] = np.sin(2 * np.pi * next_month.month / 12)
    row["month_cos"] = np.cos(2 * np.pi * next_month.month / 12)
    for col in feature_cols:
        if col.startswith("city_"):
            row[col] = 1.0 if col == f"city_{city}" else 0.0
    X = pd.DataFrame([row])[feature_cols]
    pred = float(model.predict(X)[0])
    unit = "°C anomaly vs 1991–2020" if target == "temp_anomaly" else "mm"
    print(f"{city} — {target} for {next_month.strftime('%Y-%m')}: "
          f"{pred:+.2f} {unit} (model: {type(model).__name__})")
    print(f"  last observed ({last['date'].strftime('%Y-%m')}): "
          f"{y.iloc[-1]:+.2f} {unit}; same month last year: "
          f"{y.iloc[-12]:+.2f} {unit}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast next month's climate")
    parser.add_argument("--city", default="Surabaya")
    parser.add_argument("--target", default="all",
                        choices=["all", "temp_anomaly", "precip_total"])
    args = parser.parse_args()
    targets = (["temp_anomaly", "precip_total"] if args.target == "all"
               else [args.target])
    for target in targets:
        try:
            predict_next(args.city, target)
        except FileNotFoundError:
            print(f"{target}: no trained model saved "
                  f"(baseline won — see models/metrics.json)")


if __name__ == "__main__":
    main()
