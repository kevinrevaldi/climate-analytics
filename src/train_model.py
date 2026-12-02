"""Train and evaluate the Phase 2 climate forecast models.

Dataset: `daily` table in data/climate.db (Phase 1, Open-Meteo / ERA5).

Targets (one-month-ahead, per city, monthly resolution):
  - temp_anomaly: monthly mean temperature anomaly vs the 1991-2020
    mean for the same city and calendar month
  - precip_total: monthly total precipitation (mm)

Features: lag 1 / 3 / 12 of the target, 3-month rolling mean, month
encoded as sin/cos, city one-hot. Split: chronological 80/20 (train on
older months, test on the newest), mirroring how the model would be
used live.

Models compared: seasonal-naive baseline (same month last year),
random forest, gradient boosting. Best model per target (lowest test
RMSE) is saved to models/<target>_best.joblib with models/metrics.json.

Run:  python src/train_model.py
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "climate.db"
MODEL_DIR = ROOT / "models"

TARGETS = ("temp_anomaly", "precip_total")
BASELINE_START, BASELINE_END = 1991, 2020


def load_monthly() -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    daily = pd.read_sql_query("SELECT city, date, tmean, precip_mm FROM daily",
                              con, parse_dates=["date"])
    con.close()
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    monthly = (daily.groupby(["city", "year", "month"])
               .agg(tmean=("tmean", "mean"),
                    precip_total=("precip_mm", "sum"))
               .reset_index())
    monthly["date"] = pd.to_datetime(
        monthly[["year", "month"]].assign(day=1))
    # Monthly baseline (same city + calendar month, 1991-2020).
    base = (monthly[(monthly["year"] >= BASELINE_START)
                    & (monthly["year"] <= BASELINE_END)]
            .groupby(["city", "month"])["tmean"].mean()
            .rename("baseline_tmean"))
    monthly = monthly.merge(base, on=["city", "month"])
    monthly["temp_anomaly"] = monthly["tmean"] - monthly["baseline_tmean"]
    return monthly.sort_values(["city", "date"]).reset_index(drop=True)


def build_features(monthly: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    for city, g in monthly.groupby("city"):
        g = g.sort_values("date").copy()
        y = g[target]
        g["lag1"] = y.shift(1)
        g["lag3"] = y.shift(3)
        g["lag12"] = y.shift(12)
        g["roll3"] = y.shift(1).rolling(3).mean()
        g["month_sin"] = np.sin(2 * np.pi * g["month"] / 12)
        g["month_cos"] = np.cos(2 * np.pi * g["month"] / 12)
        rows.append(g)
    df = pd.concat(rows, ignore_index=True)
    df = pd.get_dummies(df, columns=["city"], prefix="city", dtype=float)
    feature_cols = (["lag1", "lag3", "lag12", "roll3", "month_sin",
                     "month_cos"]
                    + [c for c in df.columns if c.startswith("city_")])
    df = df.dropna(subset=feature_cols + [target])
    return df, feature_cols


def evaluate(name: str, y_true, y_pred) -> dict:
    return {
        "model": name,
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
    }


def train_target(monthly: pd.DataFrame, target: str) -> dict:
    df, feature_cols = build_features(monthly, target)
    # Chronological split on the POOLED data: sort by date first, so the
    # newest 20% of months (all cities) form the test set.
    df = df.sort_values("date").reset_index(drop=True)
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    X_train, y_train = train[feature_cols], train[target]
    X_test, y_test = test[feature_cols], test[target]
    print(f"\n[{target}] rows {len(df)} | train {len(train)} "
          f"({train['date'].min().date()}..{train['date'].max().date()}) | "
          f"test {len(test)} "
          f"({test['date'].min().date()}..{test['date'].max().date()})")

    results = [evaluate("baseline_seasonal_naive", y_test, test["lag12"])]

    candidates = {
        "random_forest": RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        results.append(evaluate(name, y_test, model.predict(X_test)))
        fitted[name] = model

    table = pd.DataFrame(results).sort_values("rmse")
    print(table.to_string(index=False))

    best_name = table.iloc[0]["model"]
    best_model = None
    if best_name != "baseline_seasonal_naive":
        best_model = fitted[best_name]
        joblib.dump({"model": best_model, "feature_cols": feature_cols,
                     "target": target},
                    MODEL_DIR / f"{target}_best.joblib")
        print(f"Saved best model ({best_name}) to "
              f"{MODEL_DIR / f'{target}_best.joblib'}")
    else:
        print("Baseline won — no model saved; the signal is too weak.")
    return {"target": target, "rows": int(len(df)),
            "train_rows": int(len(train)), "test_rows": int(len(test)),
            "split": "chronological 80/20",
            "test_period": [str(test["date"].min().date()),
                            str(test["date"].max().date())],
            "results": results, "best_model": best_name}


def main() -> None:
    monthly = load_monthly()
    print(f"monthly rows: {len(monthly)} | "
          f"{monthly['date'].min().date()} .. {monthly['date'].max().date()}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": "monthly aggregates from data/climate.db",
               "features": ["lag1", "lag3", "lag12", "roll3_mean",
                            "month_sin", "month_cos", "city one-hot"],
               "targets": {}}
    for target in TARGETS:
        summary["targets"][target] = train_target(monthly, target)
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {MODEL_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
