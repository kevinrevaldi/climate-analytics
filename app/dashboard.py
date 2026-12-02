"""Climate Analytics Indonesia — Phase 1 dashboard.

Reads data/climate.db (built by src/build_db.py from Open-Meteo Archive /
ERA5 daily data) and shows: KPIs, annual temperature anomaly vs the
1991-2020 baseline per city, warming trends, annual precipitation and
its trend, and extreme-hot days per year, plus a cross-city comparison.

Run:  streamlit run app/dashboard.py
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "climate.db"

st.set_page_config(page_title="Climate Analytics Indonesia", layout="wide")


@st.cache_data(ttl=600)
def load(query: str) -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql_query(query, con)
    finally:
        con.close()


st.title("Climate Analytics Indonesia")
st.caption("Data: Open-Meteo Archive API (ERA5 reanalysis), daily, 1990–present. "
           "Anomaly baseline: 1991–2020 (WMO reference period).")

annual = load("SELECT * FROM annual")
stats = load("SELECT * FROM city_stats")
daily = load("SELECT city, date, tmean, precip_mm FROM daily")

cities = sorted(stats["city"].tolist())
city = st.selectbox("City", cities, index=cities.index("Surabaya"))

# --- KPI row ---------------------------------------------------------------
row = stats[stats["city"] == city].iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Warming trend", f"{row['warming_per_decade_c']:+.2f} °C/decade")
c2.metric("Baseline mean temp (1991–2020)", f"{row['baseline_tmean']:.1f} °C")
c3.metric("Mean annual rainfall", f"{row['mean_annual_precip_mm']:,.0f} mm")
c4.metric("Rainfall trend", f"{row['precip_trend_mm_per_decade']:+.0f} mm/decade")

# --- Temperature anomaly ---------------------------------------------------
st.header(f"Annual temperature anomaly — {city}")
a = annual[annual["city"] == city].sort_values("year")
st.line_chart(a.set_index("year")["tmean_anomaly"])
st.dataframe(
    a[["year", "tmean", "tmean_anomaly", "precip_total", "hot_days"]]
    .rename(columns={"year": "Year", "tmean": "Mean temp (°C)",
                     "tmean_anomaly": "Anomaly vs 1991–2020 (°C)",
                     "precip_total": "Annual rainfall (mm)",
                     "hot_days": "Hot days (tmax ≥ 35 °C)"}),
    width="stretch", hide_index=True,
)

# --- Precipitation ----------------------------------------------------------
st.header(f"Annual rainfall — {city}")
st.bar_chart(a.set_index("year")["precip_total"])

st.header(f"Extreme-hot days per year — {city}")
st.bar_chart(a.set_index("year")["hot_days"])

# --- Cross-city comparison --------------------------------------------------
st.header("Warming trend by city (°C per decade)")
st.bar_chart(stats.set_index("city")["warming_per_decade_c"])
st.dataframe(
    stats[["city", "warming_per_decade_c", "baseline_tmean",
           "mean_annual_precip_mm", "precip_trend_mm_per_decade"]]
    .rename(columns={"city": "City",
                     "warming_per_decade_c": "Warming (°C/decade)",
                     "baseline_tmean": "Baseline mean temp (°C)",
                     "mean_annual_precip_mm": "Mean annual rainfall (mm)",
                     "precip_trend_mm_per_decade": "Rainfall trend (mm/decade)"})
    .sort_values("Warming (°C/decade)", ascending=False),
    width="stretch", hide_index=True,
)

st.header("Temperature anomaly — all cities")
pivot = annual.pivot(index="year", columns="city", values="tmean_anomaly")
st.line_chart(pivot)
