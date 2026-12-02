"""Fetch daily historical climate data for 10 Indonesian cities.

Source: Open-Meteo Archive API (ERA5 reanalysis, no API key required).
  https://archive-api.open-meteo.com/v1/archive
Variables: temperature_2m_mean / _max / _min, precipitation_sum (daily).
Range: 1990-01-01 to the latest available day (end date is derived at
run time so the pipeline stays fresh).

One raw JSON snapshot per city is saved under data/raw/ (gitignored) so
the build step can be re-run without re-hitting the API.

Run:  python src/fetch_data.py
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

# City -> (latitude, longitude). Coordinates are the city centres used by
# the Open-Meteo grid (ERA5, ~11 km resolution).
CITIES = {
    "Surabaya": (-7.2575, 112.7521),
    "Malang": (-7.9666, 112.6326),
    "Jakarta": (-6.2088, 106.8456),
    "Bandung": (-6.9175, 107.6191),
    "Semarang": (-6.9667, 110.4167),
    "Yogyakarta": (-7.7956, 110.3695),
    "Medan": (3.5952, 98.6722),
    "Makassar": (-5.1477, 119.4327),
    "Denpasar": (-8.6705, 115.2126),
    "Pontianak": (-0.0263, 109.3425),
}

START_DATE = "1990-01-01"
# Last day the archive API reliably serves (verified 2026-12-02):
# ranges ending in November 2026 fail with a streaming error while
# ERA5 updates; 2026-10-31 works. Re-check on refresh — the fetcher
# still skips any chunk the API cannot serve.
END_DATE = "2026-10-31"
VARIABLES = ("temperature_2m_mean,temperature_2m_max,temperature_2m_min,"
             "precipitation_sum")
HEADERS = {"User-Agent": "climate-analytics-portfolio/0.1 (Open-Meteo archive)"}


def fetch_range(lat: float, lon: float, start: str, end: str) -> dict | None:
    """One archive request. Returns None on any failure — including the
    API's habit of answering HTTP 200 with a plain-text streaming error
    body when the underlying ERA5 file is being updated."""
    url = ("https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={lat}&longitude={lon}"
           f"&start_date={start}&end_date={end}"
           f"&daily={VARIABLES}&timezone=Asia%2FJakarta")
    try:
        resp = requests.get(url, headers=HEADERS, timeout=120)
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return None
    if not isinstance(data, dict) or "daily" not in data:
        return None
    return data


def fetch_range_split(lat: float, lon: float, start: str, end: str,
                      depth: int = 0) -> list[dict]:
    """Fetch a range, splitting it in half on failure (max 3 splits, so
    the smallest piece is ~1.5 months). Keeps every good piece."""
    data = fetch_range(lat, lon, start, end)
    if data is not None:
        return [data]
    if depth >= 3:
        print(f"  chunk {start}..{end}: unavailable, skipped")
        return []
    from datetime import datetime, timedelta
    s = datetime.strptime(start, "%Y-%m-%d").date()
    e = datetime.strptime(end, "%Y-%m-%d").date()
    mid = s + (e - s) // 2
    return (fetch_range_split(lat, lon, start, mid.isoformat(), depth + 1)
            + fetch_range_split(lat, lon, (mid + timedelta(days=1)).isoformat(),
                                end, depth + 1))


def fetch_city(city: str, lat: float, lon: float, end: str) -> dict:
    """Fetch 1990..end in <=10-year chunks, merging daily arrays in date
    order. A single 1990..today request returns 500 from the archive
    backend, and recent months can be temporarily unavailable while
    ERA5 files update — both are handled by chunking + splitting."""
    from datetime import datetime, timedelta

    start = datetime.strptime(START_DATE, "%Y-%m-%d").date()
    end_d = datetime.strptime(end, "%Y-%m-%d").date()
    pieces: list[dict] = []
    chunk_start = start
    while chunk_start <= end_d:
        chunk_end = min(date(chunk_start.year + 9, 12, 31), end_d)
        pieces += fetch_range_split(lat, lon, chunk_start.isoformat(),
                                    chunk_end.isoformat())
        chunk_start = chunk_end + timedelta(days=1)
        time.sleep(0.5)
    merged = pieces[0]
    for data in pieces[1:]:
        for key, values in data["daily"].items():
            merged["daily"][key].extend(values)
    # Sort by date (split pieces can arrive out of order) and dedupe.
    order = sorted(range(len(merged["daily"]["time"])),
                   key=lambda i: merged["daily"]["time"][i])
    seen: set[str] = set()
    keep = []
    for i in order:
        t = merged["daily"]["time"][i]
        if t not in seen:
            seen.add(t)
            keep.append(i)
    for key in merged["daily"]:
        merged["daily"][key] = [merged["daily"][key][i] for i in keep]
    return merged


def fetch_city_robust(city: str, lat: float, lon: float) -> tuple[dict, str]:
    """Fetch 1990..END_DATE. Unavailable ranges (ERA5 lag, files
    updating) are skipped inside fetch_city; the returned snapshot
    simply ends at the last day the API could serve."""
    data = fetch_city(city, lat, lon, END_DATE)
    last = data["daily"]["time"][-1]
    if len(data["daily"]["time"]) < 10_000:
        raise RuntimeError(f"Open-Meteo archive returned too little data "
                           f"for {city}: {len(data['daily']['time'])} days")
    return data, last


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    total_days = 0
    for city, (lat, lon) in CITIES.items():
        out = RAW_DIR / f"{city.lower()}.json"
        data, end = fetch_city_robust(city, lat, lon)
        days = len(data["daily"]["time"])
        total_days += days
        out.write_text(json.dumps(data), encoding="utf-8")
        print(f"{city}: {days} days "
              f"({data['daily']['time'][0]} .. {data['daily']['time'][-1]})")
        time.sleep(1.0)  # be polite to the free API
    print(f"Saved {len(CITIES)} city snapshots, {total_days:,} city-days "
          f"to {RAW_DIR}")


if __name__ == "__main__":
    main()
