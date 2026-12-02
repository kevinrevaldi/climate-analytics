# Climate Analytics Indonesia

A portfolio project that turns Indonesian climate data into analysis:
historical warming trends for 10 cities, a one-month-ahead forecast
model, and a RAG assistant over Indonesia's climate policy documents
and the IPCC — the same stack as my undergraduate thesis (Python,
LangChain, ChromaDB, FastAPI), applied to the theme of my MSIB Zenius
Batch 5 programme ("Data Analytics for Climate Change Resolution and
Sustainable Development").

## Phase 1 — Data pipeline & climate dashboard (done)

- `src/fetch_data.py` downloads daily historical data from the
  [Open-Meteo Archive API](https://archive-api.open-meteo.com/v1/archive)
  (ERA5 reanalysis, no API key) for 10 Indonesian cities — Surabaya,
  Malang, Jakarta, Bandung, Semarang, Yogyakarta, Medan, Makassar,
  Denpasar, Pontianak: mean/max/min temperature and precipitation,
  1990-01-01 to 2026-10-31 (**134,530 city-days**).
- `src/build_db.py` loads the snapshots into a SQLite database
  (`data/climate.db`) with tables `daily`, `annual`, and `city_stats`:
  annual temperature anomaly vs the 1991–2020 baseline (WMO reference
  period), warming trend per city (°C/decade, linear regression on
  annual means), annual precipitation totals and trends, and extreme-hot
  days per year (tmax ≥ 35 °C).
- `app/dashboard.py` is a Streamlit dashboard over that database: KPIs,
  anomaly and rainfall charts per city (city selector), hot-day counts,
  and a cross-city warming comparison.

### Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/fetch_data.py   # refresh raw snapshots
python src/build_db.py     # rebuild data/climate.db
streamlit run app/dashboard.py
```

### Key findings (complete years 1990–2025)

Warming trend (°C per decade): Semarang **+0.43**, Jakarta +0.34,
Yogyakarta +0.31, Makassar +0.30, Denpasar +0.24, Surabaya +0.22,
Medan +0.21, Pontianak +0.15, Bandung +0.07, Malang **−0.11**.
Nine of ten cities warmed; Malang is the exception in this ERA5 grid
data — reported as-is, not smoothed away.

The headline is Semarang: its 2021–25 mean temperature (27.5 °C) is
1.4 °C above its 1990–94 mean, and extreme-hot days went from ~0/year
in the early 1990s to ~33/year in 2021–25. Jakarta shows the same
pattern at a smaller scale (0 → ~17 hot days/year). Rainfall trends
diverge: Bandung dried sharply (−529 mm/decade) while Medan got
wetter (+359 mm/decade).

## Phase 2 — One-month-ahead forecast model (done)

Predicts next month's temperature anomaly and total precipitation per
city, from monthly aggregates of the Phase 1 data.

- `src/train_model.py` builds lag (1/3/12 months) + 3-month rolling
  mean + seasonal (month sin/cos) + city one-hot features, trains
  random forest and gradient boosting against a seasonal-naive baseline
  (same month last year) on a chronological 80/20 split (train
  1991–Aug 2019, test Sep 2019–Oct 2026, 860 test months), and saves
  the best model per target plus `models/metrics.json`.
- `src/predict.py` forecasts the next month from the command line:

```bash
python src/predict.py --city Surabaya
# Surabaya — temp_anomaly for 2026-11: +0.86 °C anomaly vs 1991–2020
# Surabaya — precip_total for 2026-11: +195.24 mm
```

**Honest results.** Temperature anomaly: random forest **MAE 0.368 °C /
RMSE 0.485 °C** vs seasonal-naive 0.528 / 0.711 — a real improvement,
roughly a third off the baseline error. Precipitation: gradient
boosting **MAE 73.7 mm / RMSE 99.4 mm** vs baseline 98.5 / 132.1 —
again better than baseline (~25%), but the absolute error is still
large against mean monthly rainfall of ~230 mm. Monthly rainfall in
the tropics is noisy and lag-only features capture only part of it;
adding ENSO/IOD indices or satellite predictors is the obvious next
step, not a claim that this model is production-grade.

## Phase 3 — "Tanya Iklim" RAG assistant (done)

A retrieval-augmented assistant over official climate documents — the
same architecture as my thesis, applied to climate policy.

- `rag/ingest.py` builds the corpus: **262 documents** — Indonesia's
  Enhanced NDC (41 pages) and Second NDC 2025 (53 pages) from the
  UNFCCC, the IPCC AR6 Synthesis Report Summary for Policymakers
  (36 pages) and WGII Chapter 10 — Asia (122 pages), plus 10 text
  blocks from BMKG's climate page.
- `rag/build_index.py` chunks the corpus (800/120) and indexes it into
  a persistent Chroma store — **1,821 chunks**. Embeddings default to
  a local ONNX all-MiniLM-L6-v2 (no API key needed); setting
  `EMBEDDING_BACKEND=gemini` switches to gemini-embedding-001, the
  model used in the thesis.
- `rag/app.py` serves `GET /health` and `POST /ask`. With a
  `GEMINI_API_KEY` or `GROQ_API_KEY` set, answers are generated
  (gemini-2.5-flash / llama-3.3-70b-versatile) grounded in the retrieved
  passages; without a key it runs in retrieval-only mode and returns
  the passages with their sources. `rag/ask.py` is a CLI demo of the
  same retrieval.

```bash
python rag/ingest.py && python rag/build_index.py
uvicorn rag.app:app --port 8000
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "apa target penurunan emisi Indonesia di NDC?"}'
```

**Honest notes.** Retrieval with the small local embedding model is
decent but imperfect, and it is worse in Indonesian than in English:
the model was trained on English text, so an Indonesian question can
let a BMKG bulletin outrank the NDC passage that actually contains
the target (the NDC passages still land in the top 4). Asking in
English retrieves NDC passages at all four top ranks. That is an
embedding-model limit, not a pipeline bug, and it is exactly what the
Gemini embedding backend improves.

## Data sources

| Data | Source | URL |
| --- | --- | --- |
| Daily temperature & precipitation, 1990–2026 | Open-Meteo Archive API (ERA5) | https://archive-api.open-meteo.com/v1/archive |
| Indonesia Enhanced NDC (2022) | UNFCCC NDC Registry | https://unfccc.int/sites/default/files/NDC/2022-09/23.09.2022_Enhanced%20NDC%20Indonesia.pdf |
| Indonesia Second NDC (2025) | UNFCCC NDC Registry | https://unfccc.int/sites/default/files/2025-10/Indonesia_Second%20NDC_2025.10.24.pdf |
| IPCC AR6 Synthesis Report — SPM | IPCC | https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_SPM.pdf |
| IPCC AR6 WGII Chapter 10 — Asia | IPCC | https://www.ipcc.ch/report/ar6/wg2/downloads/report/IPCC_AR6_WGII_Chapter10.pdf |
| Monthly climate bulletins (ENSO/IOD, rainfall) | BMKG | https://www.bmkg.go.id/iklim |

## Notes & limitations

- Data coverage ends **2026-10-31**: on the fetch date (2 Dec 2026)
  the Open-Meteo archive could not serve November 2026 (streaming
  errors while ERA5 files update). The fetcher skips unservable
  ranges instead of failing, so re-running it later picks up newer
  months automatically.
- Trends use complete years only (≥ 360 days); the partial final year
  is kept in the `annual` table but excluded from regressions.
- ERA5 is a ~11 km reanalysis grid, not station data: city values are
  the grid cell at the city centre, so local urban effects are
  approximated. Treat the trends as reanalysis estimates, not
  thermometer readings.
- KLHK's site (menlhk.go.id) was unreachable from this network on
  2 Dec 2026, so no KLHK document is in the corpus — only sources
  that actually downloaded are included.
- Raw snapshots, the SQLite file, model binaries, and the Chroma store
  live under `data/`, `models/*.joblib`, and `rag/chroma_db/` and are
  regenerated by the pipeline; they are not committed.
