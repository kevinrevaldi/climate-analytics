"""Build the Phase 3 "Tanya Iklim" RAG corpus (rag/corpus/docs.jsonl).

Sources — only public, official documents; a source is included only
if it actually downloads and yields text (each attempt is logged):
  - Indonesia's Enhanced NDC (UNFCCC NDC Registry, PDF)
  - IPCC AR6 Synthesis Report, Summary for Policymakers (PDF)
  - BMKG climate pages (server-rendered HTML)
  - KLHK climate pages (server-rendered HTML)

Each document: {"text": ..., "source": ..., "kind": ndc|ipcc|bmkg|klhk}
Run:  python rag/ingest.py
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "corpus" / "docs.jsonl"
HEADERS = {"User-Agent": "climate-analytics-portfolio/0.1 (personal RAG corpus)"}

# Official PDFs — verified reachable 2026-12-02 (HTTP 200).
PDFS = [
    ("ndc", "Indonesia Enhanced NDC (UNFCCC)",
     "https://unfccc.int/sites/default/files/NDC/2022-09/"
     "23.09.2022_Enhanced%20NDC%20Indonesia.pdf"),
    ("ndc", "Indonesia Second NDC 2025 (UNFCCC)",
     "https://unfccc.int/sites/default/files/2025-10/"
     "Indonesia_Second%20NDC_2025.10.24.pdf"),
    ("ipcc", "IPCC AR6 Synthesis Report — Summary for Policymakers",
     "https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_SPM.pdf"),
    ("ipcc", "IPCC AR6 WGII Chapter 10 — Asia",
     "https://www.ipcc.ch/report/ar6/wg2/downloads/report/"
     "IPCC_AR6_WGII_Chapter10.pdf"),
]

# Server-rendered HTML pages. If a page turns out to be JS-rendered or
# unreachable it is skipped with a log line, not faked.
# KLHK (menlhk.go.id) was unreachable from this network on 2026-12-02
# (connection failure) and is therefore NOT in the corpus.
PAGES = [
    ("bmkg", "BMKG — Iklim",
     "https://www.bmkg.go.id/iklim"),
]


def pdf_docs(kind: str, label: str, url: str) -> list[dict]:
    from pypdf import PdfReader
    resp = requests.get(url, headers=HEADERS, timeout=180)
    resp.raise_for_status()
    reader = PdfReader(io.BytesIO(resp.content))
    docs = []
    skipped = 0
    for i, page in enumerate(reader.pages, 1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:  # noqa: BLE001 - a broken stream skips one page
            skipped += 1
            continue
        if len(text) < 200:
            continue
        docs.append({"text": text,
                     "source": f"{label} — p. {i} ({url})",
                     "kind": kind})
    print(f"  {label}: {len(docs)} pages with text "
          f"(of {len(reader.pages)} pages, {skipped} skipped)")
    return docs


def page_docs(kind: str, label: str, url: str) -> list[dict]:
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    docs = []
    for el in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        text = el.get_text(" ", strip=True)
        if len(text) < 120:
            continue
        docs.append({"text": text,
                     "source": f"{label} ({url})",
                     "kind": kind})
    print(f"  {label}: {len(docs)} text blocks")
    return docs


def main() -> None:
    docs: list[dict] = []
    print("PDFs ...")
    for kind, label, url in PDFS:
        try:
            docs += pdf_docs(kind, label, url)
        except Exception as exc:  # noqa: BLE001 - log and continue
            print(f"  {label}: SKIPPED ({exc.__class__.__name__}: {exc})")
        time.sleep(1.0)
    print("Web pages ...")
    for kind, label, url in PAGES:
        try:
            docs += page_docs(kind, label, url)
        except Exception as exc:  # noqa: BLE001 - log and continue
            print(f"  {label}: SKIPPED ({exc.__class__.__name__}: {exc})")
        time.sleep(1.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    kinds: dict[str, int] = {}
    for d in docs:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    print(f"Wrote {len(docs)} documents to {OUT} — {kinds}")


if __name__ == "__main__":
    main()
