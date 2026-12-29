"""Fetch a bounded, local-only Alpaca historical-news sample for Chapter 61."""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "datasets/raw/chapter61-alpaca-news-2026"
START = "2026-06-01T00:00:00Z"
END = "2026-12-12T00:00:00Z"
SYMBOLS = ("AAPL", "GOOG")


def read_env():
    values = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    values.update(os.environ)
    return values


def main():
    env = read_env()
    key = env.get("ALPACA_API_KEY_ID") or env.get("ALPACA_API_KEY")
    secret = env.get("ALPACA_API_SECRET_KEY") or env.get("ALPACA_SECRET")
    if not key or not secret:
        raise SystemExit("Alpaca credentials are not configured in .env or environment")
    OUT.mkdir(parents=True, exist_ok=True)
    token = None
    articles = []
    pages = 0
    while True:
        params = {"symbols": ",".join(SYMBOLS), "start": START, "end": END,
                  "limit": 50, "sort": "asc", "include_content": "false"}
        if token:
            params["page_token"] = token
        request = Request(
            "https://data.alpaca.markets/v1beta1/news?" + urlencode(params),
            headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret,
                     "Accept": "application/json"},
        )
        try:
            with urlopen(request, timeout=45) as response:
                payload = json.loads(response.read())
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Alpaca historical-news request failed: HTTP {exc.code}: {detail}") from None
        except URLError as exc:
            raise RuntimeError(f"Alpaca historical-news request failed: {exc.reason}") from None
        page = payload.get("news")
        if not isinstance(page, list):
            raise RuntimeError("Alpaca response omitted the news array")
        articles.extend(page)
        pages += 1
        token = payload.get("next_page_token")
        if not token:
            break
        time.sleep(0.35)
    # Keep only fields needed for timestamp, symbol and headline analysis.
    keep = ("id", "headline", "summary", "source", "symbols", "created_at", "updated_at", "url")
    clean = [{k: item.get(k) for k in keep} for item in articles]
    clean.sort(key=lambda x: (x.get("created_at") or "", str(x.get("id"))))
    destination = OUT / "alpaca_news_AAPL_GOOG.json"
    destination.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n")
    manifest = {
        "provider": "Alpaca historical news API",
        "endpoint": "https://data.alpaca.markets/v1beta1/news",
        "start_inclusive": START, "end_inclusive": END,
        "symbols_requested": list(SYMBOLS), "include_content": False,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "pages": pages, "articles": len(clean),
        "articles_by_symbol": {s: sum(s in (a.get("symbols") or []) for a in clean) for s in SYMBOLS},
        "unique_sources": sorted({a.get("source") or "unknown" for a in clean}),
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "storage": "Local research input; no article text is embedded in the manuscript.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
