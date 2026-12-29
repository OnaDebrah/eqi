"""Summarize timestamp coverage and price-session alignment for Chapter 61."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
NEWS = ROOT / "datasets/raw/chapter61-alpaca-news-2026/alpaca_news_AAPL_GOOG.json"
NEWS_MANIFEST = ROOT / "datasets/raw/chapter61-alpaca-news-2026/manifest.json"
PRICES = {
    "AAPL": ROOT / "datasets/raw/market-pilot-20261212T144617Z/01_yahoo_finance_yfinance_AAPL.json",
    "GOOG": ROOT / "datasets/raw/market-pilot-20261212T162009Z/04_yahoo_finance_yfinance_GOOG.json",
}
OUT = Path(__file__).resolve().parent / "market"
BUFFER = pd.Timedelta(minutes=15)


def load_close(path):
    raw = json.loads(path.read_text())["payload"]["bars"]
    frame = pd.DataFrame(raw)
    dates = pd.to_datetime(frame["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    return pd.Series(pd.to_numeric(frame["Adj Close"], errors="coerce").to_numpy(), index=dates).dropna().sort_index()


def main():
    articles = json.loads(NEWS.read_text())
    closes = {s: load_close(path) for s, path in PRICES.items()}
    rows = []
    for article in articles:
        created = pd.Timestamp(article["created_at"])
        if created.tzinfo is None:
            created = created.tz_localize("UTC")
        created = created.tz_convert("UTC")
        available_after = created + BUFFER
        for symbol in article.get("symbols") or []:
            if symbol not in closes:
                continue
            series = closes[symbol]
            close_times = (series.index.tz_localize("America/New_York") + pd.Timedelta(hours=16)).tz_convert("UTC")
            idx = int(close_times.searchsorted(available_after, side="left"))
            if idx >= len(series) - 1:
                rows.append({"id": article.get("id"), "symbol": symbol, "created_at": created.isoformat(), "session": None, "next_close_return": None})
                continue
            session = series.index[idx]
            nxt = series.index[idx + 1]
            ret = float(series.iloc[idx + 1] / series.iloc[idx] - 1)
            rows.append({"id": article.get("id"), "symbol": symbol, "created_at": created.isoformat(), "session": str(session.date()), "next_close_return": ret, "next_session": str(nxt.date())})
    matched = [r for r in rows if r["session"] is not None]
    frame = pd.DataFrame(matched)
    frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True)
    frame["created_at_et"] = frame["created_at"].dt.tz_convert("America/New_York")
    frame["month"] = frame["created_at_et"].dt.strftime("%Y-%m")
    frame["hour_et"] = frame["created_at_et"].dt.hour
    monthly = frame.groupby(["month", "symbol"]).size().unstack(fill_value=0)
    hourly = frame.groupby(["hour_et", "symbol"]).size().unstack(fill_value=0).reindex(range(24), fill_value=0)

    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 5.2), gridspec_kw={"height_ratios": [1.25, 1]})
    monthly.plot(kind="bar", ax=axes[0], color=["#0072B2", "#D55E00"], width=.78)
    axes[0].set(title="Symbol-linked news coverage (partial May–December 2026)", xlabel="News month (Eastern Time)", ylabel="Articles", ylim=(0, None))
    axes[0].tick_params(axis="x", labelrotation=0)
    axes[0].legend(frameon=False, ncol=2)
    hourly.plot(kind="bar", ax=axes[1], color=["#0072B2", "#D55E00"], width=.82)
    axes[1].set(title="Alpaca created_at time distribution", xlabel="Hour of day (Eastern Time)", ylabel="Article links", xticks=np.arange(0, 24, 2), ylim=(0, None))
    axes[1].legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "news_coverage_and_time.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    summary = {
        "experiment_id": "C61-MKT-TIMING-01",
        "status": "descriptive_market_news_timestamp_alignment",
        "news_provider": "Alpaca historical-news endpoint; only symbol-linked headline/summary metadata stored locally",
        "news_window_utc": ["2026-06-01T00:00:00Z", "2026-12-12T00:00:00Z"],
        "news_source": sorted({a.get("source") or "unknown" for a in articles}),
        "symbols": list(PRICES),
        "news_articles_unique": len({a.get("id") for a in articles}),
        "article_symbol_links": int(len(rows)),
        "matched_links": int(len(matched)),
        "unmatched_links_at_end_of_price_panel": int(len(rows) - len(matched)),
        "matched_links_by_symbol": {s: int((frame.symbol == s).sum()) for s in PRICES},
        "coverage_months": [str(x) for x in monthly.index],
        "price_data_end": {s: str(series.index[-1].date()) for s, series in closes.items()},
        "matching_rule": "Assign each article to the first regular-session close at least 15 minutes after Alpaca created_at; associate the following close-to-close adjusted return for alignment diagnostics only.",
        "timestamps": "created_at is treated as the provider-recorded availability proxy; it is not verified original publication or client receipt time.",
        "next_session_return_descriptives": {
            s: {"n": int((frame.symbol == s).sum()), "mean": float(frame.loc[frame.symbol == s, "next_close_return"].mean()), "median": float(frame.loc[frame.symbol == s, "next_close_return"].median())}
            for s in PRICES
        },
        "limitations": ["Six-month recent sample only; sampled earlier windows in 2024 and 2025 returned no AAPL stories for this account, so this is not a long-history news backtest.", "created_at may differ from original publication, vendor receipt, and strategy receipt times.", "The 15-minute buffer is a conservative matching convention, not a measured delivery-latency guarantee.", "Articles are not scored for sentiment or event type; the linked next-session returns are descriptive and not causal effects.", "Two current securities and retrospective adjusted prices; no point-in-time universe, execution costs, or independent-path inference."],
    }
    (OUT / "news_alignment_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    files = [NEWS, NEWS_MANIFEST, *PRICES.values(), Path(__file__)]
    manifest = {"experiment_id": summary["experiment_id"], "inputs": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, "outputs": {}}
    for name in ("news_alignment_metrics.json", "news_coverage_and_time.pdf"):
        p = OUT / name; manifest["outputs"][name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "news_alignment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
