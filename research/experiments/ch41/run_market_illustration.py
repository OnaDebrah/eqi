"""Summarize five-minute Alpaca SIP trade events for Chapter 41.

Run with ``--fetch`` to create the local raw snapshot from .env credentials.
Without it, the script rebuilds aggregate outputs from the retained snapshot.
This is a single-venue event-flow illustration, not a consolidated-market or
strategy-performance study.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SYMBOLS = ("SPY", "EFA", "DBC")
SESSION_DATE = "2026-12-11"
START_UTC = f"{SESSION_DATE}T14:30:00Z"
END_UTC = f"{SESSION_DATE}T14:35:00Z"
SNAPSHOT = ROOT / "datasets/raw/chapter41-sip-trades-20261211"
QUOTE_SNAPSHOT = ROOT / "datasets/raw/chapter40-sip-quotes-20261211"
COLORS = {"SPY": "#0072B2", "EFA": "#E69F00", "DBC": "#009E73"}
_LAST_API_REQUEST = 0.0


def credentials() -> tuple[str, str]:
    values = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    values.update(os.environ)
    key = values.get("ALPACA_API_KEY_ID") or values.get("ALPACA_API_KEY")
    secret = values.get("ALPACA_API_SECRET_KEY") or values.get("ALPACA_SECRET")
    if not key or not secret:
        raise SystemExit("Alpaca credentials are not configured in .env or environment")
    return key, secret


def fetch() -> None:
    global _LAST_API_REQUEST
    key, secret = credentials()
    end_dt = datetime.fromisoformat(END_UTC.replace("Z", "+00:00"))
    if datetime.now(timezone.utc) - end_dt < pd.Timedelta(minutes=16):
        raise SystemExit("Historical SIP end time must be at least 15 minutes old; use a 16-minute safety margin")
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    files = []
    for symbol in SYMBOLS:
        trades, token = [], None
        while True:
            params = {"start": START_UTC, "end": END_UTC, "feed": "sip",
                      "limit": "10000", "sort": "asc"}
            if token:
                params["page_token"] = token
            url = f"https://data.alpaca.markets/v2/stocks/{symbol}/trades?{urlencode(params)}"
            req = Request(url, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret,
                                         "Accept": "application/json"})
            try:
                delay = 0.4 - (time.monotonic() - _LAST_API_REQUEST)
                if delay > 0:
                    time.sleep(delay)
                _LAST_API_REQUEST = time.monotonic()
                with urlopen(req, timeout=45) as response:
                    payload = json.loads(response.read())
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"Alpaca trade request failed for {symbol}: HTTP {exc.code}: {detail}") from None
            except URLError as exc:
                raise RuntimeError(f"Alpaca trade request failed for {symbol}: {exc.reason}") from None
            page = payload.get("trades")
            if not isinstance(page, list):
                raise RuntimeError(f"Alpaca response for {symbol} omitted the trades array")
            trades.extend(page)
            token = payload.get("next_page_token")
            if not token:
                break
        path = SNAPSHOT / f"{symbol}_sip_trades.json"
        path.write_text(json.dumps({"provider": "Alpaca Market Data", "symbol": symbol,
                                    "feed": "sip", "date": SESSION_DATE, "trades": trades},
                                   separators=(",", ":")) + "\n")
        files.append({"path": path.name, "rows": len(trades),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {"snapshot_id": SNAPSHOT.name, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "provider": "Alpaca Market Data", "feed": "sip", "product": "historical stock trades",
                "session_date": SESSION_DATE, "request_window_utc": [START_UTC, END_UTC],
                "symbols": list(SYMBOLS), "files": files,
                "scope_note": "15-minute-delayed historical SIP trades, consolidated across US exchanges; trade records only."}
    (SNAPSHOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({f["path"]: f["rows"] for f in files}, indent=2))


def load_trades(symbol: str) -> pd.DataFrame:
    payload = json.loads((SNAPSHOT / f"{symbol}_sip_trades.json").read_text())
    df = pd.DataFrame(payload["trades"])
    if df.empty:
        raise RuntimeError(f"No SIP trade events returned for {symbol}")
    df["timestamp"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York")
    df["price"] = pd.to_numeric(df["p"], errors="coerce")
    df["size"] = pd.to_numeric(df["s"], errors="coerce")
    df = df.dropna(subset=["timestamp", "price", "size"])
    df = df[(df.price > 0) & (df["size"] > 0)].sort_values("timestamp")
    df = df.set_index("timestamp").between_time("09:30", "09:35", inclusive="left")
    return df


def load_quotes(symbol: str) -> pd.DataFrame:
    payload = json.loads((QUOTE_SNAPSHOT / f"{symbol}_sip_quotes.json").read_text())
    df = pd.DataFrame(payload["quotes"])
    df["timestamp"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York")
    for col in ("bp", "ap"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp", "bp", "ap"])
    df = df[(df["bp"] > 0) & (df["ap"] > df["bp"])]
    return df[["timestamp", "bp", "ap"]].sort_values("timestamp")


def sign_trades(trades: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """Use only the last strictly preceding valid SIP mid, at most one second old."""
    left = trades.reset_index().sort_values("timestamp")
    joined = pd.merge_asof(left, quotes, on="timestamp", direction="backward",
                           tolerance=pd.Timedelta(seconds=1), allow_exact_matches=False)
    joined["mid"] = (joined["bp"] + joined["ap"]) / 2
    joined["quote_matched"] = joined["mid"].notna()
    joined["side"] = np.where(joined["price"] > joined["mid"], 1.0,
                      np.where(joined["price"] < joined["mid"], -1.0, np.nan))
    joined.loc[~joined["quote_matched"], "side"] = np.nan
    return joined.set_index("timestamp").sort_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    frames, summaries = {}, {}
    for symbol in SYMBOLS:
        trades = load_trades(symbol)
        quotes = load_quotes(symbol)
        df = sign_trades(trades, quotes)
        frames[symbol] = df
        interarrival_ms = df.index.to_series().diff().dt.total_seconds().dropna() * 1000
        sizes = df.groupby(pd.Grouper(freq="30s"))["size"].sum()
        count = df.groupby(pd.Grouper(freq="30s"))["size"].count()
        signed = df[df.side.notna()]
        buy_volume = float(signed.loc[signed.side > 0, "size"].sum())
        sell_volume = float(signed.loc[signed.side < 0, "size"].sum())
        classified_volume = buy_volume + sell_volume
        summaries[symbol] = {"trade_events": int(len(df)), "total_shares": int(df["size"].sum()),
                             "median_trade_size_shares": float(df["size"].median()),
                             "median_interarrival_ms": float(interarrival_ms.median()) if len(interarrival_ms) else None,
                             "p90_interarrival_ms": float(interarrival_ms.quantile(.9)) if len(interarrival_ms) else None,
                             "quote_match_coverage_pct": float(df.quote_matched.mean() * 100),
                             "signed_trade_share_pct": float(df.side.notna().mean() * 100),
                             "signed_volume_imbalance": ((buy_volume - sell_volume) / classified_volume
                                                          if classified_volume else None),
                             "buy_volume_shares": int(buy_volume), "sell_volume_shares": int(sell_volume),
                             "thirty_second_trade_count": [int(x) for x in count.tolist()],
                             "thirty_second_volume_shares": [int(x) for x in sizes.tolist()]}
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for symbol in SYMBOLS:
        df = frames[symbol]
        counts = df.resample("30s").size()
        volumes = df["size"].resample("30s").sum()
        tc = counts.cumsum() / max(int(counts.sum()), 1) * 100
        vc = volumes.cumsum() / max(float(volumes.sum()), 1.0) * 100
        x = np.arange(len(tc))
        axes[0].plot(x, tc.values, label=symbol, color=COLORS[symbol], linewidth=1.8)
        axes[1].plot(x, vc.values, label=symbol, color=COLORS[symbol], linewidth=1.8)
        signed = df[df.side.notna()].copy()
        signed["signed_size"] = signed["side"] * signed["size"]
        signed_volume = signed["signed_size"].resample("30s").sum()
        classified_volume = signed["size"].resample("30s").sum().replace(0, np.nan)
        imbalance = signed_volume / classified_volume * 100
        axes[2].plot(x, imbalance.reindex(df.resample("30s").size().index).values,
                     marker="o", label=symbol, color=COLORS[symbol], linewidth=1.5)
    axes[2].axhline(0, color="#555555", linewidth=.7)
    for ax, title in zip(axes, ("Cumulative share of SIP trade events", "Cumulative share of SIP printed volume",
                                "Quote-midpoint signed-volume imbalance")):
        ax.set_ylabel("Session-window share (%)")
        ax.set_ylim(0, 100)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.25)
        ax.legend(frameon=False, ncol=3)
    axes[2].set_ylabel("Buy − sell / classified volume (%)")
    axes[2].set_ylim(-105, 105)
    time_bins = frames[SYMBOLS[0]].resample("30s").size().index
    tick_positions = np.arange(0, len(time_bins), 2)
    axes[-1].set_xticks(tick_positions)
    axes[-1].set_xticklabels([time_bins[i].strftime("%H:%M") for i in tick_positions])
    axes[-1].set_xlabel("New York session time (30-second bins)")
    fig.tight_layout()
    fig.savefig(OUT / "market_sip_flow.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    metrics = {"snapshot": str(SNAPSHOT.relative_to(ROOT)), "quote_snapshot": str(QUOTE_SNAPSHOT.relative_to(ROOT)), "session_date": SESSION_DATE,
               "summaries": summaries,
               "method": "Count/sum consolidated SIP prints in 30-second bins over 09:30-09:35 New York time. For a side proxy, match each print to the strictly preceding valid SIP quote (maximum age one second); classify above-mid as buy-initiated and below-mid as sell-initiated. Exact-midpoint and unmatched prints remain unclassified.",
               "limitations": ["The five-minute single-date sample is descriptive, not a stable market model.",
                               "The quote-midpoint side rule is a proxy, not exchange-reported aggressor side; midpoint and unmatched prints remain unknown.",
                               "Single-session signed flow does not validate Hawkes parameters or trading value.",
                               "No strategy orders, executions, fees, queue rank, or P&L are observed."]}
    (OUT / "market_sip_flow.json").write_text(json.dumps(metrics, indent=2) + "\n")
    table = "\\begin{tabular}{lrrrr}\\toprule\n"
    table += "ETF & Prints & Quote matched & Side classified & Signed volume imbalance \\\\\n\\midrule\n"
    for symbol in SYMBOLS:
        s = summaries[symbol]
        table += (f"{symbol} & {s['trade_events']:,} & {s['quote_match_coverage_pct']:.1f}\\% & "
                  f"{s['signed_trade_share_pct']:.1f}\\% & {s['signed_volume_imbalance'] * 100:+.1f}\\% \\\\\n")
    table += "\\bottomrule\\end{tabular}\n"
    (OUT / "market_sip_orderflow.tex").write_text(table)
    outputs = ["market_sip_flow.pdf", "market_sip_flow.json", "market_sip_orderflow.tex"]
    manifest = {"experiment_id": "C41-MKT-FLOW-01", "snapshot": str(SNAPSHOT.relative_to(ROOT)),
                "trade_manifest_sha256": hashlib.sha256((SNAPSHOT / "manifest.json").read_bytes()).hexdigest(),
                "quote_manifest_sha256": hashlib.sha256((QUOTE_SNAPSHOT / "manifest.json").read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "outputs": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in outputs}}
    (OUT / "market_sip_flow_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({s: {k: v for k, v in summary.items() if not k.startswith("five_minute_")}
                      for s, summary in summaries.items()}, indent=2))


if __name__ == "__main__":
    main()
