"""Summarize one-session IEX top-of-book quote snapshots for Chapter 40.

Use ``--fetch`` to retrieve Alpaca historical IEX quotes using local .env
credentials. Without it, analysis reads the locally retained raw snapshot.
Only aggregate spread/size summaries and a plot are written to this directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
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
START_UTC = f"{SESSION_DATE}T14:30:00Z"  # 09:30 New York time
END_UTC = f"{SESSION_DATE}T14:35:00Z"    # 09:35 New York time
_LAST_API_REQUEST = 0.0
SNAPSHOT = ROOT / "datasets/raw/chapter40-sip-quotes-20261211"
COLORS = {"SPY": "#0072B2", "EFA": "#E69F00", "DBC": "#009E73"}


def read_env() -> dict[str, str]:
    values = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("'\"")
    values.update(os.environ)
    return values


def fetch() -> None:
    global _LAST_API_REQUEST
    env = read_env()
    key = env.get("ALPACA_API_KEY_ID") or env.get("ALPACA_API_KEY")
    secret = env.get("ALPACA_API_SECRET_KEY") or env.get("ALPACA_SECRET")
    if not key or not secret:
        raise SystemExit("Alpaca credentials are not configured in .env or environment")
    end_dt = datetime.fromisoformat(END_UTC.replace("Z", "+00:00"))
    if datetime.now(timezone.utc) - end_dt < pd.Timedelta(minutes=16):
        raise SystemExit("Historical SIP end time must be at least 15 minutes old; use a 16-minute safety margin")
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    files = []
    for symbol in SYMBOLS:
        quotes, token = [], None
        while True:
            params = {"start": START_UTC, "end": END_UTC,
                      "feed": "sip", "limit": "10000", "sort": "asc"}
            if token:
                params["page_token"] = token
            url = f"https://data.alpaca.markets/v2/stocks/{symbol}/quotes?{urlencode(params)}"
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
                raise RuntimeError(f"Alpaca quote request failed for {symbol}: HTTP {exc.code}: {detail}") from None
            except URLError as exc:
                raise RuntimeError(f"Alpaca quote request failed for {symbol}: {exc.reason}") from None
            page = payload.get("quotes")
            if not isinstance(page, list):
                raise RuntimeError(f"Alpaca response for {symbol} omitted the quotes array")
            quotes.extend(page)
            token = payload.get("next_page_token")
            if not token:
                break
        path = SNAPSHOT / f"{symbol}_sip_quotes.json"
        path.write_text(json.dumps({"provider": "Alpaca Market Data", "symbol": symbol,
                                    "feed": "sip", "date": SESSION_DATE, "quotes": quotes},
                                   separators=(",", ":")) + "\n")
        files.append({"path": path.name, "rows": len(quotes),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {"snapshot_id": SNAPSHOT.name, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "provider": "Alpaca Market Data", "feed": "sip", "product": "historical stock quotes",
                "session_date": SESSION_DATE, "request_window_utc": [START_UTC, END_UTC],
                "symbols": list(SYMBOLS), "files": files,
                "scope_note": "15-minute-delayed historical SIP quote records, consolidated across US exchanges; top-of-book only, not full depth."}
    (SNAPSHOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({f["path"]: f["rows"] for f in files}, indent=2))


def read_snap(symbol: str) -> pd.DataFrame:
    payload = json.loads((SNAPSHOT / f"{symbol}_sip_quotes.json").read_text())
    df = pd.DataFrame(payload["quotes"])
    if df.empty:
        raise RuntimeError(f"No SIP quote records returned for {symbol}")
    df["timestamp"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York")
    for col in ("bp", "ap", "bs", "as"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["mid"] = (df.bp + df.ap) / 2
    df["spread_bp"] = 1e4 * (df.ap - df.bp) / df.mid
    valid = (df.bp > 0) & (df.ap >= df.bp) & (df.bs > 0) & (df["as"] > 0)
    df = df[valid].copy().set_index("timestamp").sort_index()
    df = df.between_time("09:30", "16:00", inclusive="left")
    # One last valid venue quote per minute avoids overweighting bursty quote
    # message periods when comparing the session's time-of-day pattern.
    sampled = df.resample("1min").last().dropna(subset=["spread_bp"])
    return sampled


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    summaries, curves = {}, {}
    for symbol in SYMBOLS:
        df = read_snap(symbol)
        curves[symbol] = df["spread_bp"]
        summaries[symbol] = {"valid_minute_quotes": int(len(df)),
                             "median_spread_bp": float(df.spread_bp.median()),
                             "p90_spread_bp": float(df.spread_bp.quantile(.9)),
                             "median_bid_size_shares": float(df.bs.median()),
                             "median_ask_size_shares": float(df["as"].median()),
                             "median_spread_by_time_bp": {ts.strftime("%H:%M"): float(val)
                                                           for ts, val in df.spread_bp.items()}}
    fig, ax = plt.subplots(figsize=(8, 4))
    for symbol in SYMBOLS:
        series = curves[symbol]
        local_x = [ts.strftime("%H:%M") for ts in series.index]
        ax.plot(local_x, series.values, marker="o", linewidth=1.8,
                label=symbol, color=COLORS[symbol])
    xticks = [ts.strftime("%H:%M") for ts in curves[SYMBOLS[0]].index]
    ax.set_xticks(xticks)
    ax.set_xlabel("New York session time")
    ax.set_ylabel("Displayed SIP best bid/ask spread (basis points)")
    ax.set_title("Five-minute SIP top-of-book spread snapshots")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "market_sip_spreads.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    table = "\\begin{tabular}{lrrr}\\toprule\n"
    table += "Measure & SPY & EFA & DBC \\\\\n\\midrule\n"
    for label, key, fmt in (("Median spread (bp)", "median_spread_bp", ".2f"),
                            ("90th percentile spread (bp)", "p90_spread_bp", ".2f"),
                            ("Median displayed bid size (shares)", "median_bid_size_shares", ",.0f"),
                            ("Median displayed ask size (shares)", "median_ask_size_shares", ",.0f")):
        vals = [format(summaries[s][key], fmt) for s in SYMBOLS]
        table += label + " & " + " & ".join(vals) + " \\\\\n"
    table += "\\bottomrule\\end{tabular}\n"
    (OUT / "market_sip_spreads.tex").write_text(table)
    metrics = {"snapshot": str(SNAPSHOT.relative_to(ROOT)), "session_date": SESSION_DATE,
               "summaries": summaries,
               "method": "Valid uncrossed historical SIP quotes are sampled as the last quote per minute over a five-minute opening window.",
               "limitations": ["Five minutes on one date is a small descriptive sample, not a stable spread estimate.",
                               "Top-of-book quotes omit depth, queue priority, hidden liquidity, latency and the dealer's own executions.",
                               "The sample cannot establish strategy performance or profitability.",
                               "No dealer orders, fills, fees, hedges or realized P&L are observed."]}
    (OUT / "market_sip_spreads.json").write_text(json.dumps(metrics, indent=2) + "\n")
    names = ["market_sip_spreads.pdf", "market_sip_spreads.tex", "market_sip_spreads.json"]
    manifest = {"experiment_id": "C40-MKT-QUOTE-01", "snapshot": str(SNAPSHOT.relative_to(ROOT)),
                "source_manifest_sha256": hashlib.sha256((SNAPSHOT / "manifest.json").read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "outputs": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in names}}
    (OUT / "market_sip_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({s: {k: v for k, v in values.items() if k != "median_spread_by_time_bp"}
                      for s, values in summaries.items()}, indent=2))


if __name__ == "__main__":
    main()
