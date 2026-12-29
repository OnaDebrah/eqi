"""Describe Yahoo hourly volume profiles for the Chapter 39 VWAP example.

Run with ``--fetch`` to refresh the locally retained Yahoo snapshot. The
analysis itself reads only the resulting JSON, so the figures can be rebuilt
without another provider request.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SYMBOLS = ("SPY", "EFA", "DBC")
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
COLORS = dict(zip(SYMBOLS, (BLUE, ORANGE, GREEN)))
DEFAULT_SNAPSHOT = ROOT / "datasets/raw/chapter39-intraday-20261212"


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="fetch up to 2y hourly bars from Yahoo Finance")
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    return parser


def fetch(snapshot: Path) -> None:
    import yfinance as yf

    snapshot.mkdir(parents=True, exist_ok=True)
    records = []
    for symbol in SYMBOLS:
        frame = yf.Ticker(symbol).history(period="2y", interval="1h", auto_adjust=False,
                                          actions=False, prepost=False)
        if frame.empty or "Volume" not in frame:
            raise RuntimeError(f"Yahoo returned no hourly OHLCV bars for {symbol}")
        rows = []
        for ts, row in frame.iterrows():
            rows.append({"timestamp": pd.Timestamp(ts).isoformat(),
                         "open": float(row["Open"]), "high": float(row["High"]),
                         "low": float(row["Low"]), "close": float(row["Close"]),
                         "volume": int(row["Volume"])})
        payload = {"provider": "Yahoo Finance via yfinance", "symbol": symbol,
                   "interval": "1h", "period": "2y", "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                   "rows": rows}
        dest = snapshot / f"{symbol}_1h.json"
        dest.write_text(json.dumps(payload, separators=(",", ":")))
        records.append({"symbol": symbol, "path": dest.name, "rows": len(rows),
                        "first": rows[0]["timestamp"], "last": rows[-1]["timestamp"],
                        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()})
    manifest = {"snapshot_id": snapshot.name, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "provider": "Yahoo Finance", "interval": "1h", "symbols": list(SYMBOLS),
                "records": records,
                "limitations": ["OHLCV bars, not quotes, trades, order-book events or execution fills",
                                "Yahoo hourly-history availability and retention can change"]}
    (snapshot / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_profile(snapshot: Path, symbol: str) -> tuple[pd.Series, pd.Series, pd.DataFrame, int]:
    payload = json.loads((snapshot / f"{symbol}_1h.json").read_text())
    data = pd.DataFrame(payload["rows"])
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True).dt.tz_convert("America/New_York")
    data["session"] = data["timestamp"].dt.date
    data["clock"] = data["timestamp"].dt.strftime("%H:%M")
    # Keep regular-session hourly bars only; require all seven slots so short
    # sessions and partial Yahoo responses cannot distort normalized profiles.
    slots = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    data = data[data["clock"].isin(slots)].copy()
    counts = data.groupby("session")["clock"].nunique()
    complete = counts[counts == len(slots)].index
    data = data[data["session"].isin(complete)].copy()
    if data.empty:
        raise RuntimeError(f"No complete seven-bar sessions found for {symbol}")
    sessions = sorted(data["session"].unique())
    cut = int(len(sessions) * 2 / 3)
    train_days, test_days = set(sessions[:cut]), set(sessions[cut:])
    data["share"] = data["volume"] / data.groupby("session")["volume"].transform("sum")
    train = data[data["session"].isin(train_days)]
    test = data[data["session"].isin(test_days)]
    profile = train.groupby("clock")["share"].median().reindex(slots)
    test_profile = test.groupby("clock")["share"].median().reindex(slots)
    profile = profile / profile.sum()
    test_profile = test_profile / test_profile.sum()
    daily = data.groupby("session")["volume"].sum()
    return profile, test_profile, pd.DataFrame({"daily_volume": daily}), len(train_days)


def main() -> None:
    args = get_parser().parse_args()
    if args.fetch:
        fetch(args.snapshot)
    profiles, holdout_profiles, stats = {}, {}, {}
    for symbol in SYMBOLS:
        profiles[symbol], holdout_profiles[symbol], daily, train_sessions = load_profile(args.snapshot, symbol)
        stats[symbol] = {"complete_sessions": len(daily),
                         "training_sessions": train_sessions,
                         "holdout_sessions": len(daily) - train_sessions,
                         "median_daily_volume_shares": float(daily.daily_volume.median()),
                         "p10_daily_volume_shares": float(daily.daily_volume.quantile(.10)),
                         "p90_daily_volume_shares": float(daily.daily_volume.quantile(.90)),
                         "train_profile": {k: float(v) for k, v in profiles[symbol].items()},
                         "holdout_profile": {k: float(v) for k, v in holdout_profiles[symbol].items()},
                         "profile_total_variation": float(.5 * np.abs(profiles[symbol].values - holdout_profiles[symbol].values).sum())}

    slots = list(profiles[SYMBOLS[0]].index)
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    x = np.arange(len(slots))
    for symbol in SYMBOLS:
        ax.plot(x, profiles[symbol].values * 100, marker="o", linewidth=2,
                label=f"{symbol} training", color=COLORS[symbol])
        ax.plot(x, holdout_profiles[symbol].values * 100, marker=".", linewidth=1.3,
                linestyle="--", alpha=.72, label=f"{symbol} holdout", color=COLORS[symbol])
    ax.set_xticks(x, slots)
    ax.set_xlabel("New York session time (hourly bar start)")
    ax.set_ylabel("Median share of regular-session volume (%)")
    ax.set_title("Intraday volume profile: training template and held-out sample")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "market_volume_profiles.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    table = "\\begin{tabular}{lrrr}\\toprule\n"
    table += "Session time & SPY & EFA & DBC \\\\\n\\midrule\n"
    for slot in slots:
        vals = [f"{profiles[s][slot] * 100:.1f}\\%" for s in SYMBOLS]
        table += slot + " & " + " & ".join(vals) + " \\\\\n"
    table += "\\bottomrule\\end{tabular}\n"
    (OUT / "market_volume_profiles.tex").write_text(table)
    metrics = {"snapshot": str(args.snapshot.relative_to(ROOT)), "symbols": stats,
               "method": "Within each complete seven-bar regular session, divide each bar volume by that day's total; use the first two-thirds of sessions to estimate median local-time weights, renormalize, and compare with the final one-third holdout.",
               "schedule_interpretation": "The profile is a historical descriptive VWAP weight template, not a forecast guarantee or execution-cost observation.",
               "limitations": ["Hourly bars conceal within-hour sequencing and bid-ask spread.",
                               "No parent-order records, fills, order-book depth, trade direction or implementation shortfall are observed.",
                               "Only complete seven-bar sessions are retained; early closes are excluded.",
                               "ETF history and changing market structure limit inference to these proxies and sample."]}
    (OUT / "market_volume_profiles.json").write_text(json.dumps(metrics, indent=2) + "\n")
    output_names = ["market_volume_profiles.pdf", "market_volume_profiles.tex", "market_volume_profiles.json"]
    source_manifest = args.snapshot / "manifest.json"
    manifest = {"experiment_id": "C39-MKT-VWAP-01", "snapshot": str(args.snapshot.relative_to(ROOT)),
                "source_manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "outputs": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in output_names}}
    (OUT / "market_volume_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({s: {k: v for k, v in stats[s].items() if k != "hourly_profile"}
                      for s in SYMBOLS}, indent=2))


if __name__ == "__main__":
    main()
