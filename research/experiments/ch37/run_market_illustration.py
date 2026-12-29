"""Summarize daily-bar illiquidity proxies for SPY and IWM.

Run from the repository root with .venv/bin/python research/experiments/ch37/run_market_illustration.py
The raw Yahoo Finance snapshots are local experiment inputs and are not copied
into this script's outputs.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T152702Z"
BLUE, ORANGE = "#0072B2", "#E69F00"


def load(symbol: str) -> pd.DataFrame:
    path = SNAPSHOT / f"{'01' if symbol == 'SPY' else '03'}_yahoo_finance_yfinance_{symbol}.json"
    bars = json.loads(path.read_text())["payload"]["bars"]
    df = pd.DataFrame(bars)
    df["date"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York").dt.date
    df = df.set_index(pd.to_datetime(df["date"]))
    for col in ("Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["return"] = df["Close"].pct_change()
    # Amihud (2002): absolute daily return per unit of dollar trading volume.
    # Express dollar volume in USD millions, then scale the ratio by 1e6.
    dollar_volume = df["Close"] * df["Volume"]
    df["illiq"] = 1e12 * df["return"].abs() / dollar_volume.where(dollar_volume > 0)
    return df.dropna(subset=["return", "illiq"])


series = {s: load(s) for s in ("SPY", "IWM")}
start = max(x.index.min() for x in series.values())
end = min(x.index.max() for x in series.values())
rows = []
monthly = {}
for symbol, df in series.items():
    d = df.loc[start:end]
    roll = d["illiq"].rolling(252, min_periods=200).mean().dropna()
    monthly[symbol] = roll.resample("ME").last().dropna()
    rows.append({
        "symbol": symbol,
        "start": str(d.index.min().date()),
        "end": str(d.index.max().date()),
        "sessions": int(len(d)),
        "median_daily_dollar_volume_usd_m": float((d["Close"] * d["Volume"]).median() / 1e6),
        "median_illiq_x1e6": float(d["illiq"].median()),
        "mean_illiq_x1e6": float(d["illiq"].mean()),
        "p95_illiq_x1e6": float(d["illiq"].quantile(.95)),
        "median_rolling_252d_illiq_x1e6": float(roll.median()),
    })

table = "\\begin{tabular}{lrrrrr}\\toprule\n"
table += "ETF & Sessions & Median dollar volume (\\$m) & Median $10^6$ ILLIQ (USD m$^{-1}$) & Mean $10^6$ ILLIQ (USD m$^{-1}$) & 95th pct. (USD m$^{-1}$) \\\\\n\\midrule\n"
for r in rows:
    table += (f"{r['symbol']} & {r['sessions']:,} & {r['median_daily_dollar_volume_usd_m']:.1f} & "
              f"{r['median_illiq_x1e6']:.4f} & {r['mean_illiq_x1e6']:.4f} & {r['p95_illiq_x1e6']:.4f} \\\\\n")
table += "\\bottomrule\\end{tabular}\n"
(OUT / "market_illiq_summary.tex").write_text(table)

fig, ax = plt.subplots(figsize=(6.1, 3.2))
for symbol, color in (("SPY", BLUE), ("IWM", ORANGE)):
    ax.plot(monthly[symbol].index, monthly[symbol].values, color=color,
            lw=1.1, label=f"{symbol}: trailing 252-session mean")
ax.set_yscale("log")
ax.set_ylabel(r"$10^6$ Amihud ILLIQ (USD m$^{-1}$; log scale)")
ax.set_xlabel("Year")
ax.xaxis.set_major_locator(mdates.YearLocator(5))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(axis="y", alpha=.22)
ax.legend(frameon=False, fontsize=8)
fig.autofmt_xdate(rotation=0, ha="center")
fig.tight_layout()
fig.savefig(OUT / "market_illiq.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)

metrics = {
    "input_snapshot": "market-pilot-20261212T152702Z",
    "source": "Yahoo Finance daily OHLCV bars (yfinance response)",
    "common_start": str(start.date()),
    "common_end": str(end.date()),
    "rolling_window_sessions": 252,
    "metrics": rows,
    "limitations": [
        "Daily OHLCV does not contain quotes, trades, order-book depth, queue positions, or venue identifiers.",
        "Amihud is a low-frequency price-impact proxy, not a quoted/effective spread or a fill-cost estimate.",
        "Retrospectively split-adjusted prices and volumes are not point-in-time execution records.",
    ],
}
(OUT / "market_illiq_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
manifest = {
    "chapter": 37,
    "experiment": "C37-MKT-ILLIQ-01",
    "status": "exploratory_descriptive_market_data_illustration",
    "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    "method": "Amihud daily |return| / dollar volume in USD millions, scaled by 1e6; trailing 252-session mean",
    "inputs": {},
    "outputs": {},
}
for symbol, number in (("SPY", "01"), ("IWM", "03")):
    path = SNAPSHOT / f"{number}_yahoo_finance_yfinance_{symbol}.json"
    manifest["inputs"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for name in ("market_illiq_summary.tex", "market_illiq.pdf", "market_illiq_metrics.json"):
    path = OUT / name
    manifest["outputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
(OUT / "market_illiq_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(metrics, indent=2))
