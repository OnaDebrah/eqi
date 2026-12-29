"""Build a market-data-conditioned cost and capacity scenario for Chapter 38.

Run from the repository root:
    MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch38/run_market_illustration.py

This reads only local Yahoo Finance daily-bar snapshots. It does not retrieve
quote, trade, order-book, or broker execution data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evoquant.execution.costs import PowerLawCostModel, capacity_aum

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T152702Z"
COLORS = {"SPY": "#0072B2", "EFA": "#009E73", "DBC": "#D55E00"}
MODEL = PowerLawCostModel(c_bp=3.3, eta=0.5, delta=0.5)
TURNOVERS = (1.0, 3.0, 10.0)
REBALANCES, DAYS_PER_TRADE, PARTICIPATION_CAP = 252, 1.0, 0.10
GROSS_ALPHA_BP, ORDER_NOTIONAL = 400.0, 1_000_000.0


def load_snapshot(path: Path) -> tuple[str, pd.DataFrame]:
    payload = json.loads(path.read_text())
    bars = pd.DataFrame(payload["payload"]["bars"])
    timestamps = pd.to_datetime(bars["t"], utc=True)
    bars["date"] = (timestamps.dt.tz_convert("America/New_York")
                    .dt.tz_localize(None).dt.normalize())
    bars = bars.set_index("date").sort_index()
    for column in ("Close", "Volume"):
        bars[column] = pd.to_numeric(bars[column], errors="coerce")
    bars["return"] = bars["Close"].pct_change()
    bars["dollar_volume"] = bars["Close"] * bars["Volume"]
    bars["adv_60"] = bars["dollar_volume"].rolling(60, min_periods=60).median()
    bars["sigma_20_bp"] = bars["return"].rolling(20, min_periods=20).std(ddof=1) * 1e4
    return payload["symbol"], bars


inputs = {}
paths = sorted(SNAPSHOT.glob("*_yahoo_finance_yfinance_*.json"))
for path in paths:
    symbol, frame = load_snapshot(path)
    inputs[symbol] = {"path": path, "bars": frame}
if len(inputs) < 3:
    raise RuntimeError(f"Expected a multi-asset Yahoo snapshot; found {len(inputs)} symbols")

common_start = max(x["bars"].index.min() for x in inputs.values())
common_end = min(x["bars"].index.max() for x in inputs.values())
summary_rows = []
for symbol, item in sorted(inputs.items()):
    df = item["bars"].loc[common_start:common_end].dropna(subset=["adv_60", "sigma_20_bp"])
    adv = float(df["adv_60"].median())
    sigma = float(df["sigma_20_bp"].median())
    participation_1m = ORDER_NOTIONAL / adv
    summary_rows.append({
        "symbol": symbol,
        "sessions": int(len(df)),
        "median_adv_usd_m": adv / 1e6,
        "median_daily_vol_bp": sigma,
        "one_million_usd_participation_pct": participation_1m * 100.0,
        "modeled_cost_1m_bp": MODEL.cost_bp(participation_1m, sigma),
        "model_cost_at_1pct_bp": MODEL.cost_bp(0.01, sigma),
        "model_cost_at_5pct_bp": MODEL.cost_bp(0.05, sigma),
        "model_cost_at_10pct_bp": MODEL.cost_bp(0.10, sigma),
        "historical_p95_cost_at_10pct_bp": float(
            np.nanpercentile(MODEL.c_bp + MODEL.eta * df["sigma_20_bp"] * np.sqrt(0.10), 95)),
    })

summary = {row["symbol"]: row for row in summary_rows}
# Select assets that bracket the observed median dollar ADV in the 11-ETF pilot:
# highest ADV, median-ranked ADV, and lowest ADV.
adv_ranked = sorted(summary_rows, key=lambda row: row["median_adv_usd_m"])
selected = [adv_ranked[-1]["symbol"], adv_ranked[len(adv_ranked) // 2]["symbol"], adv_ranked[0]["symbol"]]
if set(selected) != {"SPY", "EFA", "DBC"}:
    raise RuntimeError(f"The intended high/median/low ADV selection changed: {selected}")

scan_rows = []
for row in adv_ranked:
    scan_rows.append([
        row["symbol"], f"{row['median_adv_usd_m']:,.1f}",
        f"{row['median_daily_vol_bp']:.1f}",
        f"{row['one_million_usd_participation_pct']:.3f}",
        f"{row['modeled_cost_1m_bp']:.2f}",
    ])


def write_table(name: str, headers: list[str], rows: list[list[str]], spec: str) -> None:
    result = "\\begin{tabular}{" + spec + "}\\toprule\n"
    result += " & ".join(headers) + " \\\\\n\\midrule\n"
    result += "\n".join(" & ".join(row) + " \\\\" for row in rows)
    result += "\n\\bottomrule\\end{tabular}\n"
    (OUT / f"{name}.tex").write_text(result)


write_table("market_cost_scan", ["ETF", "Median ADV (\\$m)", "Daily $\\sigma$ (bp)",
                                  "\\$1m participation (\\%)", "Modeled cost (bp)"],
            scan_rows, "lrrrr")

capacity_rows = []
for turnover in TURNOVERS:
    row = [f"{turnover:.0%}".replace("%", r"\%")]
    for symbol in selected:
        data = summary[symbol]
        capacity = capacity_aum(
            GROSS_ALPHA_BP, MODEL, turnover, REBALANCES, DAYS_PER_TRADE,
            data["median_adv_usd_m"] * 1e6, data["median_daily_vol_bp"],
            participation_cap=PARTICIPATION_CAP)
        if capacity["binding"] != "participation_cap":
            raise RuntimeError(f"Expected participation cap to bind for {symbol}, {turnover}: {capacity}")
        row.append(f"\\${capacity['capacity'] / 1e9:,.2f}bn")
    capacity_rows.append(row)
write_table("market_capacity", ["Annual turnover", *selected], capacity_rows, "lrrr")

# One-way cost curve across a readable, common participation axis.
participation = np.linspace(0.001, PARTICIPATION_CAP, 150)
fig, ax = plt.subplots(figsize=(6.1, 3.3))
for symbol in selected:
    sigma = summary[symbol]["median_daily_vol_bp"]
    cost = MODEL.c_bp + MODEL.eta * sigma * np.sqrt(participation)
    ax.plot(participation * 100, cost, color=COLORS[symbol], lw=1.8,
            label=f"{symbol} (ADV \\${summary[symbol]['median_adv_usd_m']:,.0f}m)")
ax.axhline(MODEL.c_bp, color="#555555", lw=1, ls="--", label="Cost floor: 3.3 bp")
ax.set_xlim(0, PARTICIPATION_CAP * 100)
ax.set_xticks(np.arange(0, 11, 2))
ax.set_xlabel("One-day order participation in trailing ADV (%)")
ax.set_ylabel("Modeled one-way cost (bp of notional)")
ax.grid(axis="both", alpha=.22)
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "market_cost_curve.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)

metrics = {
    "experiment": "C38-MKT-COST-01",
    "status": "exploratory_market_data_conditioned_scenario",
    "snapshot": "market-pilot-20261212T152702Z",
    "source": "Yahoo Finance split-adjusted daily OHLCV bars",
    "common_start": str(common_start.date()),
    "common_end": str(common_end.date()),
    "rolling_adv_sessions": 60,
    "rolling_volatility_sessions": 20,
    "model_assumptions": {
        "cost_floor_bp": MODEL.c_bp,
        "eta": MODEL.eta,
        "delta": MODEL.delta,
        "annual_gross_alpha_bp_scenario": GROSS_ALPHA_BP,
        "rebalances_per_year": REBALANCES,
        "days_per_trade": DAYS_PER_TRADE,
        "participation_cap": PARTICIPATION_CAP,
        "turnover_scenarios": list(TURNOVERS),
        "one_million_usd_order": ORDER_NOTIONAL,
    },
    "asset_selection": {
        "candidate_count": len(summary_rows),
        "rule": "highest, median-ranked, and lowest median 60-session ADV across the common 11-ETF sample",
        "selected": selected,
    },
    "candidate_scan": summary_rows,
    "limitations": [
        "No quotes, trades, order-book depth, actual fills, decision timestamps, or broker execution records are available in these daily bars.",
        "Cost floor and impact coefficient are assumptions, not estimated or calibrated from these ETFs.",
        "The 400 bp annual alpha and turnover inputs are scenarios, not observed strategy returns.",
        "Capacity is conditional on a one-day execution horizon and 10% ADV cap; it is not a fund AUM recommendation or market-impact forecast.",
        "Retrospective split-adjusted daily bars are descriptive inputs, not point-in-time execution prices.",
    ],
}
(OUT / "market_cost_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
with (OUT / "market_cost_scan.csv").open("w") as f:
    f.write("symbol,median_adv_usd_m,median_daily_vol_bp,one_million_usd_participation_pct,modeled_cost_1m_bp\n")
    for row in summary_rows:
        f.write(f"{row['symbol']},{row['median_adv_usd_m']:.8f},{row['median_daily_vol_bp']:.8f},"
                f"{row['one_million_usd_participation_pct']:.8f},{row['modeled_cost_1m_bp']:.8f}\n")

manifest = {
    "chapter": 38,
    "experiment": "C38-MKT-COST-01",
    "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    "code": str(Path(__file__).relative_to(ROOT)),
    "inputs": {str(item["path"].relative_to(ROOT)): hashlib.sha256(item["path"].read_bytes()).hexdigest()
               for item in inputs.values()},
    "outputs": {},
}
manifest["inputs"][manifest["code"]] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for name in ("market_cost_scan.tex", "market_capacity.tex", "market_cost_curve.pdf",
             "market_cost_metrics.json", "market_cost_scan.csv"):
    path = OUT / name
    manifest["outputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
(OUT / "market_cost_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"common_start": metrics["common_start"], "common_end": metrics["common_end"],
                  "selected": selected, "candidate_scan": summary_rows,
                  "capacity_rows": capacity_rows, "limitations": metrics["limitations"]}, indent=2))
