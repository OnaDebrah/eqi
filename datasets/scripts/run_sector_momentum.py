"""Evaluate a private 12-1 sector cross-sectional momentum illustration.

The fixed universe is the nine long-running Select Sector SPDR ETFs. The
universe is chosen for Chapter 26's ranking illustration, not from observed
strategy performance. It remains an ETF proxy universe, not individual stocks.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "datasets" / "private"
DEFAULT_PANEL = "market-returns-market-pilot-20261212T152214Z-yahoo-only"
SECTORS = ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")
N_LONG = 3
N_SHORT = 3
COSTS_BPS = (0, 5, 10, 25)
HOLDOUT_START = "2016-01"


def monthly_total_returns(path: Path) -> dict[str, float]:
    daily = list(csv.DictReader(path.open(newline="")))
    if not daily:
        raise SystemExit(f"Empty daily return file: {path}")
    first_month = daily[0]["date"][:7]
    last_date = datetime.strptime(daily[-1]["date"], "%Y-%m-%d").date()
    grouped: dict[str, list[float]] = {}
    for row in daily:
        value = row.get("yahoo_adj_close_total_return")
        if value:
            grouped.setdefault(row["date"][:7], []).append(float(value))
    months = sorted(grouped)
    complete_months = [month for month in months if month != first_month]
    if complete_months and complete_months[-1] == last_date.strftime("%Y-%m") and last_date.day < 20:
        complete_months.pop()
    return {
        month: math.prod(1.0 + r for r in grouped[month]) - 1.0
        for month in complete_months
    }


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(row["net_return"]) for row in rows]
    if not values:
        return {"months": 0}
    wealth = 1.0
    peak = 1.0
    max_drawdown = 0.0
    for value in values:
        wealth *= 1.0 + value
        peak = max(peak, wealth)
        max_drawdown = min(max_drawdown, wealth / peak - 1.0)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    mean = statistics.mean(values)
    years = len(values) / 12
    return {
        "months": len(values),
        "start_month": rows[0]["month"],
        "end_month": rows[-1]["month"],
        "cumulative_return": wealth - 1,
        "cagr": wealth ** (1 / years) - 1 if years and wealth > 0 else None,
        "annualized_volatility": std * math.sqrt(12),
        "sharpe_zero_cash_rate": mean / std * math.sqrt(12) if std else None,
        "max_drawdown": max_drawdown,
        "average_gross_exposure": statistics.mean(float(row["gross_exposure"]) for row in rows),
        "total_traded_notional": sum(float(row["turnover"]) for row in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default=DEFAULT_PANEL)
    args = parser.parse_args()
    panel_dir = PRIVATE / args.panel
    output = PRIVATE / "sector-momentum-12-1-nine-etfs-v1"
    output.mkdir(parents=True, exist_ok=True)

    asset_returns = {
        symbol: monthly_total_returns(panel_dir / f"{symbol.lower()}_daily_returns.csv")
        for symbol in SECTORS
    }
    months = sorted(set.intersection(*(set(series) for series in asset_returns.values())))
    if len(months) < 14:
        raise SystemExit("Insufficient common monthly history for a 12-1 strategy")
    scores_by_month: dict[str, dict[str, float]] = {}
    holdings: list[dict[str, Any]] = []
    for i, month in enumerate(months):
        if i < 12:
            continue
        # 12-1: use the prior 12-month window but skip its most recent
        # completed month, avoiding a short-horizon reversal component.
        signal_months = months[i - 12:i - 1]
        scores = {
            symbol: math.prod(1.0 + asset_returns[symbol][signal_month] for signal_month in signal_months) - 1.0
            for symbol in SECTORS
        }
        ranked = sorted(scores, key=lambda symbol: (scores[symbol], symbol))
        shorts = ranked[:N_SHORT]
        longs = ranked[-N_LONG:]
        scores_by_month[month] = scores
        long_short_weights = {symbol: 0.0 for symbol in SECTORS}
        for symbol in longs:
            long_short_weights[symbol] = 0.5 / N_LONG
        for symbol in shorts:
            long_short_weights[symbol] = -0.5 / N_SHORT
        equal_weights = {symbol: 1.0 / len(SECTORS) for symbol in SECTORS}
        long_short_return = sum(long_short_weights[symbol] * asset_returns[symbol][month] for symbol in SECTORS)
        equal_weight_return = sum(equal_weights[symbol] * asset_returns[symbol][month] for symbol in SECTORS)
        holdings.append({
            "month": month,
            "top3": ";".join(longs),
            "bottom3": ";".join(shorts),
            "long_short_weights": long_short_weights,
            "equal_weights": equal_weights,
            "long_short_gross_return": long_short_return,
            "equal_weight_gross_return": equal_weight_return,
        })

    score_rows = [
        {"month": month, "symbol": symbol, "prior_12m_skip_1m_return": score}
        for month, scores in scores_by_month.items()
        for symbol, score in sorted(scores.items())
    ]
    with (output / "monthly_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["month", "symbol", "prior_12m_skip_1m_return"])
        writer.writeheader()
        writer.writerows(score_rows)

    monthly_results: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for strategy, gross_key, weight_key in (
        ("top3_bottom3_long_short", "long_short_gross_return", "long_short_weights"),
        ("equal_weight_sectors", "equal_weight_gross_return", "equal_weights"),
    ):
        previous_weights = {symbol: 0.0 for symbol in SECTORS}
        for holding in holdings:
            weights = holding[weight_key]
            turnover = sum(abs(weights[symbol] - previous_weights[symbol]) for symbol in SECTORS)
            gross_exposure = sum(abs(weight) for weight in weights.values())
            for cost_bps in COSTS_BPS:
                cost = turnover * cost_bps / 10_000
                net = (1 + holding[gross_key]) * (1 - cost) - 1
                monthly_results.append({
                    "month": holding["month"],
                    "strategy": strategy,
                    "cost_bps_per_dollar_traded": cost_bps,
                    "gross_return": holding[gross_key],
                    "net_return": net,
                    "turnover": turnover,
                    "gross_exposure": gross_exposure,
                    "top3": holding["top3"],
                    "bottom3": holding["bottom3"],
                })
            previous_weights = weights

        for cost_bps in COSTS_BPS:
            # Recompute one cost path for each scenario. For a holdout view,
            # the portfolio starts in cash at its first month and pays entry
            # costs to establish that month's target weights.
            cost_path: list[dict[str, Any]] = []
            prior = {symbol: 0.0 for symbol in SECTORS}
            for holding in holdings:
                weights = holding[weight_key]
                turnover = sum(abs(weights[symbol] - prior[symbol]) for symbol in SECTORS)
                cost = turnover * cost_bps / 10_000
                cost_path.append({
                    "month": holding["month"],
                    "net_return": (1 + holding[gross_key]) * (1 - cost) - 1,
                    "turnover": turnover,
                    "gross_exposure": sum(abs(weight) for weight in weights.values()),
                })
                prior = weights
            for period, selected in (
                ("full_common_sample", cost_path),
                ("chronological_holdout_from_2016", [row for row in cost_path if row["month"] >= HOLDOUT_START]),
            ):
                # Reset turnover at the holdout boundary and charge the full
                # trade needed to establish that month's target allocation.
                if period == "chronological_holdout_from_2016" and selected:
                    start_holding = next(h for h in holdings if h["month"] == selected[0]["month"])
                    weights = start_holding[weight_key]
                    entry_turnover = sum(abs(weight) for weight in weights.values())
                    start_row = selected[0]
                    start_row["net_return"] = (1 + start_holding[gross_key]) * (1 - entry_turnover * cost_bps / 10_000) - 1
                    start_row["turnover"] = entry_turnover
                summaries.append({
                    "strategy": strategy,
                    "period": period,
                    "cost_bps_per_dollar_traded": cost_bps,
                    **metrics(selected),
                })

    with (output / "monthly_strategy_returns.csv").open("w", newline="") as handle:
        fields = list(monthly_results[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(monthly_results)
    with (output / "strategy_summary.csv").open("w", newline="") as handle:
        fields = list(summaries[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)

    manifest = {
        "status": "private_internal_experiment",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_panel": args.panel,
        "universe": list(SECTORS),
        "universe_note": "Nine established Select Sector SPDR ETF proxies; not a point-in-time stock universe and not futures replication.",
        "strategies": {
            "top3_bottom3_long_short": "equal-weight top three and bottom three by prior 12-month cumulative total return, skipping the most recent completed month; 50% long and 50% short gross exposure",
            "equal_weight_sectors": "equal-weight long-only benchmark across all nine sector ETFs",
        },
        "signal_timing": "At month-end, rank using information through the month before the most recent completed month; apply target weights to the following month's close-to-close returns.",
        "cost_scenarios_bps_per_dollar_traded": list(COSTS_BPS),
        "holdout_start_month": HOLDOUT_START,
        "holdout_accounting": "Restart at zero weights in the first holdout month and charge the full entry turnover.",
        "cash_return_assumption": 0.0,
        "shorting_assumption": "No borrow fees, rebate, margin, or financing cost; short-leg costs are represented only by stated turnover sensitivities.",
        "limitations": [
            "ETF sector returns are proxies and do not establish stock-level cross-sectional momentum.",
            "The universe is fixed using established ETF histories; constituent membership and survivorship are not modeled.",
            "Yahoo adjusted returns are retrospective and not point-in-time source vintages.",
            "Results are descriptive and exploratory; the universe and strategy were selected for pedagogical fit, not optimized for performance.",
            "No raw or derived market data are to be distributed.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Created private sector-momentum experiment: {output.relative_to(ROOT)}")
    print(f"Common monthly sample: {len(holdings)} months, {holdings[0]['month']} to {holdings[-1]['month']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
