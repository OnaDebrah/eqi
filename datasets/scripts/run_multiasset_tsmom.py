"""Run a private multi-asset time-series-momentum experiment.

Uses a fixed, diversified ETF proxy set chosen for Chapter 26's time-series
momentum illustration. The universe is not chosen from the observed returns.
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
DEFAULT_PANEL = "market-returns-market-pilot-20261212T152702Z-yahoo-only"
ASSETS = ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ", "DBC")
COSTS_BPS = (0, 5, 10, 25)
HOLDOUT_START = "2016-01"


def load_monthly(path: Path) -> dict[str, float]:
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
    months = sorted(month for month in grouped if month != first_month)
    if months and months[-1] == last_date.strftime("%Y-%m") and last_date.day < 20:
        months.pop()
    return {month: math.prod(1.0 + x for x in grouped[month]) - 1.0 for month in months}


def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(row["net_return"]) for row in rows]
    if not values:
        return {"months": 0}
    wealth = 1.0
    peak = 1.0
    drawdown = 0.0
    for r in values:
        wealth *= 1 + r
        peak = max(peak, wealth)
        drawdown = min(drawdown, wealth / peak - 1)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    years = len(values) / 12
    return {
        "months": len(values),
        "start_month": rows[0]["month"],
        "end_month": rows[-1]["month"],
        "cumulative_return": wealth - 1,
        "cagr": wealth ** (1 / years) - 1 if years and wealth > 0 else None,
        "annualized_volatility": std * math.sqrt(12),
        "sharpe_zero_cash_rate": statistics.mean(values) / std * math.sqrt(12) if std else None,
        "max_drawdown": drawdown,
        "average_exposure": statistics.mean(float(row["exposure"]) for row in rows),
        "traded_notional": sum(float(row["turnover"]) for row in rows),
    }


def run_path(
    months: list[str], returns: dict[str, dict[str, float]], weights_by_month: dict[str, dict[str, float]],
    symbols: tuple[str, ...], cost_bps: int, start_from_cash: bool = True,
) -> list[dict[str, Any]]:
    previous = {symbol: 0.0 for symbol in symbols}
    result = []
    for month in months:
        weights = weights_by_month[month]
        turnover = sum(abs(weights[symbol] - previous[symbol]) for symbol in symbols)
        gross = sum(weights[symbol] * returns[symbol][month] for symbol in symbols)
        cost = turnover * cost_bps / 10_000
        result.append({
            "month": month,
            "gross_return": gross,
            "net_return": (1 + gross) * (1 - cost) - 1,
            "turnover": turnover,
            "exposure": sum(abs(weight) for weight in weights.values()),
        })
        previous = weights
    return result


def weights_for_signal(
    all_months: list[str], target_months: list[str], returns: dict[str, dict[str, float]], assets: tuple[str, ...],
    *, equal_weight: bool,
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    month_index = {month: i for i, month in enumerate(all_months)}
    for month in target_months:
        if equal_weight:
            result[month] = {symbol: 1 / len(assets) for symbol in assets}
            continue
        i = month_index[month]
        lookback_months = all_months[i - 12:i]
        scores = {
            symbol: math.prod(1 + returns[symbol][m] for m in lookback_months) - 1
            for symbol in assets
        }
        active = [symbol for symbol, score in scores.items() if score > 0]
        weight = 1 / len(active) if active else 0.0
        result[month] = {symbol: weight if symbol in active else 0.0 for symbol in assets}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default=DEFAULT_PANEL)
    args = parser.parse_args()
    panel_dir = PRIVATE / args.panel
    output = PRIVATE / "multiasset-tsmom-eleven-etfs-v1"
    output.mkdir(parents=True, exist_ok=True)
    asset_returns = {
        symbol: load_monthly(panel_dir / f"{symbol.lower()}_daily_returns.csv")
        for symbol in ASSETS
    }
    common = sorted(set.intersection(*(set(series) for series in asset_returns.values())))
    if len(common) <= 12:
        raise SystemExit("Insufficient common monthly history for a 12-month signal")
    returns = {symbol: {month: asset_returns[symbol][month] for month in common} for symbol in ASSETS}
    eligible_months = common[12:]

    # Construct portfolio weights using 12 completed months ending at the
    # prior month-end, then apply them to the following month's return.
    tsmom_weights = weights_for_signal(common, eligible_months, returns, ASSETS, equal_weight=False)
    equal_weights = weights_for_signal(common, eligible_months, returns, ASSETS, equal_weight=True)
    paths: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for strategy, weight_map in (
        ("12m_tsmom_equal_weight_active", tsmom_weights),
        ("equal_weight_buy_hold", equal_weights),
    ):
        for cost_bps in COSTS_BPS:
            full = run_path(eligible_months, returns, weight_map, ASSETS, cost_bps)
            # At the holdout boundary, restart from cash and pay to establish
            # the first holdout target weights; signals still use prior data.
            holdout_months = [month for month in eligible_months if month >= HOLDOUT_START]
            holdout = run_path(holdout_months, returns, weight_map, ASSETS, cost_bps)
            for period, selected in (("full_common_sample", full), ("chronological_holdout_from_2016", holdout)):
                summaries.append({
                    "strategy": strategy,
                    "period": period,
                    "cost_bps_per_dollar_traded": cost_bps,
                    **stats(selected),
                })
            for row in full:
                paths.append({
                    "month": row["month"],
                    "strategy": strategy,
                    "cost_bps_per_dollar_traded": cost_bps,
                    **row,
                    "active_assets": ";".join(symbol for symbol, weight in weight_map[row["month"]].items() if weight > 0),
                })

    with (output / "monthly_strategy_returns.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paths[0]))
        writer.writeheader()
        writer.writerows(paths)
    with (output / "strategy_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    manifest = {
        "status": "private_internal_experiment",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_panel": args.panel,
        "universe": list(ASSETS),
        "universe_note": "Fixed diversified ETF proxy set: US and international equities, Treasury duration, investment-grade credit, gold, real estate, and commodities.",
        "strategies": {
            "12m_tsmom_equal_weight_active": "each asset is long when its prior 12 completed monthly total returns compound above zero; equal-weight currently positive assets; otherwise hold cash",
            "equal_weight_buy_hold": "equal-weight long-only portfolio across all eleven assets",
        },
        "timing": "Use only prior 12 completed monthly returns to determine weights for the next month's close-to-close return.",
        "cost_scenarios_bps_per_dollar_traded": list(COSTS_BPS),
        "holdout_start_month": HOLDOUT_START,
        "holdout_accounting": "Restart at zero weights in the first holdout month and charge the full entry turnover.",
        "cash_return_assumption": 0.0,
        "limitations": [
            "ETF proxies are not futures total-return indices and have fees, tracking error, and changing liquidity.",
            "The fixed ETF set is not a point-in-time investable universe; data start dates differ and common-start selection creates its own scope limitation.",
            "Yahoo adjusted returns are retrospective and not point-in-time source vintages.",
            "Zero cash return, no financing, taxes, and simplified turnover costs can materially affect results.",
            "Results are exploratory, not optimized and not evidence of persistent alpha; no market data will be distributed.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Created private multi-asset TSMOM experiment: {output.relative_to(ROOT)}")
    print(f"Common sample: {len(eligible_months)} months, {eligible_months[0]} to {eligible_months[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
