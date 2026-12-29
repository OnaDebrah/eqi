"""Run a private formation/test pairs-trading experiment for Chapter 28.

Pairs are selected only from the fixed nine-sector ETF universe and formation
sample. The experiment is exploratory: ETFs proxy for sectors and do not
replace a point-in-time stock universe or a tradable borrow/quote history.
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

import numpy as np
from statsmodels.tsa.stattools import coint

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "datasets" / "private"
DEFAULT_PANEL = "market-returns-market-pilot-20261212T152214Z-yahoo-only"
ASSETS = ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")
FORMATION_START = "2000-01-01"
FORMATION_END = "2009-12-31"
TEST_START = "2010-01-01"
HOLDOUT_START = "2016-01-01"
COSTS_BPS = (0, 10, 25)


def load_panel(panel_dir: Path) -> tuple[list[str], dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    prices: dict[str, dict[str, float]] = {}
    returns: dict[str, dict[str, float]] = {}
    for symbol in ASSETS:
        prices[symbol] = {}
        returns[symbol] = {}
        with (panel_dir / f"{symbol.lower()}_daily_returns.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                level = row.get("yahoo_adj_close_total_return_basis")
                daily_return = row.get("yahoo_adj_close_total_return")
                if level:
                    prices[symbol][row["date"]] = float(level)
                if daily_return:
                    returns[symbol][row["date"]] = float(daily_return)
    dates = sorted(set.intersection(*(set(prices[symbol]) for symbol in ASSETS)))
    return dates, prices, returns


def bh_qvalues(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    qvalues = [1.0] * len(pvalues)
    running = 1.0
    count = len(pvalues)
    for rank_index in range(count - 1, -1, -1):
        original = order[rank_index]
        rank = rank_index + 1
        running = min(running, pvalues[original] * count / rank)
        qvalues[original] = min(1.0, running)
    return qvalues


def select_pairs(dates: list[str], prices: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    formation = [day for day in dates if FORMATION_START <= day <= FORMATION_END]
    rows = []
    for i, left in enumerate(ASSETS):
        for right in ASSETS[i + 1:]:
            y = np.log(np.array([prices[left][day] for day in formation], dtype=float))
            x = np.log(np.array([prices[right][day] for day in formation], dtype=float))
            beta, alpha = np.polyfit(x, y, 1)
            residuals = y - alpha - beta * x
            try:
                _, pvalue, _ = coint(y, x, trend="c", autolag="aic")
                test_status = "ok"
            except Exception as exc:
                pvalue = 1.0
                test_status = type(exc).__name__
            norm_y = np.exp(y - y[0])
            norm_x = np.exp(x - x[0])
            distance = float(np.sum((norm_y - norm_x) ** 2))
            rows.append({
                "left": left,
                "right": right,
                "formation_start": formation[0],
                "formation_end": formation[-1],
                "observations": len(formation),
                "distance": distance,
                "alpha": float(alpha),
                "beta": float(beta),
                "residual_mean": float(np.mean(residuals)),
                "residual_std": float(np.std(residuals, ddof=1)),
                "coint_pvalue": float(pvalue),
                "test_status": test_status,
            })
    qvalues = bh_qvalues([row["coint_pvalue"] for row in rows])
    for row, qvalue in zip(rows, qvalues):
        row["coint_qvalue_bh"] = qvalue
        row["bh_5pct_selected"] = qvalue <= 0.05
    return rows


def update_state(state: int, cooldown: bool, z: float) -> tuple[int, bool, bool]:
    stopped = False
    if state == 0:
        if cooldown:
            if abs(z) < 2.0:
                cooldown = False
            else:
                return 0, cooldown, stopped
        if z >= 2.0:
            state = -1
        elif z <= -2.0:
            state = 1
    elif abs(z) >= 4.0:
        state = 0
        cooldown = True
        stopped = True
    elif (state == 1 and z >= -0.5) or (state == -1 and z <= 0.5):
        state = 0
    return state, cooldown, stopped


def run_portfolio(
    selected_pairs: list[dict[str, Any]], dates: list[str], prices: dict[str, dict[str, float]],
    returns: dict[str, dict[str, float]], cost_bps: int, borrow_apr: float = 0.03,
) -> list[dict[str, Any]]:
    test_dates = [day for day in dates if day >= TEST_START]
    if not selected_pairs:
        return [{"date": day, "gross_return": 0.0, "net_return": 0.0, "cost": 0.0, "borrow_cost": 0.0,
                 "turnover": 0.0, "gross_exposure": 0.0, "active_pairs": 0, "entry_events": 0,
                 "exit_events": 0, "stop_events": 0} for day in test_dates]

    pair_state = {f"{p['left']}/{p['right']}": {"position": 0, "cooldown": False} for p in selected_pairs}
    previous_weights = {symbol: 0.0 for symbol in ASSETS}
    output = []
    pair_scale = 1.0 / len(selected_pairs)
    for day_index, day in enumerate(test_dates):
        # Carry positions through today's close-to-close return, then use
        # today's close to update targets and charge costs at today's close.
        gross = sum(previous_weights[symbol] * returns[symbol].get(day, 0.0) for symbol in ASSETS)
        short_exposure = sum(max(0.0, -weight) for weight in previous_weights.values())
        borrow_cost = short_exposure * borrow_apr / 252.0
        next_weights = {symbol: 0.0 for symbol in ASSETS}
        stops = 0
        entries = 0
        exits = 0
        if day_index < len(test_dates) - 1:
            for pair in selected_pairs:
                left, right = pair["left"], pair["right"]
                pair_key = f"{left}/{right}"
                log_y = math.log(prices[left][day])
                log_x = math.log(prices[right][day])
                z = (log_y - pair["alpha"] - pair["beta"] * log_x - pair["residual_mean"]) / pair["residual_std"]
                state = pair_state[pair_key]
                previous_position = state["position"]
                position, cooldown, stopped = update_state(previous_position, state["cooldown"], z)
                state.update({"position": position, "cooldown": cooldown})
                stops += int(stopped)
                entries += int(previous_position == 0 and position != 0)
                exits += int(previous_position != 0 and position == 0)
                if position:
                    norm = 1.0 + abs(pair["beta"])
                    next_weights[left] += position * pair_scale / norm
                    next_weights[right] += -position * pair["beta"] * pair_scale / norm
        turnover = sum(abs(next_weights[symbol] - previous_weights[symbol]) for symbol in ASSETS)
        cost = turnover * cost_bps / 10_000.0
        net = gross - borrow_cost - cost
        output.append({
            "date": day,
            "gross_return": gross,
            "net_return": net,
            "cost": cost,
            "borrow_cost": borrow_cost,
            "turnover": turnover,
            "gross_exposure": sum(abs(weight) for weight in previous_weights.values()),
            "active_pairs": sum(state["position"] != 0 for state in pair_state.values()),
            "entry_events": entries,
            "exit_events": exits,
            "stop_events": stops,
        })
        previous_weights = next_weights
    return output


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(row["net_return"]) for row in rows]
    if not values:
        return {"observations": 0}
    wealth = 1.0
    peak = 1.0
    drawdown = 0.0
    for value in values:
        wealth *= 1.0 + value
        peak = max(peak, wealth)
        drawdown = min(drawdown, wealth / peak - 1.0)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    years = len(values) / 252.0
    return {
        "observations": len(values),
        "start_date": rows[0]["date"],
        "end_date": rows[-1]["date"],
        "cumulative_return": wealth - 1.0,
        "cagr": wealth ** (1.0 / years) - 1.0 if wealth > 0 else None,
        "annualized_volatility": std * math.sqrt(252.0),
        "sharpe_zero_cash_rate": statistics.mean(values) / std * math.sqrt(252.0) if std else None,
        "max_drawdown": drawdown,
        "average_gross_exposure": statistics.mean(float(row["gross_exposure"]) for row in rows),
        "turnover_total": sum(float(row["turnover"]) for row in rows),
        "borrow_cost_total": sum(float(row["borrow_cost"]) for row in rows),
        "stop_events": sum(int(row["stop_events"]) for row in rows),
        "entry_events": sum(int(row["entry_events"]) for row in rows),
        "exit_events": sum(int(row["exit_events"]) for row in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default=DEFAULT_PANEL)
    args = parser.parse_args()
    panel_dir = PRIVATE / args.panel
    dates, prices, returns = load_panel(panel_dir)
    pairs = select_pairs(dates, prices)
    distance_top3 = sorted(pairs, key=lambda row: row["distance"])[:3]
    coint_bh = [row for row in pairs if row["bh_5pct_selected"]]
    strategies = {"distance_top3": distance_top3, "cointegration_bh_5pct": coint_bh}
    output = PRIVATE / "chapter28-pairs-nine-sector-etfs-v1"
    output.mkdir(parents=True, exist_ok=True)

    with (output / "formation_pair_diagnostics.csv").open("w", newline="") as handle:
        fields = list(pairs[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(pairs, key=lambda row: row["distance"]))

    strategy_paths: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    selection_manifest = {}
    for name, selected in strategies.items():
        selection_manifest[name] = [f"{pair['left']}/{pair['right']}" for pair in selected]
        for cost_bps in COSTS_BPS:
            path = run_portfolio(selected, dates, prices, returns, cost_bps)
            for row in path:
                strategy_paths.append({"strategy": name, "cost_bps_per_dollar_traded": cost_bps, **row})
            for period, subset in (
                ("test_2010_onward", path),
                ("chronological_window_2016_onward", [row for row in path if row["date"] >= HOLDOUT_START]),
            ):
                summaries.append({
                    "strategy": name,
                    "period": period,
                    "cost_bps_per_dollar_traded": cost_bps,
                    **metrics(subset),
                })

    with (output / "daily_strategy_returns.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(strategy_paths[0]))
        writer.writeheader()
        writer.writerows(strategy_paths)
    with (output / "strategy_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    manifest = {
        "status": "private_internal_experiment",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_panel": args.panel,
        "universe": list(ASSETS),
        "formation_window": [FORMATION_START, FORMATION_END],
        "test_start": TEST_START,
        "holdout_diagnostic_start": HOLDOUT_START,
        "formation_pair_count": len(pairs),
        "bh_fdr_5pct_selected_pair_count": len(coint_bh),
        "selected_pairs": selection_manifest,
        "selection": "Distance top three and Benjamini-Hochberg 5% cointegration sets are determined from the formation window only.",
        "trading_rule": "Frozen formation hedge/residual mean/scale; enter at |z|>=2, exit at mean-crossing band 0.5, stop at |z|>=4, wait for |z|<2 before re-entry after a stop; position update at close, P&L starts next session.",
        "portfolio": "Selected pairs receive equal fixed gross allocation; overlapping instrument weights are netted before turnover and costs.",
        "borrow_apr": 0.03,
        "cost_scenarios_bps_per_dollar_traded": list(COSTS_BPS),
        "limitations": [
            "Sector ETFs are proxies, not individual securities with common cash-flow relationships.",
            "Formation-only statistical selection reduces but does not eliminate multiple-testing and structural-break risks.",
            "Daily adjusted close data do not establish executable quotes, borrow availability, or point-in-time corporate-action vintages.",
            "Borrow is fixed at 3% per year; market impact, financing, margin, taxes, and legging risk are omitted.",
            "The 2016 onward window is a chronological diagnostic, not a preregistered confirmatory holdout.",
            "No raw or derived market data will be distributed.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Created private Chapter 28 pairs experiment: {output.relative_to(ROOT)}")
    print(f"Formation pairs: {len(pairs)}; BH FDR 5% selected: {len(coint_bh)}")
    for strategy, selected in strategies.items():
        print(f"{strategy}: {', '.join(selection_manifest[strategy]) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
