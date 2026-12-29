"""Run a frozen formation/test trade on structurally screened private pairs."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
from statsmodels.tsa.stattools import coint

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PANEL = "market-returns-market-pilot-20261212T162009Z-yahoo-only"
PAIRS = (
    ("SPY", "IVV"), ("SPY", "VOO"), ("IVV", "VOO"),
    ("GOOG", "GOOGL"), ("XOM", "CVX"), ("WMT", "TGT"),
    ("JPM", "BAC"), ("EWA", "EWC"), ("EEM", "VWO"),
)
FORMATION = ("2011-01-01", "2015-12-31")
TEST_START = "2016-01-01"
COSTS_BPS = (0, 1, 5, 10)


def load(panel: Path, symbol: str) -> dict[str, float]:
    with (panel / f"{symbol.lower()}_daily_returns.csv").open(newline="") as handle:
        return {
            row["date"]: float(row["yahoo_adj_close_total_return_basis"])
            for row in csv.DictReader(handle)
            if row["yahoo_adj_close_total_return_basis"]
        }


def bh_qvalues(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    qvalues = [1.0] * len(pvalues)
    running = 1.0
    for index in range(len(order) - 1, -1, -1):
        original = order[index]
        running = min(running, pvalues[original] * len(order) / (index + 1))
        qvalues[original] = min(1.0, running)
    return qvalues


def performance(equity: np.ndarray) -> dict[str, float | int | None]:
    returns = np.diff(equity) / equity[:-1]
    wealth = equity / equity[0]
    peak = np.maximum.accumulate(wealth)
    drawdown = wealth / peak - 1
    daily_std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    years = len(returns) / 252
    final = float(wealth[-1])
    return {
        "observations": int(len(returns)),
        "cumulative_return": final - 1,
        "cagr": final ** (1 / years) - 1 if final > 0 else None,
        "annualized_volatility": daily_std * np.sqrt(252),
        "sharpe_zero_cash_rate": float(np.mean(returns) / daily_std * np.sqrt(252)) if daily_std else None,
        "maximum_drawdown": float(np.min(drawdown)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default=DEFAULT_PANEL)
    args = parser.parse_args()
    panel = ROOT / "datasets/private" / args.panel

    sys.path.insert(0, str(ROOT / "evoquant/python"))
    from evoquant.strategies.pairs import backtest, fit_pair

    symbols = sorted({symbol for pair in PAIRS for symbol in pair})
    prices = {symbol: load(panel, symbol) for symbol in symbols}
    formation_rows: list[dict[str, object]] = []
    selected: list[dict[str, object]] = []

    for left, right in PAIRS:
        dates = sorted(
            day for day in set(prices[left]) & set(prices[right])
            if FORMATION[0] <= day <= FORMATION[1]
        )
        y = np.log([prices[left][day] for day in dates])
        x = np.log([prices[right][day] for day in dates])
        alpha, beta, residual = fit_pair(y, x)
        _, pvalue, _ = coint(y, x, trend="c", autolag="aic")
        formation_rows.append({
            "left": left,
            "right": right,
            "formation_start": dates[0],
            "formation_end": dates[-1],
            "observations": len(dates),
            "alpha": alpha,
            "beta": beta,
            "residual_std": float(np.std(residual, ddof=1)),
            "eg_pvalue": float(pvalue),
        })

    qvalues = bh_qvalues([float(row["eg_pvalue"]) for row in formation_rows])
    for row, qvalue in zip(formation_rows, qvalues):
        row["bh_qvalue"] = qvalue
        row["selected"] = qvalue <= 0.05
        if row["selected"]:
            selected.append(row)

    output = ROOT / "datasets/private/chapter28-structural-walkforward-v1"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "formation_selection.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(formation_rows[0]))
        writer.writeheader()
        writer.writerows(formation_rows)

    summary_rows: list[dict[str, object]] = []
    equity_rows: list[dict[str, object]] = []
    for pair in selected:
        left, right = str(pair["left"]), str(pair["right"])
        dates = sorted(day for day in set(prices[left]) & set(prices[right]) if day >= TEST_START)
        log_y = np.log([prices[left][day] for day in dates])
        log_x = np.log([prices[right][day] for day in dates])
        residual = log_y - float(pair["alpha"]) - float(pair["beta"]) * log_x
        # Refit residual location on the formation sample only; test observations never enter normalization.
        form_dates = sorted(day for day in set(prices[left]) & set(prices[right]) if FORMATION[0] <= day <= FORMATION[1])
        form_residual = np.log([prices[left][day] for day in form_dates]) - float(pair["alpha"]) - float(pair["beta"]) * np.log([prices[right][day] for day in form_dates])
        z = (residual - float(np.mean(form_residual))) / float(pair["residual_std"])
        pair_prices = np.column_stack(([prices[left][day] for day in dates], [prices[right][day] for day in dates]))

        for cost_bps in COSTS_BPS:
            result = backtest(pair_prices, z, np.full(len(z), float(pair["beta"])), cost=cost_bps / 10_000, borrow=0.03)
            metrics = performance(result["equity"])
            states = result["positions"]
            entries = sum(previous == 0 and current != 0 for previous, current in zip([0, *states[:-1]], states))
            exits = sum(previous != 0 and current == 0 for previous, current in zip([0, *states[:-1]], states))
            summary_rows.append({
                "pair": f"{left}/{right}",
                "cost_bps_per_dollar_traded": cost_bps,
                "borrow_apr": 0.03,
                "formation_bh_qvalue": pair["bh_qvalue"],
                "entries": entries,
                "exits": exits,
                "turnover_total": float(np.sum(result["turnover"])),
                **metrics,
            })
            for day, value, state in zip(dates[1:], result["equity"][1:], states):
                equity_rows.append({
                    "pair": f"{left}/{right}",
                    "cost_bps_per_dollar_traded": cost_bps,
                    "date": day,
                    "equity": float(value),
                    "position": int(state),
                })

    with (output / "strategy_summary.csv").open("w", newline="") as handle:
        fields = list(summary_rows[0]) if summary_rows else ["pair", "cost_bps_per_dollar_traded", "status"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    if equity_rows:
        with (output / "daily_equity.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(equity_rows[0]))
            writer.writeheader()
            writer.writerows(equity_rows)

    manifest = {
        "status": "private_exploratory_walkforward",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_panel": args.panel,
        "candidate_pairs": [f"{left}/{right}" for left, right in PAIRS],
        "formation_window": list(FORMATION),
        "test_start": TEST_START,
        "selected_pairs": [f"{row['left']}/{row['right']}" for row in selected],
        "selection": "Engle-Granger constant-only p-values on formation total-return adjusted closes with Benjamini-Hochberg q <= 0.05 across all nine candidates.",
        "trade": "Frozen formation hedge, mean and residual scale; close signal, next-close execution; entry 2, exit 0.5, stop 4; unit gross per selected pair; total-return adjusted closes as the price index; 3% annual short borrow.",
        "cost_scenarios_bps_per_dollar_traded": list(COSTS_BPS),
        "limitations": [
            "Small hypothesis-driven pair family and retrospective adjusted Yahoo histories.",
            "Daily adjusted closes are not executable quotes; spread, impact, borrow availability, margin, and legging risk are omitted.",
            "The total-return adjusted index is a research proxy; production share and dividend accounting must use unadjusted executable prices and corporate actions.",
            "Pairs are evaluated individually; this is not a netted multi-pair portfolio.",
            "No independent confirmatory evaluation or statistical uncertainty interval is supplied.",
            "Raw and row-level derived data remain private; only aggregate results are manuscript material.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote private walk-forward study: {output.relative_to(ROOT)}")
    print("Formation selected: " + (", ".join(manifest["selected_pairs"]) or "none; strategy holds cash"))
    for row in summary_rows:
        print(f"{row['pair']} cost={row['cost_bps_per_dollar_traded']} bp: CAGR={row['cagr']:.3%}, Sharpe={row['sharpe_zero_cash_rate']}, MDD={row['maximum_drawdown']:.2%}, entries={row['entries']}")


if __name__ == "__main__":
    main()
