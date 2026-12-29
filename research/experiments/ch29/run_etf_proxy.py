"""Compare broad style ETF proxies on Yahoo adjusted-close histories.

This is an investable-proxy illustration, not a stock-level factor-premium test.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PANEL_ID = "market-returns-market-pilot-20261212T174050Z-yahoo-only"
PANEL = ROOT / "datasets/private" / PANEL_ID
OUTPUT = ROOT / "datasets/private/chapter29-etf-proxy-v1"
FIGURES = Path(__file__).resolve().parent / "figures"
SYMBOLS = ("SPY", "VTV", "VUG", "IWM", "QUAL", "USMV")
FACTORS = ("VTV", "IWM", "QUAL", "USMV")
COSTS_BPS = (0, 10, 25)

MPL_CACHE = ROOT / "datasets/private/matplotlib-cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_monthly(symbol: str) -> dict[str, float]:
    daily: dict[str, tuple[str, float]] = {}
    with (PANEL / f"{symbol.lower()}_daily_returns.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            value = row["yahoo_adj_close_total_return_basis"]
            if not value:
                continue
            month = row["date"][:7]
            timestamp = row["date"]
            if month not in daily or timestamp > daily[month][0]:
                daily[month] = (timestamp, float(value))
    return {month: value for month, (_, value) in daily.items()}


def summarize(returns: list[float]) -> dict[str, float | int | None]:
    values = np.asarray(returns, dtype=float)
    wealth = np.cumprod(1 + values)
    path = np.r_[1.0, wealth]
    peak = np.maximum.accumulate(path)
    drawdown = path / peak - 1
    sigma = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    final = float(wealth[-1]) if len(wealth) else 1.0
    years = len(values) / 12
    return {
        "observations_monthly": int(len(values)),
        "cumulative_return": final - 1,
        "cagr": final ** (1 / years) - 1 if final > 0 and years else None,
        "annualized_volatility": sigma * np.sqrt(12),
        "sharpe_zero_cash_rate": float(np.mean(values) / sigma * np.sqrt(12)) if sigma else None,
        "maximum_drawdown": float(np.min(drawdown)),
    }


def main() -> None:
    levels = {symbol: load_monthly(symbol) for symbol in SYMBOLS}
    months = sorted(set.intersection(*(set(levels[symbol]) for symbol in SYMBOLS)))
    returns_by_symbol = {
        symbol: {
            month: levels[symbol][month] / levels[symbol][months[index - 1]] - 1
            for index, month in enumerate(months)
            if index > 0
        }
        for symbol in SYMBOLS
    }
    return_months = months[1:]
    matrix = np.array([[returns_by_symbol[symbol][month] for symbol in FACTORS] for month in return_months])
    benchmark = [returns_by_symbol["SPY"][month] for month in return_months]

    summaries: list[dict[str, object]] = []
    paths: list[dict[str, object]] = []
    for symbol in SYMBOLS:
        values = [returns_by_symbol[symbol][month] for month in return_months]
        summaries.append({"portfolio": symbol, "construction": "buy_and_hold_proxy", "cost_bps": 0, **summarize(values)})
    for cost_bps in COSTS_BPS:
        rate = cost_bps / 10_000
        target = np.full(len(FACTORS), 1 / len(FACTORS))
        weights: np.ndarray | None = None
        values: list[float] = []
        monthly_turnover: list[float] = []
        wealth = 1.0
        for index, month in enumerate(return_months):
            turn = float(np.sum(np.abs(target))) if weights is None else 0.0
            if weights is None:
                weights = target.copy()
            gross = float(weights @ matrix[index])
            drifted = weights * (1 + matrix[index])
            drifted /= drifted.sum()
            turn += float(np.sum(np.abs(target - drifted)))
            monthly_turnover.append(turn)
            net = gross - rate * turn
            values.append(net)
            wealth *= 1 + net
            paths.append({"portfolio": "equal_weight_factor_etf_proxies", "cost_bps": cost_bps, "month": month, "wealth": wealth})
            weights = target.copy()
        summaries.append({
            "portfolio": "equal_weight_factor_etf_proxies",
            "construction": "monthly_equal_weight_rebalance",
            "cost_bps": cost_bps,
            **summarize(values),
            "average_monthly_turnover": float(np.mean(monthly_turnover)),
        })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "monthly_summary.csv").open("w", newline="") as handle:
        fields = list(dict.fromkeys(key for row in summaries for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    with (OUTPUT / "factor_basket_paths.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paths[0]))
        writer.writeheader()
        writer.writerows(paths)

    first_month, last_month = return_months[0], return_months[-1]
    manifest = {
        "status": "exploratory_market_proxy_illustration",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_panel": PANEL_ID,
        "common_level_window": [months[0], months[-1]],
        "return_window": [first_month, last_month],
        "symbols": list(SYMBOLS),
        "proxy_mapping": {
            "VTV": "large-cap value ETF proxy",
            "IWM": "small-cap equity segment proxy; not a pure SMB factor",
            "QUAL": "quality-screened large/mid-cap ETF proxy",
            "USMV": "minimum-volatility ETF proxy",
            "SPY": "S&P 500 market benchmark",
            "VUG": "large-cap growth context proxy",
        },
        "composite": "Equal weight of VTV, IWM, QUAL, and USMV; monthly rebalance; cost charged on initial notional and monthly turnover; compared with SPY total return.",
        "limitations": [
            "ETF strategies are long-only implementation proxies, not factor-mimicking long-short portfolios or stock-level sorts.",
            "No point-in-time fundamentals, factor exposures, constituent histories, delisting returns, or style purity data are used.",
            "Expense ratios and index methodology are embedded in ETF returns; trading costs are illustrative scenarios.",
            "Monthly adjusted close histories are retrospective, not executable bid/ask data; borrow and taxes are omitted.",
            "The common sample is determined by QUAL history and does not establish historical factor premia or causal mechanisms.",
            "The manuscript reports aggregate results and charts rather than row-level observations.",
        ],
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.4, 5.3))
    for symbol in SYMBOLS:
        path = np.cumprod([1 + returns_by_symbol[symbol][month] for month in return_months])
        ax.plot(return_months, 100 * path, label=symbol, linewidth=1.25)
    ax.set_ylabel("Total-return index (first common month = 100)")
    ax.set_xlabel("Month")
    ax.set_title("Factor-style ETF proxies and the broad-market benchmark")
    ax.legend(ncol=3, frameon=False)
    ax.grid(alpha=0.25)
    # Six fund histories across thirteen years need a sparse, fixed date axis.
    tick_indices = list(range(0, len(return_months), 24))
    if tick_indices[-1] != len(return_months) - 1:
        tick_indices.append(len(return_months) - 1)
    ax.set_xticks(tick_indices, [return_months[i][:4] for i in tick_indices])
    ax.tick_params(axis="x", labelrotation=0, labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "market_etf_proxy_paths.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    for cost_bps in COSTS_BPS:
        rows = [row for row in paths if row["cost_bps"] == cost_bps]
        ax.plot([row["month"] for row in rows], [row["wealth"] for row in rows], label=f"factor ETF basket, {cost_bps} bp")
    spy_path = np.cumprod([1 + value for value in benchmark])
    ax.plot(return_months, spy_path, label="SPY", color="#333333", linewidth=1.5, linestyle="--")
    ax.set_ylabel("Growth of $1")
    ax.set_xlabel("Month")
    ax.set_title("Monthly equal-weight factor ETF proxy basket")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    ax.set_xticks(tick_indices, [return_months[i][:4] for i in tick_indices])
    fig.tight_layout()
    fig.savefig(FIGURES / "market_etf_proxy_costs.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Yahoo Finance panel: {PANEL_ID}; common returns {first_month} to {last_month}; n={len(return_months)} months")
    for row in summaries:
        print(f"{row['portfolio']} cost={row['cost_bps']}bp: CAGR={float(row['cagr']):.2%}, Sharpe={row['sharpe_zero_cash_rate']}, MDD={float(row['maximum_drawdown']):.2%}")


if __name__ == "__main__":
    main()
