"""Walk-forward capital overlay on the existing ETF TSMOM market returns.

Run from the repository root with PYTHONPATH=evoquant/python. The input
strategy already includes its own 10 bp ETF trading-cost scenario; this
experiment adds a separate cost for changing capital allocated to it.
"""
from pathlib import Path
import csv
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from evoquant.portfolio.multiperiod import grid_plan

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
INPUT = ROOT / "datasets/private/multiasset-tsmom-eleven-etfs-v1/monthly_strategy_returns.csv"
LOCAL_OUT = ROOT / "datasets/private/chapter36-market-mpc-v1"
WINDOW = 36
HORIZONS = (1, 3, 6)
COSTS_BPS = (5, 20)
RHO = 0.85
RISK_AVERSION = 4.0
IMPACT = 0.0002
CHANGE_LIMIT = 0.4
GRID = np.linspace(0.0, 1.0, 21)
UNDERLYING_COST_BPS = 10


def load_returns():
    frame = pd.read_csv(INPUT)
    frame = frame[(frame.strategy == "12m_tsmom_equal_weight_active") &
                  (frame.cost_bps_per_dollar_traded == UNDERLYING_COST_BPS)].copy()
    frame = frame.sort_values("month").drop_duplicates("month").reset_index(drop=True)
    return frame


def metrics(net, exposure, turnover):
    net = np.asarray(net, dtype=float)
    wealth = np.cumprod(1.0 + net)
    years = len(net) / 12
    stdev = float(np.std(net, ddof=1))
    return {
        "months": int(len(net)),
        "cagr_pct": float(100 * (wealth[-1] ** (1 / years) - 1)),
        "volatility_pct": float(100 * stdev * np.sqrt(12)),
        "sharpe_zero_cash_rate": float(np.mean(net) / stdev * np.sqrt(12)) if stdev else None,
        "maximum_drawdown_pct": float(100 * np.min(wealth / np.maximum.accumulate(wealth) - 1)),
        "mean_exposure": float(np.mean(exposure)),
        "annualized_turnover": float(np.sum(turnover) / years),
        "total_overlay_cost_pct_nav": float(100 * np.sum(
            np.asarray(turnover) * 0.0 + np.asarray(net) * 0.0)),
    }


def main():
    frame = load_returns()
    returns = frame.net_return.to_numpy(dtype=float)
    months = frame.month.astype(str).to_numpy()
    first_test = WINDOW
    test_returns = returns[first_test:]
    test_months = months[first_test:]
    n = len(test_returns)
    grid_records = []
    result_rows = []
    paths = {}

    for cost_bps in COSTS_BPS:
        cost = cost_bps / 10_000
        for horizon in HORIZONS:
            previous = 0.0
            net_path, exposure_path, turnover_path, overlay_cost_path = [], [], [], []
            for t in range(first_test, len(returns)):
                history = returns[t-WINDOW:t]
                forecast_mean = float(np.mean(history))
                variance = float(np.var(history, ddof=1))
                forecast = forecast_mean * RHO ** np.arange(horizon)
                curvature = RISK_AVERSION * variance
                plan = grid_plan(forecast, previous, GRID, curvature=curvature,
                                 cost=cost, impact=IMPACT,
                                 change_limit=CHANGE_LIMIT, terminal=0.0)
                weight = float(plan.path[0])
                turnover = abs(weight - previous)
                overlay_cost = cost * turnover + IMPACT * turnover**2
                net = weight * returns[t] - overlay_cost
                net_path.append(net)
                exposure_path.append(weight)
                turnover_path.append(turnover)
                overlay_cost_path.append(overlay_cost)
                grid_records.append({"month": months[t], "horizon": horizon,
                                     "cost_bps": cost_bps, "forecast_mean": forecast_mean,
                                     "forecast_variance": variance, "exposure": weight,
                                     "underlying_strategy_return_net_10bp": returns[t],
                                     "overlay_turnover": turnover,
                                     "overlay_cost": overlay_cost,
                                     "portfolio_net_return": net,
                                     "planner_objective": plan.objective,
                                     "feasibility_residual": plan.feasibility_residual})
                previous = weight
            label = f"H{horizon} / {cost_bps} bp"
            summary = metrics(net_path, exposure_path, turnover_path)
            summary["total_overlay_cost_pct_nav"] = float(100 * np.sum(overlay_cost_path))
            summary.update({"horizon_months": horizon, "overlay_cost_bps": cost_bps,
                            "start_month": test_months[0], "end_month": test_months[-1]})
            result_rows.append((label, summary))
            paths[label] = np.asarray(net_path)

    # Full strategy at the same outer cost is the static 100% reference.
    for cost_bps in COSTS_BPS:
        cost = cost_bps / 10_000
        previous = 0.0
        net_path, exp_path, turns, costs = [], [], [], []
        for r in test_returns:
            turn = abs(1.0 - previous)
            fee = cost * turn + IMPACT * turn**2
            net_path.append(float(r-fee))
            exp_path.append(1.0)
            turns.append(turn)
            costs.append(fee)
            previous = 1.0
        label = f"Static full / {cost_bps} bp"
        summary = metrics(net_path, exp_path, turns)
        summary["total_overlay_cost_pct_nav"] = float(100*np.sum(costs))
        summary.update({"horizon_months": 0, "overlay_cost_bps": cost_bps,
                        "start_month": test_months[0], "end_month": test_months[-1]})
        result_rows.append((label, summary))
        paths[label] = np.asarray(net_path)

    # A cash line provides a zero-return reference.
    cash_label = "Cash"
    result_rows.append((cash_label, metrics(np.zeros(n), np.zeros(n), np.zeros(n))))
    paths[cash_label] = np.zeros(n)

    table_lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
                   r"Policy & CAGR (\%) & Vol (\%) & Sharpe & Max DD (\%) & Turnover/yr " + r"\\",
                   r"\midrule"]
    for label, m in result_rows:
        sharpe = ("--" if m["sharpe_zero_cash_rate"] is None
                  else f"{m['sharpe_zero_cash_rate']:.2f}")
        table_lines.append(f"{label} & {m['cagr_pct']:.2f} & {m['volatility_pct']:.2f} & "
                           f"{sharpe} & "
                           f"{m['maximum_drawdown_pct']:.2f} & {m['annualized_turnover']:.2f} " + r"\\")
    table_lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "market_mpc_summary.tex").write_text("\n".join(table_lines)+"\n")

    # Plot the complete set of predeclared MPC horizons at the higher overlay
    # cost plus static full exposure. No policy is selected from this figure.
    chosen = [f"H{h} / 20 bp" for h in HORIZONS] + ["Static full / 20 bp", "Cash"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    dates = pd.PeriodIndex(test_months, freq="M").to_timestamp("M")
    colors = ["#0072B2", "#009E73", "#D55E00", "#555555", "#999999"]
    for label, color in zip(chosen, colors):
        ax.plot(dates, np.cumprod(1+paths[label]), label=label, color=color, lw=1.1)
    ax.set_title("Walk-forward capital overlay on the 11-ETF time-series-momentum return stream")
    ax.set_ylabel("Growth of one dollar")
    ax.grid(alpha=.25)
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(OUT / "market_mpc_wealth.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    with (LOCAL_OUT / "market_mpc_walkforward.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(grid_records[0]))
        writer.writeheader()
        writer.writerows(grid_records)
    results = {label: m for label, m in result_rows}
    manifest = {
        "input": "datasets/private/multiasset-tsmom-eleven-etfs-v1/monthly_strategy_returns.csv",
        "strategy": "12m_tsmom_equal_weight_active at 10 bp underlying turnover cost",
        "source_assets": ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ", "DBC"],
        "start_month": test_months[0], "end_month": test_months[-1], "evaluation_months": int(n),
        "forecast": "mean of preceding 36 monthly strategy returns, shrunk by 0.85 per planned month",
        "planner": {"horizons_months": list(HORIZONS), "overlay_cost_bps": list(COSTS_BPS),
                    "exposure_grid": GRID.tolist(), "risk_aversion": RISK_AVERSION,
                    "max_monthly_change": CHANGE_LIMIT, "quadratic_impact": IMPACT,
                    "terminal_value": 0.0},
        "results": results,
        "limitations": ["one historical strategy return stream, no inference or ranking",
                        "trailing mean is a simple forecast proxy, not a validated alpha model",
                        "underlying strategy costs and overlay costs are distinct layers",
                        "ETF proxies are not futures; adjusted histories are retrospective",
                        "zero cash return; no taxes, financing or market impact calibration"],
        "local_row_output": "datasets/private/chapter36-market-mpc-v1/market_mpc_walkforward.csv",
    }
    (OUT / "market_mpc_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
