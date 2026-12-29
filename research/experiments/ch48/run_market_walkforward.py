"""Monthly ETF momentum walk-forward illustration using cached adjusted closes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T152702Z"
FILES = {
    "SPY": "01", "QQQ": "02", "IWM": "03", "EFA": "04", "EEM": "05",
    "TLT": "06", "IEF": "07", "LQD": "08", "GLD": "09", "VNQ": "10", "DBC": "11",
}
LOOKBACKS = (3, 6, 9, 12)
TOP_N = 3
VALIDATION_MONTHS = 36
OUTER_START = "2014-01-31"
ANNUAL = 12


def load(symbol: str) -> pd.Series:
    path = SNAPSHOT / f"{FILES[symbol]}_yahoo_finance_yfinance_{symbol}.json"
    bars = json.loads(path.read_text())["payload"]["bars"]
    frame = pd.DataFrame(bars)
    dates = pd.to_datetime(frame["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    close = pd.to_numeric(frame["Adj Close"], errors="coerce")
    result = pd.Series(close.to_numpy(), index=dates, name=symbol).dropna()
    if not result.index.is_unique or not result.index.is_monotonic_increasing:
        raise ValueError(f"{symbol}: dates must be unique and increasing")
    return result


def sharpe(x: pd.Series) -> float:
    sd = float(x.std(ddof=1))
    return float(x.mean() / sd * np.sqrt(ANNUAL)) if sd else float("nan")


def stats(returns: pd.Series, turnover: pd.Series) -> dict:
    wealth = (1.0 + returns).cumprod()
    n = len(returns)
    return {
        "months": n,
        "start": str(returns.index[0].date()),
        "end": str(returns.index[-1].date()),
        "cumulative_return": float(wealth.iloc[-1] - 1.0),
        "cagr": float(wealth.iloc[-1] ** (ANNUAL / n) - 1.0),
        "annualized_volatility": float(returns.std(ddof=1) * np.sqrt(ANNUAL)),
        "sharpe_zero_reference_iid": sharpe(returns),
        "max_drawdown": float((wealth / wealth.cummax() - 1.0).min()),
        "mean_monthly_gross_turnover": float(turnover.mean()),
    }


prices = pd.concat([load(symbol) for symbol in FILES], axis=1, join="inner").dropna()
monthly_prices = prices.resample("ME").last().dropna()
# Discard the partial final month in the source snapshot.
monthly_prices = monthly_prices.loc[monthly_prices.index < pd.Timestamp("2026-12-01")]
monthly_returns = monthly_prices.pct_change()
candidate_returns: dict[int, pd.Series] = {}
candidate_weights: dict[int, pd.DataFrame] = {}
for lookback in LOOKBACKS:
    momentum = monthly_prices.pct_change(lookback)
    ranks = momentum.rank(axis=1, ascending=False, method="first")
    selected = ranks.le(TOP_N) & momentum.notna()
    weights = selected.div(selected.sum(axis=1).replace(0, np.nan), axis=0)
    candidate_weights[lookback] = weights
    # The signal observed at month-end t earns the following month's return.
    candidate_returns[lookback] = (weights.shift(1) * monthly_returns).sum(axis=1, min_count=1)

candidate_matrix = pd.DataFrame(candidate_returns)
outer_dates = monthly_prices.index[monthly_prices.index >= pd.Timestamp(OUTER_START)]
if len(outer_dates) == 0:
    raise ValueError("No complete outer-period months are available")

methods = {"fixed_12m": [], "rolling_selected": [], "expanding_selected": []}
turnovers = {name: [] for name in methods}
selected_rolling: list[int] = []
selected_expanding: list[int] = []
previous_weights = {name: pd.Series(0.0, index=FILES, dtype=float) for name in methods}
for decision_date, realized_date in zip(outer_dates[:-1], outer_dates[1:]):
    realized_returns = monthly_returns.loc[realized_date]
    validation_history = candidate_matrix.loc[:decision_date]
    rolling_history = validation_history.tail(VALIDATION_MONTHS)
    if len(rolling_history.dropna(how="any")) != VALIDATION_MONTHS:
        raise ValueError(f"Insufficient rolling validation history at {decision_date.date()}")
    expanding_history = validation_history.dropna(how="any")
    if len(expanding_history) < VALIDATION_MONTHS:
        raise ValueError(f"Insufficient expanding history at {decision_date.date()}")
    rolling_scores = {w: sharpe(rolling_history[w]) for w in LOOKBACKS}
    expanding_scores = {w: sharpe(expanding_history[w]) for w in LOOKBACKS}
    # Deterministic tie break favors the shorter lookback.
    chosen_rolling = min(LOOKBACKS, key=lambda w: (-rolling_scores[w], w))
    chosen_expanding = min(LOOKBACKS, key=lambda w: (-expanding_scores[w], w))
    selected_rolling.append(chosen_rolling)
    selected_expanding.append(chosen_expanding)
    targets = {
        "fixed_12m": candidate_weights[12].loc[decision_date],
        "rolling_selected": candidate_weights[chosen_rolling].loc[decision_date],
        "expanding_selected": candidate_weights[chosen_expanding].loc[decision_date],
    }
    for name, weights in targets.items():
        weights = weights.reindex(FILES).fillna(0.0)
        methods[name].append(float(weights.dot(realized_returns.reindex(FILES).fillna(0.0))))
        turnovers[name].append(float((weights - previous_weights[name]).abs().sum()))
        previous_weights[name] = weights

dates = outer_dates[1:]
returns_by_method = {name: pd.Series(values, index=dates) for name, values in methods.items()}
turnover_by_method = {name: pd.Series(values, index=dates) for name, values in turnovers.items()}
labels = {
    "fixed_12m": "Fixed 12-month momentum",
    "rolling_selected": "Rolling 36-month selector",
    "expanding_selected": "Expanding selector",
}
summary = {labels[name]: stats(returns_by_method[name], turnover_by_method[name]) for name in methods}

def frequencies(values: list[int]) -> dict[str, int]:
    return {str(w): int(values.count(w)) for w in LOOKBACKS}


result = {
    "experiment_id": "C48-MKT-WF-01",
    "status": "exploratory_sequential_walk_forward_illustration",
    "source": "Yahoo Finance daily adjusted-close bars, cached local snapshot; converted to month-end prices",
    "snapshot_id": "market-pilot-20261212T152702Z",
    "universe": list(FILES),
    "universe_rule": "11 current ETF symbols available in the cached panel; not a point-in-time or survivorship-free universe.",
    "sample": {"common_price_start": str(monthly_prices.index[0].date()), "common_price_end": str(monthly_prices.index[-1].date()), "outer_return_start": str(dates[0].date()), "outer_return_end": str(dates[-1].date())},
    "strategy": "At each month-end rank ETFs by trailing total return, hold equal weights in the top three through the next month; otherwise cash.",
    "protocol": {"outer_update": "monthly; prior outer-period outcomes enter selection only after their month-end is observed", "candidate_lookback_months": list(LOOKBACKS), "rolling_validation_months": VALIDATION_MONTHS, "fixed_baseline": "12-month momentum", "rolling_selector": "choose lookback with highest zero-reference Sharpe over the trailing 36 completed candidate strategy returns", "expanding_selector": "choose lookback with highest zero-reference Sharpe over all completed candidate strategy returns available to date", "execution_timing": "signals formed at month-end t are applied to returns in month t+1", "tie_break": "shorter lookback", "costs": "gross returns; no transaction costs deducted"},
    "results": summary,
    "selected_lookback_months": {"rolling_selector_frequency": frequencies(selected_rolling), "expanding_selector_frequency": frequencies(selected_expanding)},
    "limitations": [
        "The universe contains only today's selected ETF symbols and does not correct survivorship, delisting, or point-in-time constituent bias.",
        "Adjusted closes are retrospective total-return proxies; the strategy is not an executable account or transaction-cost study.",
        "Gross returns omit spreads, commissions, market impact, financing, borrow, and taxes; turnover is the total absolute change in target weights (buys plus sells).",
        "Sharpe ratios use a zero-return reference and square-root-of-12 scaling; serial dependence and monthly small-sample uncertainty are not modeled.",
        "Adaptive selectors update sequentially during the outer period, as a deployed procedure would; this is not a single untouched final holdout after the first origin.",
        "Correlated assets and candidate rules, changing regimes, and one historical realization prevent causal or general performance claims.",
    ],
}
(OUT / "market_walkforward_metrics.json").write_text(json.dumps(result, indent=2) + "\n")

def tex_pct(value: float) -> str:
    return f"{value:.1%}".replace("%", r"\%")


table_lines = [r"\begin{tabular}{lrrrrr}\toprule", r"Procedure & CAGR & Volatility & Sharpe & Max drawdown & Mean monthly turnover \\", r"\midrule"]
for name in methods:
    m = summary[labels[name]]
    table_lines.append(
        f"{labels[name]} & {tex_pct(m['cagr'])} & {tex_pct(m['annualized_volatility'])} & "
        f"{m['sharpe_zero_reference_iid']:.2f} & {tex_pct(m['max_drawdown'])} & {m['mean_monthly_gross_turnover']:.2f} " + r"\\"
    )
table_lines.append(r"\bottomrule\end{tabular}")
(OUT / "market_walkforward_table.tex").write_text("\n".join(table_lines) + "\n")

wealth = {name: (1.0 + series).cumprod() for name, series in returns_by_method.items()}
drawdowns = {name: value / value.cummax() - 1.0 for name, value in wealth.items()}
fig, axes = plt.subplots(2, 1, figsize=(7.1, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
colors = {"fixed_12m": "#0072B2", "rolling_selected": "#D55E00", "expanding_selected": "#009E73"}
for name in methods:
    axes[0].plot(wealth[name].index, wealth[name], label=labels[name], color=colors[name], lw=1.1)
    axes[1].plot(drawdowns[name].index, drawdowns[name], label=labels[name], color=colors[name], lw=.9)
axes[0].set_ylabel("Growth of $1")
axes[0].legend(frameon=False, fontsize=7.5)
axes[1].set_ylabel("Drawdown")
axes[1].set_xlabel("Year")
axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
for ax in axes:
    ax.grid(alpha=.22)
fig.tight_layout()
fig.savefig(OUT / "market_walkforward_paths.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)

manifest = {"experiment_id": result["experiment_id"], "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(), "input_snapshot": result["snapshot_id"], "inputs": {}, "outputs": {}}
for symbol, number in FILES.items():
    path = SNAPSHOT / f"{number}_yahoo_finance_yfinance_{symbol}.json"
    manifest["inputs"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for name in ("market_walkforward_metrics.json", "market_walkforward_table.tex", "market_walkforward_paths.pdf"):
    path = OUT / name
    manifest["outputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
(OUT / "market_walkforward_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(result, indent=2))
