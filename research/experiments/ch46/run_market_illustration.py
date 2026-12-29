"""Descriptive return-measurement example using cached Yahoo adjusted closes."""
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
PER_YEAR = 252
HAC_LAGS = 12


def load(symbol: str) -> pd.Series:
    number = {"SPY": "01", "TLT": "06"}[symbol]
    path = SNAPSHOT / f"{number}_yahoo_finance_yfinance_{symbol}.json"
    payload = json.loads(path.read_text())["payload"]["bars"]
    df = pd.DataFrame(payload)
    idx = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    values = pd.to_numeric(df["Adj Close"], errors="coerce")
    out = pd.Series(values.to_numpy(), index=idx, name=symbol).dropna()
    if not out.index.is_unique or not out.index.is_monotonic_increasing:
        raise ValueError(f"{symbol}: dates must be unique and increasing")
    return out


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns).cumprod()
    return float((wealth / wealth.cummax() - 1.0).min())


def hac_sharpe(returns: pd.Series) -> float:
    """Annual horizon ratio using sample autocovariances through lag 12."""
    x = returns.to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    mean = float(x.mean())
    centered = x - mean
    gamma = [float(np.dot(centered[k:], centered[: len(x) - k]) / len(x)) for k in range(HAC_LAGS + 1)]
    variance = PER_YEAR * gamma[0]
    variance += 2.0 * sum((PER_YEAR - k) * gamma[k] for k in range(1, HAC_LAGS + 1))
    return float(PER_YEAR * mean / np.sqrt(variance)) if variance > 0 else float("nan")


def metrics(returns: pd.Series) -> dict:
    wealth = (1.0 + returns).cumprod()
    n = len(returns)
    sd = float(returns.std(ddof=1))
    return {
        "observations": n,
        "start": str(returns.index[0].date()),
        "end": str(returns.index[-1].date()),
        "cumulative_return": float(wealth.iloc[-1] - 1.0),
        "cagr": float(wealth.iloc[-1] ** (PER_YEAR / n) - 1.0),
        "annualized_arithmetic_mean": float(returns.mean() * PER_YEAR),
        "annualized_volatility": float(sd * np.sqrt(PER_YEAR)),
        "sharpe_zero_reference_iid": float(returns.mean() / sd * np.sqrt(PER_YEAR)) if sd else float("nan"),
        "sharpe_zero_reference_hac12": hac_sharpe(returns),
        "max_drawdown": max_drawdown(returns),
    }


prices = pd.concat([load("SPY"), load("TLT")], axis=1, join="inner").dropna()
prices = prices.loc["2002-07-30":"2026-12-11"]
asset_returns = prices.pct_change().dropna()
# A static 60/40 allocation at inception: hold fixed units and let weights drift.
portfolio_wealth = 0.60 * prices["SPY"] / prices["SPY"].iloc[0] + 0.40 * prices["TLT"] / prices["TLT"].iloc[0]
portfolio_returns = portfolio_wealth.pct_change().dropna().rename("60/40 SPY/TLT buy-and-hold")
spy_returns = asset_returns["SPY"].rename("SPY buy-and-hold")
spy_returns = spy_returns.loc[portfolio_returns.index]
active = portfolio_returns - spy_returns

result = {
    "experiment_id": "C46-MKT-MEAS-01",
    "status": "exploratory_descriptive_market_data_illustration",
    "source": "Yahoo Finance daily adjusted OHLCV bars, cached local snapshot",
    "snapshot_id": "market-pilot-20261212T152702Z",
    "method": "SPY and TLT adjusted-close total-return proxies; fixed initial 60/40 capital allocation with buy-and-hold units; daily returns",
    "annualization_periods": PER_YEAR,
    "zero_return_reference": "Sharpe ratios use a zero-return reference because no synchronized risk-free series is included; they are not cash-excess Sharpe estimates.",
    "hac_method": f"Horizon variance from sample autocovariances through lag {HAC_LAGS}; truncation is an estimator choice, not a confidence interval.",
    "portfolio": metrics(portfolio_returns),
    "benchmark_spy": metrics(spy_returns),
    "active_vs_spy": {
        "annualized_arithmetic_active_return": float(active.mean() * PER_YEAR),
        "annualized_tracking_error_iid": float(active.std(ddof=1) * np.sqrt(PER_YEAR)),
        "information_ratio_iid": float(active.mean() / active.std(ddof=1) * np.sqrt(PER_YEAR)),
    },
    "limitations": [
        "ETF proxies are not a client portfolio or a tested strategy; holdings, fees, taxes, financing, and trading costs are omitted.",
        "Yahoo adjusted closes are retrospective total-return proxies, not point-in-time executable marks or institutional account valuations.",
        "The 60/40 weights are fixed only at inception and drift; the benchmark comparison is descriptive and does not identify skill or causality.",
        "The zero-return Sharpe reference is not a risk-free excess-return measure; daily square-root annualization assumes away serial dependence.",
        "The HAC estimate truncates autocovariances at 12 lags and does not provide inferential uncertainty.",
    ],
}
(OUT / "market_metrics.json").write_text(json.dumps(result, indent=2) + "\n")

def tex_pct(value: float) -> str:
    return f"{value:.1%}".replace("%", r"\%")


table_rows = []
for name, m in (("60/40 SPY/TLT buy-and-hold", result["portfolio"]), ("SPY buy-and-hold", result["benchmark_spy"])):
    table_rows.append(
        f"{name} & {tex_pct(m['cumulative_return'])} & {tex_pct(m['cagr'])} & {tex_pct(m['annualized_volatility'])} & "
        f"{m['sharpe_zero_reference_iid']:.2f} & {m['sharpe_zero_reference_hac12']:.2f} & {tex_pct(m['max_drawdown'])} \\\\"
    )
tex = "\\begin{tabular}{lrrrrrr}\\toprule\nPortfolio & Cumulative & CAGR & Volatility & Sharpe (iid) & Sharpe (HAC 12) & Max drawdown \\\\ \\midrule\n"
tex += "\n".join(table_rows) + "\n\\bottomrule\\end{tabular}\n"
(OUT / "market_metrics_table.tex").write_text(tex)

wealth_portfolio = (1.0 + portfolio_returns).cumprod()
wealth_spy = (1.0 + spy_returns).cumprod()
drawdown_portfolio = wealth_portfolio / wealth_portfolio.cummax() - 1.0
drawdown_spy = wealth_spy / wealth_spy.cummax() - 1.0
fig, axes = plt.subplots(2, 1, figsize=(7.1, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(wealth_portfolio.index, wealth_portfolio, label="60/40 SPY/TLT, buy-and-hold", lw=1.2, color="#0072B2")
axes[0].plot(wealth_spy.index, wealth_spy, label="SPY buy-and-hold", lw=1.0, color="#D55E00")
axes[0].set_ylabel("Growth of $1")
axes[0].legend(frameon=False, fontsize=8)
axes[1].plot(drawdown_portfolio.index, drawdown_portfolio, lw=0.9, color="#0072B2")
axes[1].plot(drawdown_spy.index, drawdown_spy, lw=0.9, color="#D55E00")
axes[1].set_ylabel("Drawdown")
axes[1].set_xlabel("Year")
axes[1].xaxis.set_major_locator(mdates.YearLocator(4))
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
for ax in axes:
    ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUT / "market_wealth_drawdown.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)

manifest = {
    "experiment_id": result["experiment_id"],
    "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    "input_snapshot": result["snapshot_id"],
    "inputs": {},
    "outputs": {},
}
for name, number in (("SPY", "01"), ("TLT", "06")):
    p = SNAPSHOT / f"{number}_yahoo_finance_yfinance_{name}.json"
    manifest["inputs"][str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for name in ("market_metrics.json", "market_metrics_table.tex", "market_wealth_drawdown.pdf"):
    p = OUT / name
    manifest["outputs"][name] = hashlib.sha256(p.read_bytes()).hexdigest()
(OUT / "market_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(result, indent=2))
