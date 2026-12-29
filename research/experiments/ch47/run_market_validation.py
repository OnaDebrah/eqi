"""Chronological moving-average candidate selection on cached ETF histories.

This is a descriptive teaching example, not a registered investment test.
Candidate identity is selected on the training period only; holdout metrics are
computed once after the strategy rule is frozen.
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

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T152702Z"
FILES = {
    "SPY": "01", "QQQ": "02", "IWM": "03", "EFA": "04", "EEM": "05",
    "TLT": "06", "IEF": "07", "LQD": "08", "GLD": "09", "VNQ": "10", "DBC": "11",
}
WINDOWS = (20, 40, 60, 100, 150, 200, 250)
TRAIN_END = "2016-12-30"
TEST_START = "2017-01-03"
ANNUAL = 252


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


def stats(returns: pd.Series) -> dict:
    returns = returns.dropna()
    sd = float(returns.std(ddof=1))
    wealth = (1.0 + returns).cumprod()
    return {
        "observations": len(returns),
        "cagr": float(wealth.iloc[-1] ** (ANNUAL / len(returns)) - 1.0),
        "annualized_volatility": sd * float(np.sqrt(ANNUAL)),
        "sharpe_zero_reference_iid": float(returns.mean() / sd * np.sqrt(ANNUAL)) if sd else float("nan"),
        "max_drawdown": float((wealth / wealth.cummax() - 1.0).min()),
    }


prices = pd.concat([load(symbol) for symbol in FILES], axis=1, join="inner").dropna()
returns = prices.pct_change()
common_eval_start = prices.index[WINDOWS[-1] + 1]
candidates = []
candidate_returns = {}
for symbol in FILES:
    price = prices[symbol]
    asset_return = returns[symbol]
    for window in WINDOWS:
        # A signal formed at close t is eligible for the return beginning at t+1.
        position = (price > price.rolling(window, min_periods=window).mean()).shift(1).fillna(0.0)
        strategy_return = (position * asset_return).dropna().loc[common_eval_start:]
        training = strategy_return.loc[:TRAIN_END]
        holdout = strategy_return.loc[TEST_START:]
        train_stats = stats(training)
        test_stats = stats(holdout)
        key = (symbol, window)
        candidate_returns[key] = strategy_return
        candidates.append({
            "symbol": symbol,
            "window_sessions": window,
            "training": train_stats,
            "holdout": test_stats,
        })

winner = max(candidates, key=lambda row: row["training"]["sharpe_zero_reference_iid"])
winner_key = (winner["symbol"], winner["window_sessions"])
winner_series = candidate_returns[winner_key]
asset_holdout = returns[winner["symbol"]].loc[TEST_START:]
train_values = [row["training"]["sharpe_zero_reference_iid"] for row in candidates]
test_values = [row["holdout"]["sharpe_zero_reference_iid"] for row in candidates]
rank = 1 + sum(value > winner["holdout"]["sharpe_zero_reference_iid"] for value in test_values)
result = {
    "experiment_id": "C47-MKT-SELECT-01",
    "status": "exploratory_chronological_selection_illustration",
    "source": "Yahoo Finance daily adjusted-close bars, cached local snapshot",
    "snapshot_id": "market-pilot-20261212T152702Z",
    "universe": list(FILES),
    "universe_rule": "11 ETFs selected before this calculation from the existing snapshot; current-symbol universe only, not point-in-time or survivorship-free.",
    "sample": {"common_start": str(prices.index.min().date()), "common_end": str(prices.index.max().date()), "train_end": TRAIN_END, "holdout_start": TEST_START},
    "candidate_design": {"rule": "long one ETF when adjusted close is above its trailing simple moving average; otherwise zero exposure", "lookback_sessions": list(WINDOWS), "candidate_count": len(candidates), "timing": "close-based signal shifted one session before applying daily return", "selection": "maximum training-period Sharpe with zero-return reference; candidate frozen for holdout"},
    "selected_candidate": {
        "symbol": winner["symbol"],
        "window_sessions": winner["window_sessions"],
        "training": winner["training"],
        "holdout": winner["holdout"],
        "holdout_sharpe_rank_among_same_candidates": rank,
        "buy_and_hold_holdout_same_asset": stats(asset_holdout),
    },
    "candidate_summary": {
        "training_sharpe_median": float(np.median(train_values)),
        "training_sharpe_max": float(np.max(train_values)),
        "holdout_sharpe_median": float(np.median(test_values)),
        "holdout_sharpe_max_descriptive_only": float(np.max(test_values)),
        "holdout_sharpe_winners_correlation": float(np.corrcoef(train_values, test_values)[0, 1]),
    },
    "limitations": [
        "The fixed ETF universe contains only current symbols; histories do not correct survivorship or delisting bias.",
        "Adjusted closes are retrospective total-return proxies and are not point-in-time execution prices.",
        "Signals use daily close and next-session returns; fees, spreads, turnover costs, financing, taxes, and market impact are omitted.",
        "Sharpe ratios use a zero-return reference and square-root-of-252 scaling; they are descriptive and do not account for serial dependence.",
        "One chronological split and a deliberately small, hand-declared candidate family do not quantify researcher degrees of freedom or establish alpha.",
        "The holdout period is used here as a one-time illustration and should not be reused to tune this candidate family.",
    ],
}
(OUT / "market_validation_metrics.json").write_text(json.dumps(result, indent=2) + "\n")

def tex_pct(value: float) -> str:
    return f"{value:.1%}".replace("%", r"\%")


selected = result["selected_candidate"]
baseline = selected["buy_and_hold_holdout_same_asset"]
table_lines = [
    r"\begin{tabular}{lrrrrr}\toprule",
    r"Candidate & Train Sharpe & Holdout Sharpe & Holdout CAGR & Holdout max drawdown & Holdout rank \\",
    r"\midrule",
    (f"Selected {selected['symbol']} SMA({selected['window_sessions']}) & "
     f"{selected['training']['sharpe_zero_reference_iid']:.2f} & {selected['holdout']['sharpe_zero_reference_iid']:.2f} & "
     f"{tex_pct(selected['holdout']['cagr'])} & {tex_pct(selected['holdout']['max_drawdown'])} & "
     f"{selected['holdout_sharpe_rank_among_same_candidates']}/{len(candidates)} " + r"\\"),
    (f"{selected['symbol']} buy-and-hold & --- & {baseline['sharpe_zero_reference_iid']:.2f} & "
     f"{tex_pct(baseline['cagr'])} & {tex_pct(baseline['max_drawdown'])} & --- " + r"\\"),
    r"\bottomrule\end{tabular}",
]
table = "\n".join(table_lines) + "\n"
(OUT / "market_validation_table.tex").write_text(table)

fig, ax = plt.subplots(figsize=(6.3, 4.1))
ax.scatter(train_values, test_values, s=22, alpha=0.65, color="#0072B2", edgecolors="none", label="ETF / lookback candidates")
ax.scatter([winner["training"]["sharpe_zero_reference_iid"]], [winner["holdout"]["sharpe_zero_reference_iid"]],
           marker="*", s=190, color="#D55E00", edgecolors="black", linewidths=.4, zorder=3,
           label=f"selected: {winner['symbol']}, {winner['window_sessions']} sessions")
lims = [min(min(train_values), min(test_values)) - .15, max(max(train_values), max(test_values)) + .15]
ax.plot(lims, lims, color="0.45", lw=.9, ls="--", label="equal train / holdout Sharpe")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Training Sharpe (zero-return reference)")
ax.set_ylabel("Holdout Sharpe (zero-return reference)")
ax.set_title("Selection and later evaluation across ETF trend rules")
ax.grid(alpha=.22)
ax.legend(frameon=False, fontsize=7.5, loc="best")
fig.tight_layout()
fig.savefig(OUT / "market_train_holdout.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)

manifest = {
    "experiment_id": result["experiment_id"],
    "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    "input_snapshot": result["snapshot_id"],
    "inputs": {},
    "outputs": {},
}
for symbol, number in FILES.items():
    path = SNAPSHOT / f"{number}_yahoo_finance_yfinance_{symbol}.json"
    manifest["inputs"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for name in ("market_validation_metrics.json", "market_validation_table.tex", "market_train_holdout.pdf"):
    path = OUT / name
    manifest["outputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
(OUT / "market_validation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(result, indent=2))
