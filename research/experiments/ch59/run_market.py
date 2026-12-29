"""Historical daily-bar replay for a small pooled tabular trading policy."""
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
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T162009Z"
OUT = Path(__file__).resolve().parent / "market"
FILES = {"GOOG": "04", "GOOGL": "05", "XOM": "06", "CVX": "07", "WMT": "08", "TGT": "09", "JPM": "10", "BAC": "11"}
TRAIN_END = pd.Timestamp("2013-12-31")
VAL_START = pd.Timestamp("2014-01-01")
VAL_END = pd.Timestamp("2017-12-31")
TEST_START = pd.Timestamp("2018-01-01")
MOMENTUM_LOOKBACK = 20
NEGATIVE_CUTOFF, POSITIVE_CUTOFF = -0.02, 0.02
TRANSACTION_COST = 0.0005  # 5 bp per unit one-way target-position change
GAMMA, ALPHA, EPISODES, EPISODE_DAYS = 0.95, 0.20, 1000, 252
EPSILON_START, EPSILON_END = 1.0, 0.05
SEED = 590259
SIGNALS, POSITIONS, ACTIONS = range(3), range(2), range(2)  # 0=down,1=neutral,2=up; 0=cash,1=long


def load_close(symbol, file_id):
    path = SNAPSHOT / f"{file_id}_yahoo_finance_yfinance_{symbol}.json"
    bars = json.loads(path.read_text())["payload"]["bars"]
    frame = pd.DataFrame(bars)
    index = pd.to_datetime(frame["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    close = pd.Series(pd.to_numeric(frame["Adj Close"], errors="coerce").to_numpy(), index=index, name=symbol).dropna()
    return close[~close.index.duplicated(keep="last")].sort_index()


def load_panel():
    prices = pd.concat({s: load_close(s, fid) for s, fid in FILES.items()}, axis=1, join="inner").dropna()
    log_price = np.log(prices)
    momentum = log_price.diff(MOMENTUM_LOOKBACK).to_numpy()
    signal = np.ones(momentum.shape, dtype=np.int8)
    signal[momentum <= NEGATIVE_CUTOFF] = 0
    signal[momentum >= POSITIVE_CUTOFF] = 2
    returns = prices.pct_change().to_numpy()
    # A decision uses the close-t signal, trades at that close, and earns the
    # close-t to close-(t+1) return. Thus the label is strictly after the state.
    origins = np.arange(MOMENTUM_LOOKBACK, len(prices) - 1)
    valid = np.isfinite(momentum[origins]).all(axis=1) & np.isfinite(returns[origins + 1]).all(axis=1)
    origins = origins[valid]
    return prices, signal, returns, origins


def state_index(signal, position):
    return int(signal) * 2 + int(position)


def train_q(signal, returns, origins, dates):
    # Keep the realized next-session return inside the training partition.
    train_origins = origins[(dates[origins] <= TRAIN_END) & (dates[origins + 1] <= TRAIN_END)]
    q = np.zeros((6, 2), dtype=float)
    rng = np.random.default_rng(SEED)
    assets = np.arange(returns.shape[1])
    for episode in range(EPISODES):
        epsilon = EPSILON_START + (EPSILON_END - EPSILON_START) * episode / max(1, EPISODES - 1)
        rng.shuffle(assets)
        for asset in assets:
            if len(train_origins) > EPISODE_DAYS:
                start = int(rng.integers(0, len(train_origins) - EPISODE_DAYS + 1))
                window = train_origins[start:start + EPISODE_DAYS]
            else:
                window = train_origins
            position = 0
            for step, origin in enumerate(window):
                state = state_index(signal[origin, asset], position)
                if rng.random() < epsilon:
                    action = int(rng.integers(0, 2))
                else:
                    action = int(np.argmax(q[state]))
                reward = action * returns[origin + 1, asset] - TRANSACTION_COST * abs(action - position)
                terminal = step == len(window) - 1
                if terminal:
                    reward -= TRANSACTION_COST * action  # episode liquidation
                    target = reward
                else:
                    next_state = state_index(signal[origin + 1, asset], action)
                    target = reward + GAMMA * np.max(q[next_state])
                q[state, action] += ALPHA * (target - q[state, action])
                position = action
    return q, int(len(train_origins) * returns.shape[1])


def evaluate(name, q, signal, returns, origins, asset_names):
    positions = np.zeros(len(asset_names), dtype=np.int8)
    # Each asset is a separately funded sleeve with fixed initial capital 1/N.
    # Aggregate sleeve wealth (rather than compounding the average daily
    # constituent return), so cross-asset daily rebalancing is not implied.
    sleeve_wealth = np.ones(len(asset_names), dtype=float)
    wealth = [1.0]
    exposure, turnover, trades = [], 0.0, 0
    for origin in origins:
        actions = np.zeros(len(asset_names), dtype=np.int8)
        if name == "Q-learning":
            for j in range(len(asset_names)):
                actions[j] = int(np.argmax(q[state_index(signal[origin, j], positions[j])]))
        elif name == "Fixed momentum rule":
            actions = (signal[origin] == 2).astype(np.int8)
        elif name == "Buy and hold":
            actions[:] = 1
        # No-trade leaves every action at zero.
        changes = np.abs(actions - positions)
        sleeve_wealth *= 1.0 + actions * returns[origin + 1] - TRANSACTION_COST * changes
        turnover += float(np.sum(changes) / len(asset_names))
        trades += int(np.sum(changes))
        exposure.append(float(actions.mean()))
        positions = actions
        wealth.append(float(np.mean(sleeve_wealth)))
    if len(wealth) > 1:
        # Liquidate open sleeves at the final close, charging cost against the
        # then-current sleeve equity.
        sleeve_wealth *= 1.0 - TRANSACTION_COST * positions
        wealth[-1] = float(np.mean(sleeve_wealth))
        turnover += float(np.mean(positions))
        trades += int(np.sum(positions))
    wealth = np.asarray(wealth)
    daily = np.diff(wealth) / wealth[:-1] if len(wealth) > 1 else np.array([])
    years = max(len(daily) / 252.0, 1e-10)
    annualized = float(wealth[-1] ** (1 / years) - 1) if len(wealth) and wealth[-1] > 0 else -1.0
    vol = float(np.std(daily, ddof=1) * np.sqrt(252)) if len(daily) > 1 else 0.0
    sharpe = float(np.mean(daily) / np.std(daily, ddof=1) * np.sqrt(252)) if len(daily) > 1 and np.std(daily, ddof=1) > 0 else 0.0
    peak = np.maximum.accumulate(wealth)
    drawdown = wealth / peak - 1 if len(wealth) else np.array([])
    return {"daily_returns": daily, "wealth": wealth, "metrics": {
        "cumulative_net_return": float(wealth[-1] - 1) if len(wealth) else 0.0,
        "annualized_geometric_return": annualized,
        "annualized_volatility": vol,
        "sharpe_rf_zero": sharpe,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "average_exposure": float(np.mean(exposure)) if exposure else 0.0,
        "turnover_per_asset_day": turnover / max(len(daily), 1),
        "trade_events_across_assets": trades,
    }}


def main():
    prices, signal, returns, origins = load_panel()
    dates = prices.index
    validation_origins = origins[(dates[origins] >= VAL_START) & (dates[origins + 1] <= VAL_END)]
    holdout_origins = origins[(dates[origins] >= TEST_START) & (dates[origins + 1] <= dates[-1])]
    q, n_train = train_q(signal, returns, origins, dates)
    state_names = {0: "negative", 1: "neutral", 2: "positive"}
    position_names = {0: "cash", 1: "long"}
    policy_table = {
        state_names[s]: {position_names[p]: position_names[int(np.argmax(q[state_index(s, p)]))] for p in POSITIONS}
        for s in SIGNALS
    }
    models = ["No trade", "Buy and hold", "Fixed momentum rule", "Q-learning"]
    val = {name: evaluate(name, q, signal, returns, validation_origins, list(FILES))["metrics"] for name in models}
    tested = {name: evaluate(name, q, signal, returns, holdout_origins, list(FILES)) for name in models}
    table_order = models
    table = [r"\begin{tabular}{lrrrr}\toprule", "Policy & Cumulative return & Annualized return & Sharpe & Max drawdown " + r"\\", r"\midrule"]
    for name in table_order:
        m = tested[name]["metrics"]
        table.append(f"{name} & {m['cumulative_net_return']:.3f} & {m['annualized_geometric_return']:.3f} & {m['sharpe_rf_zero']:.2f} & {m['max_drawdown']:.3f} " + r"\\")
    table.append(r"\bottomrule\end{tabular}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "market_results_table.tex").write_text("\n".join(table) + "\n")
    # Plot equal-weight portfolio wealth paths, not individual ticker prices.
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    colors = {"No trade": "#777777", "Buy and hold": "#D55E00", "Fixed momentum rule": "#009E73", "Q-learning": "#0072B2"}
    holdout_dates = np.r_[dates[holdout_origins[0]], dates[holdout_origins + 1]]
    for name in table_order:
        ax.plot(holdout_dates, tested[name]["wealth"], label=name, lw=1.15, color=colors[name])
    ax.set(title="Equal-weight long/cash replay: 2018–2026", xlabel="Forecast origin", ylabel="Growth of $1 (net of stylized costs)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=.22); ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(OUT / "market_wealth.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)

    metrics = {
        "experiment_id": "C59-MKT-RL-01",
        "status": "exploratory_chronological_historical_bar_replay",
        "source": "Cached Yahoo Finance daily adjusted-close bars",
        "snapshot_id": "market-pilot-20261212T162009Z",
        "assets": list(FILES),
        "universe_rule": "Eight current surviving US equities; no point-in-time or delisted universe.",
        "data_start": str(prices.index[0].date()), "data_end": str(prices.index[-1].date()),
        "state": "20-session log momentum bucketed at -2% and +2%, plus current long/cash position; shared tabular state across eight assets.",
        "actions": {"0": "cash", "1": "long"},
        "event_order": "Observe close-t momentum and current position; set target position at close t; earn close-t to close-(t+1) adjusted-price return on new position; charge turnover cost on action; flatten at end of evaluation period.",
        "transaction_cost_per_unit_turnover": TRANSACTION_COST,
        "training": {"origin_end": str(TRAIN_END.date()), "episodes": EPISODES, "episode_length_sessions": EPISODE_DAYS, "gamma": GAMMA, "alpha": ALPHA, "epsilon_start": EPSILON_START, "epsilon_end": EPSILON_END, "training_asset_sessions": int(n_train), "training_random_seed": SEED},
        "learned_policy_table": policy_table,
        "learned_q_values": q.tolist(),
        "validation": {"start": str(VAL_START.date()), "end": str(VAL_END.date()), "origins": int(len(validation_origins)), "used_for_tuning": False, "metrics": val},
        "holdout": {"start": str(dates[holdout_origins[0]].date()), "end": str(dates[holdout_origins[-1]].date()), "forecast_origins": int(len(holdout_origins)), "metrics": {name: tested[name]["metrics"] for name in table_order}},
        "portfolio_convention": "Eight separately funded sleeves with equal initial capital; portfolio wealth is the average of sleeve wealth, with no cross-asset rebalancing; cash return zero; long-only; no leverage.",
        "limitations": ["Historical replay is not a market simulator: actions do not affect prices and execution is assumed at the close.", "The 5 bp one-way turnover charge is a stylized assumption, not measured execution cost or market impact.", "Adjusted prices are retrospective; the eight symbols are current survivors without delisted securities or point-in-time eligibility.", "The state is deliberately small and partially observed; no volatility, liquidity, cash, financing, borrow, or risk constraint is modeled.", "Q-learning repeatedly replays sampled one-year segments from the same training period; exploration does not create independent market paths.", "No statistical inference across independent market histories is available; the result is descriptive for one realized path."],
    }
    (OUT / "market_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    manifest = {"experiment_id": metrics["experiment_id"], "inputs": {}, "outputs": {}}
    for symbol, file_id in FILES.items():
        source = SNAPSHOT / f"{file_id}_yahoo_finance_yfinance_{symbol}.json"
        manifest["inputs"][str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in ("market_metrics.json", "market_results_table.tex", "market_wealth.pdf"):
        path = OUT / name
        manifest["outputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "market_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"validation": val, "holdout": metrics["holdout"], "training_asset_sessions": n_train, "holdout_origins": len(holdout_origins)}, indent=2))


if __name__ == "__main__":
    main()
