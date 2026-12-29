"""Exploratory historical-bar replay for Chapter 60's small neural policy."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T152702Z"
OUT = Path(__file__).resolve().parent / "market"
FILES = {"SPY": "01_yahoo_finance_yfinance_SPY.json", "IEF": "07_yahoo_finance_yfinance_IEF.json"}
TRAIN_END = pd.Timestamp("2015-12-31")
VAL_START, VAL_END = pd.Timestamp("2016-01-01"), pd.Timestamp("2019-12-31")
TEST_START = pd.Timestamp("2020-01-01")
COST, GAMMA, LR, ENTROPY = 0.0005, 0.99, 0.0005, 0.005
EPISODES, EPISODE_DAYS, HIDDEN, SEED = 300, 252, 8, 600060
ACTIONS = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.5))


def load_close(symbol, filename):
    raw = json.loads((SNAPSHOT / filename).read_text())["payload"]["bars"]
    frame = pd.DataFrame(raw)
    dates = pd.to_datetime(frame["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    close = pd.Series(pd.to_numeric(frame["Adj Close"], errors="coerce").to_numpy(), index=dates, name=symbol).dropna()
    return close[~close.index.duplicated(keep="last")].sort_index()


def load_data():
    prices = pd.concat({s: load_close(s, f) for s, f in FILES.items()}, axis=1, join="inner").dropna()
    returns = prices.pct_change().to_numpy()
    logp = np.log(prices)
    features = np.column_stack([
        logp["SPY"].diff(20), logp["IEF"].diff(20),
        logp["SPY"].diff(60), logp["IEF"].diff(60),
        returns[:, 0] * 0 + pd.Series(returns[:, 0]).rolling(20).std().to_numpy(),
        returns[:, 1] * 0 + pd.Series(returns[:, 1]).rolling(20).std().to_numpy(),
    ])
    origins = np.arange(60, len(prices) - 1)
    valid = np.isfinite(features[origins]).all(axis=1) & np.isfinite(returns[origins + 1]).all(axis=1)
    return prices, returns, features, origins[valid]


def init_net(rng, n_features):
    return [[ [rng.gauss(0, .12) for _ in range(n_features)] for _ in range(HIDDEN)],
            [0.0] * HIDDEN,
            [[rng.gauss(0, .12) for _ in range(HIDDEN)] for _ in ACTIONS],
            [0.0] * len(ACTIONS)]


def forward(net, x):
    w1, b1, w2, b2 = net
    h = [math.tanh(b1[j] + sum(w1[j][k] * x[k] for k in range(len(x)))) for j in range(HIDDEN)]
    logits = [b2[a] + sum(w2[a][j] * h[j] for j in range(HIDDEN)) for a in range(len(ACTIONS))]
    m = max(logits); ex = [math.exp(z - m) for z in logits]; den = sum(ex)
    return h, [v / den for v in ex]


def observation(features, old_weights, mean, scale):
    z = np.clip((features - mean) / scale, -5, 5)
    return [*z.tolist(), old_weights[0], old_weights[1], 1.0]


def transition(nav, weights, target, next_returns):
    turnover = abs(target[0] - weights[0]) + abs(target[1] - weights[1])
    post_cost = nav * max(0.0, 1.0 - COST * turnover)
    gross = target[0] * next_returns[0] + target[1] * next_returns[1]
    nav_next = post_cost * (1.0 + gross)
    denom = max(1e-12, 1.0 + gross)
    drifted = (target[0] * (1.0 + next_returns[0]) / denom,
               target[1] * (1.0 + next_returns[1]) / denom)
    return nav_next, drifted, math.log(max(nav_next / nav, 1e-12)), turnover


def train(features, returns, dates, origins, mean, scale):
    train_origins = origins[(dates[origins] <= TRAIN_END) & (dates[origins + 1] <= TRAIN_END)]
    rng = random.Random(SEED)
    net = init_net(rng, features.shape[1] + 3)
    baseline, seen = 0.0, 0
    for ep in range(EPISODES):
        start = rng.randrange(0, max(1, len(train_origins) - EPISODE_DAYS + 1))
        window = train_origins[start:start + EPISODE_DAYS]
        weights = (0.0, 0.0); nav = 1.0; records = []; rewards = []
        for origin in window:
            x = observation(features[origin], weights, mean, scale); h, p = forward(net, x)
            u = rng.random(); action = next((i for i, prob in enumerate(p) if (u := u - prob) < 0), len(p) - 1)
            target = ACTIONS[action]
            nav, weights, reward, _ = transition(nav, weights, target, returns[origin + 1])
            records.append((x, h, p, action)); rewards.append(reward * 1000)
        if weights != (0.0, 0.0):
            rewards[-1] -= COST * (abs(weights[0]) + abs(weights[1])) * 1000
        g = 0.0; rtg = [0.0] * len(rewards)
        for t in range(len(rewards) - 1, -1, -1):
            g = rewards[t] + GAMMA * g; rtg[t] = g
        avg = sum(rtg) / max(1, len(rtg))
        baseline = avg if seen == 0 else .95 * baseline + .05 * avg; seen += 1
        grad = [[[0.0] * len(records[0][0]) for _ in range(HIDDEN)], [0.0] * HIDDEN,
                [[0.0] * HIDDEN for _ in ACTIONS], [0.0] * len(ACTIONS)]
        for (x, h, p, a), ret in zip(records, rtg):
            adv = max(-20.0, min(20.0, ret - baseline))
            ent = -sum(pi * math.log(max(pi, 1e-12)) for pi in p)
            dz = [adv * ((1.0 if j == a else 0.0) - p[j]) + ENTROPY * (-p[j] * (math.log(max(p[j], 1e-12)) + ent)) for j in range(len(ACTIONS))]
            dh = [sum(dz[k] * net[2][k][j] for k in range(len(ACTIONS))) for j in range(HIDDEN)]
            for ai in range(len(ACTIONS)):
                grad[3][ai] += dz[ai]
                for j in range(HIDDEN): grad[2][ai][j] += dz[ai] * h[j]
            for j in range(HIDDEN):
                d = dh[j] * (1 - h[j] * h[j]); grad[1][j] += d
                for k in range(len(x)): grad[0][j][k] += d * x[k]
        norm = math.sqrt(sum(v*v for mat in (grad[0], grad[2]) for row in mat for v in row) + sum(v*v for arr in (grad[1], grad[3]) for v in arr))
        step = LR / len(records) * min(1.0, 1.0 / max(norm, 1e-12))
        for j in range(HIDDEN):
            net[1][j] += step * grad[1][j]
            for k in range(len(net[0][j])): net[0][j][k] += step * grad[0][j][k]
        for a in range(len(ACTIONS)):
            net[3][a] += step * grad[3][a]
            for j in range(HIDDEN): net[2][a][j] += step * grad[2][a][j]
    return net, len(train_origins)


def evaluate(name, net, origins, features, returns, mean, scale):
    nav, weights = 1.0, (0.0, 0.0); wealth = [1.0]; exposure = []; turnover = 0.0
    monthly_action = None; month = None
    for origin in origins:
        date = pd.Timestamp(features_dates[origin])
        if name == "Neural policy":
            _, p = forward(net, observation(features[origin], weights, mean, scale)); target = ACTIONS[max(range(4), key=lambda i: p[i])]
        elif name == "Cash": target = (0.0, 0.0)
        elif name == "SPY buy-and-hold": target = (1.0, 0.0)
        elif name == "IEF buy-and-hold": target = (0.0, 1.0)
        elif name == "Daily 50/50": target = (0.5, 0.5)
        else: raise ValueError(name)
        nav, weights, _, tv = transition(nav, weights, target, returns[origin + 1]); wealth.append(nav)
        turnover += tv; exposure.append(target[0] + target[1])
    if weights != (0.0, 0.0): nav *= max(0.0, 1.0 - COST * (abs(weights[0]) + abs(weights[1]))); wealth[-1] = nav
    wealth = np.asarray(wealth); daily = np.diff(wealth) / wealth[:-1]
    years = len(daily) / 252
    vol = float(np.std(daily, ddof=1) * np.sqrt(252)) if len(daily) > 1 else 0.0
    sharpe = float(np.mean(daily) / np.std(daily, ddof=1) * np.sqrt(252)) if len(daily) > 1 and np.std(daily, ddof=1) else 0.0
    dd = wealth / np.maximum.accumulate(wealth) - 1
    return {"wealth": wealth, "metrics": {"cumulative_net_return": float(wealth[-1] - 1), "annualized_geometric_return": float(wealth[-1] ** (1 / years) - 1), "annualized_volatility": vol, "sharpe_rf_zero": sharpe, "max_drawdown": float(dd.min()), "average_risky_exposure": float(np.mean(exposure)), "turnover_per_day": turnover / max(len(daily), 1)}}


def main():
    global features_dates
    prices, returns, features, origins = load_data(); dates = prices.index; features_dates = dates
    train_origins = origins[(dates[origins] <= TRAIN_END) & (dates[origins + 1] <= TRAIN_END)]
    mean = np.nanmean(features[train_origins], axis=0); scale = np.nanstd(features[train_origins], axis=0); scale[scale < 1e-12] = 1.0
    net, ntrain = train(features, returns, dates, origins, mean, scale)
    validation = origins[(dates[origins] >= VAL_START) & (dates[origins + 1] <= VAL_END)]
    holdout = origins[(dates[origins] >= TEST_START) & (dates[origins + 1] <= dates[-1])]
    names = ["Cash", "SPY buy-and-hold", "IEF buy-and-hold", "Daily 50/50", "Neural policy"]
    val = {n: evaluate(n, net, validation, features, returns, mean, scale)["metrics"] for n in names}
    results = {n: evaluate(n, net, holdout, features, returns, mean, scale) for n in names}
    OUT.mkdir(parents=True, exist_ok=True)
    table = [r"\begin{tabular}{lrrrr}", r"\toprule", "Policy & Cumulative & Annualized & Sharpe & Max DD " + r"\\", r"\midrule"]
    for n in names:
        m = results[n]["metrics"]; table.append(f"{n} & {m['cumulative_net_return']:.3f} & {m['annualized_geometric_return']:.3f} & {m['sharpe_rf_zero']:.2f} & {m['max_drawdown']:.3f} " + r"\\")
    table.append(r"\bottomrule\end{tabular}"); (OUT / "market_results_table.tex").write_text("\n".join(table) + "\n")
    fig, ax = plt.subplots(figsize=(7.0, 4.0)); colors = ["#777777", "#D55E00", "#0072B2", "#009E73", "#CC79A7"]
    xdates = np.r_[dates[holdout[0]], dates[holdout + 1]]
    for n, color in zip(names, colors): ax.plot(xdates, results[n]["wealth"], label=n, lw=1.1, color=color)
    ax.set(title="Deep RL portfolio replay: SPY and IEF, 2020–2026", xlabel="Date", ylabel="Growth of $1 (net of stylized costs)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y")); ax.grid(alpha=.22); ax.legend(frameon=False, fontsize=7); fig.tight_layout()
    fig.savefig(OUT / "market_wealth.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)
    metrics = {"experiment_id": "C60-MKT-DRL-01", "status": "exploratory_chronological_historical_bar_replay", "source": "Cached Yahoo Finance daily adjusted-close bars", "snapshot_id": "market-pilot-20261212T152702Z", "assets": list(FILES), "data_start": str(dates[0].date()), "data_end": str(dates[-1].date()), "universe_rule": "Two broad US-listed ETF proxies with histories available at extraction; no point-in-time universe study.", "features": ["20-session log return for SPY and IEF", "60-session log return for SPY and IEF", "20-session daily-return volatility for SPY and IEF", "current risky weights"], "actions": {str(i): list(w) for i, w in enumerate(ACTIONS)}, "event_order": "Observe close-t features; rebalance to target at close t; charge 5 bp per unit L1 risky-weight turnover against NAV; earn next close-to-close adjusted return; flatten at evaluation endpoint.", "training": {"end": str(TRAIN_END.date()), "episodes": EPISODES, "episode_length_sessions": EPISODE_DAYS, "seed": SEED, "learning_rate": LR, "gamma": GAMMA, "training_origins": int(ntrain), "normalization": "Feature mean and standard deviation estimated from training origins only."}, "validation": {"start": str(VAL_START.date()), "end": str(VAL_END.date()), "origins": int(len(validation)), "metrics": val}, "holdout": {"start": str(dates[holdout[0]].date()), "end": str(dates[holdout[-1] + 1].date()), "origins": int(len(holdout)), "metrics": {n: results[n]["metrics"] for n in names}}, "portfolio_convention": "Daily target weights over a two-asset long-only portfolio; residual cash earns zero; actual weights drift after each return and are rebalanced at the next close.", "limitations": ["Historical replay is not a market simulator; orders are assumed to fill at adjusted closes and actions do not affect prices.", "The 5 bp cost is stylized and excludes spread, market impact, taxes, financing and ETF tracking effects.", "Adjusted histories are retrospective; point-in-time constituents, delisted instruments and historical fund conditions are not modeled.", "Episodes are overlapping windows from one realized market history, not independent samples.", "Only two ETFs, four target allocations and one locked holdout path are studied; results are descriptive, with no statistical inference."], "results": {n: results[n]["metrics"] for n in names}, "policy_action_counts": {}}
    # Record greedy holdout actions for transparency.
    counts = {str(i): 0 for i in range(len(ACTIONS))}; w = (0.0, 0.0)
    for origin in holdout:
        _, p = forward(net, observation(features[origin], w, mean, scale)); ai = max(range(4), key=lambda i: p[i]); counts[str(ai)] += 1; w = ACTIONS[ai]
    metrics["policy_action_counts"] = counts
    (OUT / "market_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    manifest = {"experiment_id": metrics["experiment_id"], "inputs": {}, "outputs": {}}
    for symbol, filename in FILES.items():
        path = SNAPSHOT / filename; manifest["inputs"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for filename in ("market_metrics.json", "market_results_table.tex", "market_wealth.pdf"):
        path = OUT / filename; manifest["outputs"][filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "market_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"validation": val, "holdout": metrics["holdout"], "policy_action_counts": counts}, indent=2))


if __name__ == "__main__": main()
