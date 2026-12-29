"""Causal monthly HMM overlay on a SPY/TLT market-data pair.

This exploratory market example supplements the controlled synthetic studies
in run.py. Refit every 12 months on the prior 120 observations, filter only
through the information available before each tested month, and exclude an
incomplete final calendar month.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from evoquant.strategies.regimes import baum_welch, filtered_probabilities

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DATA = ROOT / "datasets/private/market-returns-market-pilot-20261212T152702Z-yahoo-only"
LOCAL_OUT = ROOT / "datasets/private/chapter35-market-regime-v1"
SYMBOLS = ("spy", "tlt")
TRAIN = 120
REFIT = 12
COST = 0.001
CALM_WEIGHTS = np.array([0.60, 0.40])
STRESS_WEIGHTS = np.array([0.20, 0.80])


def load_monthly():
    columns = []
    for symbol in SYMBOLS:
        df = pd.read_csv(DATA / f"{symbol}_daily_returns.csv", parse_dates=["date"])
        columns.append(df.set_index("date")["yahoo_adj_close_total_return_basis"].rename(symbol.upper()))
    daily = pd.concat(columns, axis=1, join="inner").dropna()
    levels = daily.resample("ME").last()
    # Data snapshots end mid-December 2026; do not treat that partial month as
    # a completed monthly return.
    final_session = daily.index[-1]
    if final_session.day != (final_session + pd.offsets.MonthEnd(0)).day:
        levels = levels.iloc[:-1]
    returns = levels.pct_change().dropna()
    return levels, returns


def ordered_fit(x, seed):
    """Use a few deterministic initialisations and order by SPY volatility."""
    fits = [baum_welch(x, 2, n_iter=60, seed=seed + j) for j in range(4)]
    fit = max(fits, key=lambda result: result["loglik"])
    order = np.argsort(np.sqrt(fit["cov"][:, 0, 0]))
    return (fit["mu"][order], fit["cov"][order],
            fit["P"][np.ix_(order, order)], fit["pi"][order])


def summarize(r, turnover):
    wealth = np.cumprod(1 + r)
    years = len(r) / 12
    ann = wealth[-1] ** (1 / years) - 1
    vol = np.std(r, ddof=1) * np.sqrt(12)
    sharpe = np.mean(r) / np.std(r, ddof=1) * np.sqrt(12)
    dd = np.min(wealth / np.maximum.accumulate(wealth) - 1)
    return {"cagr_pct": float(100*ann), "vol_pct": float(100*vol),
            "sharpe_zero_rate": float(sharpe), "max_drawdown_pct": float(100*dd),
            "mean_monthly_turnover": float(np.mean(turnover))}


def write_table(results):
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Portfolio & CAGR (\%) & Vol (\%) & Sharpe & Max DD (\%) & Turnover " + r"\\",
             r"\midrule"]
    for name, m in results.items():
        lines.append(f"{name} & {m['cagr_pct']:.2f} & {m['vol_pct']:.2f} & "
                     f"{m['sharpe_zero_rate']:.2f} & {m['max_drawdown_pct']:.2f} & "
                     f"{m['mean_monthly_turnover']:.3f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "market_allocation.tex").write_text("\n".join(lines) + "\n")


def main():
    levels, returns = load_monthly()
    x = returns[["SPY", "TLT"]].to_numpy()
    dates = returns.index
    test_idx = np.arange(TRAIN, len(x))
    n = len(test_idx)
    probs = np.full(n, np.nan)
    regime_ret = np.zeros(n)
    static_ret = np.zeros(n)
    defensive_ret = np.zeros(n)
    regime_turn, static_turn, defensive_turn = [], [], []
    prev_w = np.zeros(2)
    prev_static = np.zeros(2)
    prev_defensive = np.zeros(2)
    params = None

    for j, t in enumerate(test_idx):
        if params is None or j % REFIT == 0:
            train = x[t-TRAIN:t]
            mu, cov, P, pi = ordered_fit(train, 35000 + int(t))
            state_w = np.array([CALM_WEIGHTS, STRESS_WEIGHTS])
            params = (mu, cov, P, pi, state_w)
        mu, cov, P, pi, state_w = params
        history = x[max(0, t-TRAIN):t]
        p = filtered_probabilities(history, mu, cov, P, pi)[-1]
        # State zero is labelled calm by lower training-window SPY volatility.
        p_stress = float(p[1])
        w = (1-p_stress)*state_w[0] + p_stress*state_w[1]
        r = x[t]
        probs[j] = p_stress
        regime_turn.append(float(np.abs(w-prev_w).sum()))
        static_turn.append(float(np.abs(CALM_WEIGHTS-prev_static).sum()))
        defensive_turn.append(float(np.abs(STRESS_WEIGHTS-prev_defensive).sum()))
        regime_ret[j] = float(w @ r) - COST*regime_turn[-1]
        static_ret[j] = float(CALM_WEIGHTS @ r) - COST*static_turn[-1]
        defensive_ret[j] = float(STRESS_WEIGHTS @ r) - COST*defensive_turn[-1]
        prev_w, prev_static, prev_defensive = w, CALM_WEIGHTS, STRESS_WEIGHTS

    eval_dates = dates[test_idx]
    returns_out = pd.DataFrame({"date": eval_dates, "spy": x[test_idx, 0],
                                "tlt": x[test_idx, 1], "filtered_stress_probability": probs,
                                "regime_equity_weight": CALM_WEIGHTS[0] -
                                (CALM_WEIGHTS[0]-STRESS_WEIGHTS[0])*probs,
                                "regime_blend": regime_ret, "static_60_40": static_ret,
                                "static_20_80": defensive_ret})
    portfolios = {
        "Static 60/40": summarize(static_ret, static_turn),
        "Static 20/80": summarize(defensive_ret, defensive_turn),
        "Filtered regime": summarize(regime_ret, regime_turn),
    }
    write_table(portfolios)
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    returns_out.to_csv(LOCAL_OUT / "market_regime_walkforward.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1]})
    for key, label, color in (("static_60_40", "Static 60/40", "#0072B2"),
                              ("static_20_80", "Static 20/80", "#009E73"),
                              ("regime_blend", "Filtered regime", "#D55E00")):
        axes[0].plot(eval_dates, np.cumprod(1+returns_out[key]), label=label,
                     color=color, lw=1.1)
    axes[0].set_ylabel("Growth of one dollar")
    axes[0].set_title("Causal HMM overlay: SPY/TLT market-data illustration")
    axes[0].legend(ncol=3, frameon=False, loc="upper left")
    axes[0].grid(alpha=.25)
    axes[1].plot(eval_dates, probs, color="#CC79A7", lw=1.0,
                 label="Filtered high-volatility-state probability")
    axes[1].axhline(.5, color="#555555", lw=.7, ls="--", label="0.5 reference")
    axes[1].set_ylabel("Filtered probability")
    axes[1].set_ylim(-.03, 1.03)
    axes[1].grid(alpha=.25)
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(OUT / "market_regimes.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    # Descriptive state-detection diagnostic: label realised months by the
    # trailing 12-month SPY volatility, never as the known true regime.
    stress_proxy = returns["SPY"].rolling(12).std().reindex(eval_dates).to_numpy()
    cutoff = float(np.nanquantile(stress_proxy, .75))
    high_vol = stress_proxy >= cutoff
    metric = {
        "first_monthly_level": str(levels.index[0].date()),
        "last_completed_month": str(levels.index[-1].date()),
        "first_oos_month": str(eval_dates[0].date()),
        "last_oos_month": str(eval_dates[-1].date()),
        "oos_months": int(n), "refit_months": REFIT, "training_months": TRAIN,
        "high_vol_proxy_cutoff_12m_spy_vol_pct": 100*cutoff,
        "mean_filtered_stress_probability_in_top_quartile_vol_months":
            float(np.mean(probs[high_vol])),
        "mean_filtered_stress_probability_other_months": float(np.mean(probs[~high_vol])),
        "portfolios": portfolios,
        "limitations": ["two ETFs, two Gaussian states and short monthly sample",
                        "states are statistical volatility clusters, not dated business-cycle labels",
                        "weights (60/40 calm, 20/80 stress) are illustrative policy choices",
                        "Yahoo histories are retrospectively adjusted; no point-in-time prices",
                        "10 bp turnover cost is illustrative; no taxes or market impact"],
    }
    (OUT / "market_regime_manifest.json").write_text(json.dumps(metric, indent=2)+"\n")
    print(json.dumps(metric, indent=2))


if __name__ == "__main__":
    main()
