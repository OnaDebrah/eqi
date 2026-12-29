"""Execute the prespecified Chapter 25 synthetic trend studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch25/run.py

All parameters are fixed in protocol.md; no manuscript number is typed by hand.
"""
from pathlib import Path
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evoquant.strategies.trend import (backtest, breakout, crossover, ewma_vol,
                                       performance, regression_signal, tsmom,
                                       vol_target_weights)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

ASSETS = 6
DAYS = 5040
BURN = 300
SIGMA = np.array([0.10, 0.15, 0.20, 0.25, 0.12, 0.18])
TARGET, CAP, HALFLIFE = 0.10, 3.0, 60
BASE_COST = 2e-4
CRISIS = (4000, 4250)
metrics = {}


def table(name, headers, rows, fmt):
    text = "\\begin{tabular}{" + fmt + "}\\toprule\n"
    text += " & ".join(headers) + " \\\\\n\\midrule\n"
    text += "\n".join(" & ".join(map(str, row)) + " \\\\" for row in rows)
    text += "\n\\bottomrule\\end{tabular}\n"
    (OUT / (name + ".tex")).write_text(text)


def plot_save(fig, name):
    fig.savefig(OUT / (name + ".pdf"),
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def simulate(world, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((ASSETS, DAYS))
    daily_sigma = SIGMA[:, None] / np.sqrt(252.0)
    if world == "trend":
        phi, sd = 0.995, 0.0004
        eta = sd * np.sqrt(1 - phi ** 2)
        mu = np.zeros((ASSETS, DAYS))
        shocks = rng.standard_normal((ASSETS, DAYS))
        for t in range(1, DAYS):
            mu[:, t] = phi * mu[:, t - 1] + eta * shocks[:, t]
        nu = 0.0
    elif world == "random":
        mu = np.zeros((ASSETS, DAYS))
        nu = 0.0
    elif world == "regime":
        state = np.ones(ASSETS)
        mu = np.zeros((ASSETS, DAYS))
        switch = rng.random((ASSETS, DAYS))
        for t in range(DAYS):
            state = np.where(switch[:, t] < 0.004, -state, state)
            mu[:, t] = 0.0005 * state
        mu[:, CRISIS[0]:CRISIS[1]] = -0.004
        mu[:, CRISIS[1]:CRISIS[1] + 250] = 0.002
        nu = 1.0
    else:
        raise ValueError("unknown world")
    vol = np.broadcast_to(daily_sigma, (ASSETS, DAYS)).copy()
    if nu:
        vol[:, CRISIS[0]:CRISIS[1]] *= 1.5
    r = mu + vol * z
    prices = 100.0 * np.exp(np.cumsum(r, axis=1))
    return r, prices


def signals(name, prices, returns):
    a, t = prices.shape
    out = np.zeros((a, t))
    if name == "SMA 20/100":
        for i in range(a):
            s = crossover(prices[i], 20, 100)
            out[i] = np.where(np.isfinite(s), 2.0 * s - 1.0, 0.0)
            out[i, :100] = 0.0
    elif name == "Donchian 100":
        for i in range(a):
            s = breakout(prices[i], 100)
            out[i] = np.where(np.isfinite(s), 2.0 * s - 1.0, 0.0)
            out[i, :100] = 0.0
    elif name == "Regression 100":
        for i in range(a):
            out[i] = np.nan_to_num(regression_signal(prices[i], 100), nan=0.0)
    elif name == "TSMOM 252":
        for i in range(a):
            out[i] = np.nan_to_num(tsmom(returns[i], 252), nan=0.0)
    else:
        raise ValueError("unknown signal")
    return out


def sized_weights(sig, ret, vol_targeted=True):
    if not vol_targeted:
        return sig / ASSETS
    sigma = np.vstack([ewma_vol(ret[i], HALFLIFE) for i in range(ret.shape[0])])
    w = np.empty_like(sig)
    for i in range(sig.shape[0]):
        w[i] = vol_target_weights(sig[i], sigma[i], TARGET, CAP)
    return w / ASSETS


def run_world(world, seed, name, vol_targeted=True):
    ret, prices = simulate(world, seed)
    sig = signals(name, prices, ret)
    w = sized_weights(sig, ret, vol_targeted)
    out = backtest(ret, w, BASE_COST)
    return ret, sig, w, out


def stats_slice(out, lo=BURN):
    return performance(out["net"][lo:])


WORLD_SEEDS = {"trend": 250000, "random": 251000, "regime": 252000}
SIGNALS = ["SMA 20/100", "Donchian 100", "Regression 100", "TSMOM 252"]
SIGNAL_COLORS = {SIGNALS[0]: BLUE, SIGNALS[1]: ORANGE,
                 SIGNALS[2]: GREEN, SIGNALS[3]: RED}

# --------------------------------------------------------------------------- #
# C25-SIGNAL-01: signal characteristics on the trend world
# --------------------------------------------------------------------------- #
ret_t, prices_t = simulate("trend", WORLD_SEEDS["trend"])
sig_rows = []
signal_series = {}
for name in SIGNALS:
    s = signals(name, prices_t, ret_t)
    signal_series[name] = s
    years = (DAYS - BURN) / 252.0
    sl = s[:, BURN:]
    changes = np.sum(np.abs(np.diff((sl > 0).astype(float), axis=1)))
    holding = (sl.size / changes) / 252.0 if changes else np.inf
    trades = np.mean(np.sum(np.abs(np.diff(sl, axis=1)), axis=1)) / years
    frac_long = float(np.mean(sl > 0))
    sig_rows.append([name, f"{trades:.2f}", f"{frac_long:.3f}",
                     f"{holding:.2f}", f"{changes / years:.1f}"])
table("signals", ["Signal", "Trades/yr (asset)", "Fraction long",
                  "Holding (years)", "Sign changes/yr"], sig_rows, "lrrrr")

corr_rows = []
for i, a in enumerate(SIGNALS):
    row = [a]
    for b in SIGNALS:
        c = float(np.corrcoef(signal_series[a][:, BURN:].ravel(),
                              signal_series[b][:, BURN:].ravel())[0, 1])
        row.append(f"{c:.2f}")
    corr_rows.append(row)
table("signal_corr", ["Signal"] + [s.replace(" ", "") for s in SIGNALS],
      corr_rows, "lrrrr")
metrics["signal_trades_sma"] = float(sig_rows[0][1])
metrics["signal_holding_tsmom"] = float(sig_rows[3][3])

# --------------------------------------------------------------------------- #
# C25-PERF-01: Sharpe by world and signal, detail in the trend world
# --------------------------------------------------------------------------- #
perf_matrix = {}
detail_rows = []
for world in ("trend", "random", "regime"):
    for name in SIGNALS:
        ret, sig, w, out = run_world(world, WORLD_SEEDS[world], name)
        gross = performance(out["gross"][BURN:])["sharpe"]
        st = stats_slice(out)
        perf_matrix[(world, name)] = (gross, st["sharpe"])
        if world == "trend":
            detail_rows.append([name, f"{gross:.2f}", f"{st['sharpe']:.2f}",
                                f"{100 * st['mean']:.2f}",
                                f"{100 * st['vol']:.2f}", f"{st['skew']:+.2f}",
                                f"{100 * st['max_drawdown']:.1f}",
                                f"{np.mean(out['turnover'][BURN:]):.3f}"])
table("performance_matrix",
      ["World"] + [s.replace(" ", "") for s in SIGNALS],
      [[w] + [f"{perf_matrix[(w, s)][1]:.2f}" for s in SIGNALS]
       for w in ("trend", "random", "regime")], "lrrrr")
table("trend_detail", ["Signal", "Gross SR", "Net SR", "Mean (\\%)",
                       "Vol (\\%)", "Skew", "Max DD (\\%)", "Turnover"],
      detail_rows, "lrrrrrrr")
metrics.update({
    "perf_sharpe_trend_sma": perf_matrix[("trend", "SMA 20/100")][1],
    "perf_sharpe_trend_tsmom": perf_matrix[("trend", "TSMOM 252")][1],
    "perf_sharpe_random_sma": perf_matrix[("random", "SMA 20/100")][1],
    "perf_sharpe_random_tsmom": perf_matrix[("random", "TSMOM 252")][1],
    "perf_sharpe_regime_tsmom": perf_matrix[("regime", "TSMOM 252")][1],
})

# --------------------------------------------------------------------------- #
# C25-PERF-02: lookback sensitivity and per-asset dispersion
# --------------------------------------------------------------------------- #
LOOKBACKS = [(5, 20), (10, 50), (20, 100), (50, 200), (100, 400)]
lookback_rows = []
for fast, slow in LOOKBACKS:
    row = [f"{fast}/{slow}"]
    for world in ("trend", "random"):
        ret_w, prices_w = simulate(world, WORLD_SEEDS[world])
        sig_w = np.zeros_like(ret_w)
        for i in range(ASSETS):
            raw = crossover(prices_w[i], fast, slow)
            sig_w[i] = np.where(np.isfinite(raw), 2.0 * raw - 1.0, 0.0)
            sig_w[i, :slow] = 0.0
        w_w = sized_weights(sig_w, ret_w, True)
        out_w = backtest(ret_w, w_w, BASE_COST)
        row.append(f"{performance(out_w['net'][BURN:])['sharpe']:.2f}")
    lookback_rows.append(row)
table("lookbacks", ["Fast/slow", "Trend world", "Random world"],
      lookback_rows, "lrr")
metrics["lookback_5_20_trend"] = float(lookback_rows[0][1])
metrics["lookback_100_400_trend"] = float(lookback_rows[-1][1])

asset_rows = []
sig_asset = signals("TSMOM 252", prices_t, ret_t)
w_asset = sized_weights(sig_asset, ret_t, True)
for i in range(ASSETS):
    w_single = np.zeros_like(w_asset)
    w_single[i] = w_asset[i]
    out_single = backtest(ret_t, w_single, BASE_COST)
    st = performance(out_single["net"][BURN:])
    asset_rows.append([f"{i + 1}", f"{100 * SIGMA[i]:.0f}",
                       f"{st['sharpe']:.2f}", f"{100 * st['max_drawdown']:.1f}"])
table("assets", ["Asset", "Volatility (\\%)", "Net SR", "Max DD (\\%)"],
      asset_rows, "rrrr")
metrics["asset_sharpe_min"] = min(float(r[2]) for r in asset_rows)
metrics["asset_sharpe_max"] = max(float(r[2]) for r in asset_rows)

# --------------------------------------------------------------------------- #
# C25-VOL-01: volatility targeting versus constant notional
# --------------------------------------------------------------------------- #
vol_rows = []
for scheme, targeted in (("Volatility target", True), ("Constant notional", False)):
    ret, sig = ret_t, signals("TSMOM 252", prices_t, ret_t)
    w = sized_weights(sig, ret, targeted)
    out = backtest(ret, w, BASE_COST)
    st = stats_slice(out)
    vol_rows.append([scheme, f"{100 * st['mean']:.2f}", f"{100 * st['vol']:.2f}",
                     f"{st['sharpe']:.2f}", f"{100 * st['max_drawdown']:.1f}",
                     f"{np.mean(np.sum(np.abs(w[:, BURN:]), axis=0)):.2f}"])
table("vol_target", ["Sizing", "Mean (\\%)", "Vol (\\%)", "Sharpe",
                     "Max DD (\\%)", "Average gross leverage"], vol_rows, "lrrrrr")
metrics["vol_target_sharpe"] = float(vol_rows[0][3])
metrics["constant_notional_sharpe"] = float(vol_rows[1][3])

# --------------------------------------------------------------------------- #
# C25-COST-01: cost sensitivity and break-even
# --------------------------------------------------------------------------- #
COSTS = (0.0, 2e-4, 5e-4, 1e-3)
cost_rows = []
breakeven = {}
for name in ("SMA 20/100", "TSMOM 252"):
    sig = signals(name, prices_t, ret_t)
    w = sized_weights(sig, ret_t, True)
    sharpes = []
    for c in COSTS:
        out = backtest(ret_t, w, c)
        sharpes.append(performance(out["net"][BURN:])["sharpe"])
    be = "--"
    if sharpes[0] > 0 and sharpes[-1] < 0:
        lo, hi = COSTS[0], COSTS[-1]
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            out = backtest(ret_t, w, mid)
            if performance(out["net"][BURN:])["sharpe"] > 0:
                lo = mid
            else:
                hi = mid
        be = f"{1e4 * 0.5 * (lo + hi):.1f}"
    breakeven[name] = be
    cost_rows.append([name] + [f"{s:.2f}" for s in sharpes] + [be])
table("costs", ["Signal", "0 bp", "2 bp", "5 bp", "10 bp",
                "Break-even (bp)"], cost_rows, "lrrrrr")
metrics.update({"cost_breakeven_sma": breakeven["SMA 20/100"],
                "cost_breakeven_tsmom": breakeven["TSMOM 252"]})

# --------------------------------------------------------------------------- #
# C25-CRISIS-01: crisis-window convexity
# --------------------------------------------------------------------------- #
ret_r, prices_r = simulate("regime", WORLD_SEEDS["regime"])
lo_b, hi_b = CRISIS


def window_return(net, lo, hi):
    return float(np.prod(1.0 + net[lo:hi]) - 1.0)


crisis_rows = []
sig_tsmom = signals("TSMOM 252", prices_r, ret_r)
w_tsmom = sized_weights(sig_tsmom, ret_r, True)
out_tsmom = backtest(ret_r, w_tsmom, BASE_COST)
st_tsmom = performance(out_tsmom["net"][BURN:])
crisis_rows.append(["Trend (TSMOM 252)", f"{100 * window_return(out_tsmom['net'], lo_b, hi_b):+.2f}",
                    f"{100 * st_tsmom['mean']:.2f}", f"{st_tsmom['sharpe']:.2f}"])

w_long = np.full((ASSETS, DAYS), 1.0 / ASSETS)
out_long = backtest(ret_r, w_long, BASE_COST)
st_long = performance(out_long["net"][BURN:])
crisis_rows.append(["Long-only equal weight",
                    f"{100 * window_return(out_long['net'], lo_b, hi_b):+.2f}",
                    f"{100 * st_long['mean']:.2f}", f"{st_long['sharpe']:.2f}"])

rng_p = np.random.default_rng(253000)
placebo = np.where(rng_p.random((ASSETS, DAYS)) < 0.5, -1.0, 1.0)
w_placebo = sized_weights(placebo, ret_r, True)
out_placebo = backtest(ret_r, w_placebo, BASE_COST)
st_placebo = performance(out_placebo["net"][BURN:])
crisis_rows.append(["Random-sign placebo",
                    f"{100 * window_return(out_placebo['net'], lo_b, hi_b):+.2f}",
                    f"{100 * st_placebo['mean']:.2f}", f"{st_placebo['sharpe']:.2f}"])
table("crisis", ["Portfolio", "Crisis window (\\%)", "Full-sample mean (\\%)",
                 "Sharpes"], crisis_rows, "lrrr")
metrics.update({"crisis_trend_return": float(window_return(out_tsmom["net"], lo_b, hi_b)),
                "crisis_long_return": float(window_return(out_long["net"], lo_b, hi_b)),
                "crisis_placebo_return": float(window_return(out_placebo["net"], lo_b, hi_b))})

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for world, ax, title in (("trend", axes[0], "Trend world"),
                         ("random", axes[1], "Random-walk world")):
    for name in SIGNALS:
        ret, sig, w, out = run_world(world, WORLD_SEEDS[world], name)
        equity = np.cumprod(1.0 + out["net"])
        ax.plot(np.arange(equity.size) / 252.0, equity, lw=1.1,
                color=SIGNAL_COLORS[name], label=name)
    ax.axvline(BURN / 252.0, color=GREY, lw=0.6, ls=":")
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("Years")
axes[0].set_ylabel("Growth of one unit")
axes[0].legend(frameon=False, fontsize=6.3)
fig.tight_layout()
plot_save(fig, "equity")

fig, ax = plt.subplots(figsize=(4.6, 2.8))
for world, color in (("trend", BLUE), ("random", RED)):
    ret_w, sig_w, w_w, out_w = run_world(world, WORLD_SEEDS[world], "TSMOM 252")
    equity = np.cumprod(1.0 + out_w["net"])
    dd = equity / np.maximum.accumulate(equity) - 1.0
    ax.plot(np.arange(dd.size) / 252.0, 100 * dd, lw=1.2, color=color,
            label=world)
ax.set_xlabel("Years")
ax.set_ylabel("Drawdown (%)")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "drawdown")

fig, ax = plt.subplots(figsize=(3.8, 2.7))
for name in ("SMA 20/100", "TSMOM 252"):
    sig = signals(name, prices_t, ret_t)
    w = sized_weights(sig, ret_t, True)
    xs = np.array([0, 2, 5, 10, 20]) / 1e4
    ys = []
    for c in xs:
        out = backtest(ret_t, w, float(c))
        ys.append(performance(out["net"][BURN:])["sharpe"])
    ax.plot(1e4 * xs, ys, "o-", ms=3, lw=1.2, color=SIGNAL_COLORS[name],
            label=name)
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("Proportional cost (bp)")
ax.set_ylabel("Net Sharpe ratio")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "costs")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
sl = slice(lo_b - 250, hi_b + 100)
for label, out, color in (("Trend", out_tsmom, BLUE),
                          ("Long-only", out_long, RED),
                          ("Placebo", out_placebo, GREY)):
    eq = np.cumprod(1.0 + out["net"][sl])
    ax.plot(np.arange(eq.size), eq, lw=1.2, color=color, label=label)
ax.axvline(250, color="k", lw=0.6, ls="--")
ax.set_xlabel("Trading days around the crisis window")
ax.set_ylabel("Growth of one unit")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "crisis_path")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 25,
    "experiments": ["C25-SIGNAL-01", "C25-PERF-01", "C25-VOL-01",
                    "C25-COST-01", "C25-CRISIS-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch25/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch25/run.py",
                         ROOT / "research/experiments/ch25/protocol.md",
                         ROOT / "evoquant/python/evoquant/strategies/trend.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
