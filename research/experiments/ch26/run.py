"""Execute the prespecified Chapter 26 synthetic momentum studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch26/run.py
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

from evoquant.strategies.momentum import (bear_scale, portfolio,
                                          quantile_weights,
                                          residual_scores,
                                          scale_constant_vol, summary,
                                          ts_scores, xs_scores)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

N, MONTHS, BURN = 30, 300, 60
COST = 10e-4
SEEDS = {"momentum": 260000, "none": 261000, "crash": 262000}
CRASH_START, BEAR_LEN, REBOUND_LEN = 200, 24, 3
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
    beta = rng.uniform(0.7, 1.3, N)
    sig = rng.uniform(0.04, 0.07, N)
    mkt = rng.normal(0.005, 0.04, MONTHS)
    q = np.zeros((N, MONTHS))
    if world != "none":
        phi = 0.89
        eta = 0.004 * np.sqrt(1.0 - phi ** 2)
        q[:, 0] = rng.normal(0.0, 0.004, N)
        for t in range(1, MONTHS):
            q[:, t] = phi * q[:, t - 1] + rng.normal(0.0, eta, N)
    eps = rng.normal(0.0, 1.0, (N, MONTHS))
    r = beta[:, None] * mkt[None, :] + q + sig[:, None] * eps
    if world == "crash":
        score = xs_scores(r[:, :CRASH_START + 1], 12, 1)[:, CRASH_START]
        k = N // 5
        order = np.argsort(score)
        loser = np.zeros(N)
        loser[order[:k]] = 1.0
        noise = sig[:, None] * rng.normal(0.0, 1.0, (N, BEAR_LEN + REBOUND_LEN))
        mkt[CRASH_START:CRASH_START + BEAR_LEN] = -0.025
        mkt[CRASH_START + BEAR_LEN:CRASH_START + BEAR_LEN + REBOUND_LEN] = 0.06
        for j in range(BEAR_LEN):
            r[:, CRASH_START + j] = -0.025 - 0.005 * loser + 0.5 * noise[:, j]
        for j in range(REBOUND_LEN):
            r[:, CRASH_START + BEAR_LEN + j] = (
                0.06 + 0.10 * loser + 0.5 * noise[:, BEAR_LEN + j])
    return r, mkt


def hold(weights, every):
    out = weights.copy()
    for t in range(every, weights.shape[1]):
        if t % every != 0:
            out[:, t] = out[:, t - 1]
    return out


def book(weights, r, cost=COST):
    out = portfolio(weights, r, cost)
    return out, summary(out["net"][BURN:])


def cs_book(r, lookback=12, skip=1):
    return quantile_weights(xs_scores(r, lookback, skip), 5)


def ts_book(r, lookback=12):
    raw = ts_scores(r, lookback)
    return np.nan_to_num(raw, nan=0.0) / N


def crash_window(net):
    lo = CRASH_START - 1
    hi = CRASH_START + BEAR_LEN + REBOUND_LEN - 1
    return float(np.prod(1.0 + net[lo:hi]) - 1.0)


panels = {w: simulate(w, SEEDS[w]) for w in SEEDS}

# --------------------------------------------------------------------------- #
# C26-CS-01: lookback sensitivity
# --------------------------------------------------------------------------- #
LOOKBACKS = (3, 6, 12, 24)
lookback_rows = []
for lb in LOOKBACKS:
    row = [f"{lb}"]
    for world in ("momentum", "none"):
        r, _ = panels[world]
        out, st = book(cs_book(r, lb, 1), r)
        row.append(f"{st['sharpe']:.2f}")
    lookback_rows.append(row)
table("lookbacks", ["Lookback (months)", "Momentum world", "No-momentum world"],
      lookback_rows, "rrr")
metrics["lookback_12_momentum"] = float(lookback_rows[2][1])
metrics["lookback_3_momentum"] = float(lookback_rows[0][1])

# --------------------------------------------------------------------------- #
# C26-TS-01: time-series versus cross-sectional
# --------------------------------------------------------------------------- #
r_m, _ = panels["momentum"]
w_cs = cs_book(r_m, 12, 1)
w_ts = ts_book(r_m, 12)
w_mix = 0.5 * w_cs + 0.5 * w_ts
rows = []
series = {}
for label, w in (("Cross-sectional", w_cs), ("Time-series", w_ts),
                 ("50/50 combination", w_mix)):
    out, st = book(w, r_m)
    series[label] = out["net"]
    rows.append([label, f"{100 * st['mean']:.2f}", f"{100 * st['vol']:.2f}",
                 f"{st['sharpe']:.2f}", f"{st['skew']:+.2f}",
                 f"{100 * st['max_drawdown']:.1f}"])
table("ts_cs", ["Book", "Mean (\\%)", "Vol (\\%)", "Sharpe", "Skew",
                "Max DD (\\%)"], rows, "lrrrrr")
corr = float(np.corrcoef(series["Cross-sectional"], series["Time-series"])[0, 1])
metrics.update({"ts_cs_corr": corr,
                "cs_sharpe": float(rows[0][3]),
                "ts_sharpe": float(rows[1][3]),
                "mix_sharpe": float(rows[2][3])})

# --------------------------------------------------------------------------- #
# C26-LEG-01: leg decomposition, granularity and subperiods
# --------------------------------------------------------------------------- #
leg_rows = []
for label, world in (("Momentum", "momentum"), ("No momentum", "none")):
    r_w, _ = panels[world]
    w_w = cs_book(r_w, 12, 1)
    long_w = np.where(w_w > 0, w_w, 0.0)
    short_w = np.where(w_w < 0, w_w, 0.0)
    out_l = portfolio(long_w, r_w, COST)
    out_s = portfolio(short_w, r_w, COST)
    out_b = portfolio(w_w, r_w, COST)
    f = lambda x: summary(x[BURN:])
    leg_rows.append([label, f"{100 * f(out_l['net'])['mean']:.2f}",
                     f"{100 * f(out_s['net'])['mean']:.2f}",
                     f"{100 * f(out_b['net'])['mean']:.2f}",
                     f"{f(out_b['net'])['sharpe']:.2f}"])
table("legs", ["World", "Long leg mean (\\%)", "Short leg mean (\\%)",
               "Long--short mean (\\%)", "L--S Sharpe"], leg_rows, "lrrrr")
metrics["leg_long_momentum"] = float(leg_rows[0][1])
metrics["leg_short_momentum"] = float(leg_rows[0][2])

gran_rows = []
for q in (3, 5, 10):
    row = [f"{q}"]
    for world in ("momentum", "none"):
        r_w, _ = panels[world]
        out, st = book(quantile_weights(xs_scores(r_w, 12, 1), q), r_w)
        row.append(f"{st['sharpe']:.2f}")
    gran_rows.append(row)
table("granularity", ["Quantiles", "Momentum world", "No-momentum world"],
      gran_rows, "rrr")
metrics["quantile10_sharpe"] = float(gran_rows[-1][1])

half = (MONTHS - BURN) // 2
sub_rows = []
for label, builder in (("Cross-sectional", lambda r: cs_book(r, 12, 1)),
                       ("Time-series", lambda r: ts_book(r, 12))):
    row = [label]
    for seg in (slice(BURN, BURN + half), slice(BURN + half, MONTHS)):
        out = portfolio(builder(r_m), r_m, COST)["net"]
        row.append(f"{summary(out[seg])['sharpe']:.2f}")
    sub_rows.append(row)
table("subperiods", ["Book", "First half", "Second half"], sub_rows, "lrr")

# --------------------------------------------------------------------------- #
# C26-TURN-01: rebalance frequency and costs
# --------------------------------------------------------------------------- #
turn_rows = []
for every in (1, 3, 6):
    held = hold(cs_book(r_m, 12, 1), every)
    row = [f"{every}"]
    for cost in (0.0, 1e-3, 2e-3):
        _, st = book(held, r_m, cost)
        row.append(f"{st['sharpe']:.2f}")
    base_out = portfolio(held, r_m, 0.0)
    row.append(f"{np.mean(base_out['turnover'][BURN:]):.2f}")
    turn_rows.append(row)
table("turnover", ["Rebalance (months)", "0 bp", "10 bp", "20 bp",
                   "Turnover/month"], turn_rows, "rrrrr")
metrics["turnover_monthly_10bp"] = float(turn_rows[0][2])

# --------------------------------------------------------------------------- #
# C26-HOLD-01: holding horizon and long-only comparison
# --------------------------------------------------------------------------- #
hold_rows = []
for h in (1, 3, 6, 12):
    held = hold(cs_book(r_m, 12, 1), h)
    out, st = book(held, r_m)
    hold_rows.append([f"{h}", f"{st['sharpe']:.2f}",
                      f"{np.mean(out['turnover'][BURN:]):.2f}"])
table("holding", ["Holding (months)", "Net Sharpe", "Turnover/month"],
      hold_rows, "rrr")
metrics["hold_12_sharpe"] = float(hold_rows[-1][1])

long_rows = []
w_top = np.where(w_cs > 0, w_cs, 0.0)
w_mkt = np.full((N, MONTHS), 1.0 / N)
for label, w in (("Top-quintile long-only", w_top),
                 ("Equal-weight market", w_mkt),
                 ("Long--short", w_cs)):
    out, st = book(w, r_m)
    long_rows.append([label, f"{100 * st['mean']:.2f}", f"{100 * st['vol']:.2f}",
                      f"{st['sharpe']:.2f}", f"{100 * st['max_drawdown']:.1f}"])
table("longonly", ["Book", "Mean (\\%)", "Vol (\\%)", "Sharpe", "Max DD (\\%)"],
      long_rows, "lrrrr")
beta_rows = []
for label, w in (("Long leg", np.where(w_cs > 0, w_cs, 0.0)),
                 ("Short leg", np.where(w_cs < 0, w_cs, 0.0)),
                 ("Long--short", w_cs)):
    net = portfolio(w, r_m, 0.0)["gross"]
    x = panels["momentum"][1][BURN + 1:]
    y = net[BURN:]
    beta = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
    beta_rows.append([label, f"{beta:+.2f}"])
table("betas", ["Book", "Market beta"], beta_rows, "lr")
metrics["beta_ls"] = float(beta_rows[2][1])

metrics["longonly_sharpe"] = float(long_rows[0][3])

# --------------------------------------------------------------------------- #
# C26-CRASH-01: crash behaviour and mitigation
# --------------------------------------------------------------------------- #
r_c, mkt_c = panels["crash"]
w_c = cs_book(r_c, 12, 1)
variants = {
    "Raw cross-sectional": w_c,
    "Constant-vol scaled": scale_constant_vol(w_c, r_c, target=0.10, lookback=6),
    "Bear-conditioned": bear_scale(w_c, mkt_c, lookback=24, factor=0.5),
}
crash_rows = []
crash_series = {}
for label, w in variants.items():
    out, st = book(w, r_c)
    crash_series[label] = out["net"]
    crash_rows.append([label, f"{100 * crash_window(out['net']):+.2f}",
                       f"{st['sharpe']:.2f}", f"{100 * st['worst']:+.2f}",
                       f"{100 * st['max_drawdown']:.1f}"])
table("crash", ["Book", "Crash window (\\%)", "Full Sharpe",
                "Worst month (\\%)", "Max DD (\\%)"], crash_rows, "lrrrr")
metrics.update({"crash_raw": crash_window(crash_series["Raw cross-sectional"]),
                "crash_scaled": crash_window(crash_series["Constant-vol scaled"]),
                "crash_bear": crash_window(crash_series["Bear-conditioned"])})

# --------------------------------------------------------------------------- #
# C26-RESID-01: residual momentum
# --------------------------------------------------------------------------- #
res_rows = []
res_series = {}
for world in ("momentum", "crash"):
    r_w, mkt_w = panels[world]
    raw = cs_book(r_w, 12, 1)
    res = quantile_weights(residual_scores(r_w, mkt_w, 12, 1, 36), 5)
    out_raw, st_raw = book(raw, r_w)
    out_res, st_res = book(res, r_w)
    if world == "crash":
        res_series["raw"] = out_raw["net"]
        res_series["residual"] = out_res["net"]
    res_rows.append([world.capitalize(), "Raw", f"{st_raw['sharpe']:.2f}",
                     f"{100 * st_raw['skew']:+.2f}"])
    res_rows.append([world.capitalize(), "Residual", f"{st_res['sharpe']:.2f}",
                     f"{100 * st_res['skew']:+.2f}"])
table("residual", ["World", "Book", "Sharpe", "Skew (\\%)"], res_rows, "llrr")
metrics.update({"resid_crash_raw": crash_window(res_series["raw"]),
                "resid_crash_resid": crash_window(res_series["residual"]),
                "resid_momentum_sharpe": float(res_rows[1][2]),
                "raw_momentum_sharpe": float(res_rows[0][2])})

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for world, ax, title in (("momentum", axes[0], "Momentum world"),
                         ("none", axes[1], "No-momentum world")):
    r_w, _ = panels[world]
    out, _ = book(cs_book(r_w, 12, 1), r_w)
    eq = np.cumprod(1.0 + out["net"])
    ax.plot(np.arange(eq.size), eq, color=BLUE, lw=1.2)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("Months")
axes[0].set_ylabel("Growth of one unit")
fig.tight_layout()
plot_save(fig, "equity")

fig, ax = plt.subplots(figsize=(4.6, 2.8))
for label, color in (("Cross-sectional", BLUE), ("Time-series", ORANGE)):
    key = "Cross-sectional" if label == "Cross-sectional" else "Time-series"
    net = series[key]
    eq = np.cumprod(1.0 + net)
    dd = eq / np.maximum.accumulate(eq) - 1.0
    ax.plot(np.arange(dd.size), 100 * dd, lw=1.2, color=color, label=label)
ax.set_xlabel("Months")
ax.set_ylabel("Drawdown (%)")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "drawdown")

fig, ax = plt.subplots(figsize=(4.8, 2.8))
w_m = cs_book(r_m, 12, 1)
for label, ww, color in (("Long leg", np.where(w_m > 0, w_m, 0.0), BLUE),
                         ("Short leg", np.where(w_m < 0, w_m, 0.0), RED),
                         ("Long--short", w_m, "k")):
    net = portfolio(ww, r_m, COST)["net"]
    ax.plot(np.cumprod(1.0 + net), lw=1.2, color=color, label=label.replace("--", "–"))
ax.set_xlabel("Months")
ax.set_ylabel("Growth of one unit")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "legs")

fig, ax = plt.subplots(figsize=(4.6, 2.8))
for label, color in (("Raw cross-sectional", RED),
                     ("Constant-vol scaled", ORANGE),
                     ("Bear-conditioned", BLUE)):
    net = crash_series[label]
    lo, hi = CRASH_START - 13, CRASH_START + BEAR_LEN + REBOUND_LEN + 13
    eq = np.cumprod(1.0 + net[lo:hi])
    ax.plot(np.arange(lo, hi), eq, lw=1.2, color=color, label=label)
ax.axvline(CRASH_START, color="k", lw=0.6, ls="--")
ax.set_xlabel("Months")
ax.set_ylabel("Growth of one unit")
ax.legend(frameon=False, fontsize=6.8)
fig.tight_layout()
plot_save(fig, "crash")

fig, ax = plt.subplots(figsize=(3.8, 2.7))
xs = np.arange(len(LOOKBACKS))
for i, world in enumerate(("momentum", "none")):
    vals = [float(row[i + 1]) for row in lookback_rows]
    ax.plot(xs, vals, "o-", ms=3, lw=1.2,
            color=(BLUE if world == "momentum" else RED),
            label=world)
ax.set_xticks(xs)
ax.set_xticklabels([f"{lb}" for lb in LOOKBACKS])
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("Lookback (months)")
ax.set_ylabel("Net Sharpe ratio")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "lookbacks")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 26,
    "experiments": ["C26-CS-01", "C26-TS-01", "C26-TURN-01", "C26-CRASH-01",
                    "C26-RESID-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch26/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch26/run.py",
                         ROOT / "research/experiments/ch26/protocol.md",
                         ROOT / "evoquant/python/evoquant/strategies/momentum.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
