"""Execute the prespecified Chapter 27 synthetic mean-reversion studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch27/run.py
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

from evoquant.strategies.momentum import (portfolio as xs_portfolio,
                                          quantile_weights, summary as xs_summary,
                                          xs_scores)
from evoquant.strategies.reversion import (ar1_fit, backtest_spread,
                                           cusum_detect, reversal_scores,
                                           rolling_z, simulate_ou,
                                           zscore_positions)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

THETA, MU0, SIGMA = 2.0, 0.0, 0.4
DT = 1.0 / 252.0
DAYS, REPS = 2520, 100
COST = 1e-4
LOOKBACKS = (60, 120, 252)
ENTRIES = (1.5, 2.0, 2.5)
EXIT, MAX_HOLD = 0.5, 126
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


def sharpe(pnl, ann=252):
    p = np.asarray(pnl, dtype=float)
    sd = float(np.std(p, ddof=1))
    return float(np.mean(p) / sd * np.sqrt(ann)) if sd > 0 else 0.0


# --------------------------------------------------------------------------- #
# C27-OU-01: calibration of the OU process
# --------------------------------------------------------------------------- #
fits = []
failures = 0
for rep in range(REPS):
    x = simulate_ou(DAYS, THETA, MU0, SIGMA, x0=0.0, seed=270000 + rep)
    try:
        fits.append(ar1_fit(x))
    except ValueError:
        failures += 1
fit_rows = []
for label, key, true in (("$\\theta$", "theta", THETA),
                         ("half-life", "half_life", np.log(2) / THETA),
                         ("$\\mu$", "mu", MU0),
                         ("$\\sigma$", "sigma", SIGMA)):
    values = np.array([f[key] for f in fits])
    fit_rows.append([label, f"{true:.4f}", f"{values.mean():.4f}",
                     f"{values.mean() - true:+.4f}", f"{values.std(ddof=1):.4f}"])
table("ou_fit", ["Parameter", "True", "Mean", "Bias", "SD"], fit_rows, "lrrrr")
metrics.update({"ou_failures": failures,
                "ou_theta_mean": float(np.mean([f["theta"] for f in fits])),
                "ou_hl_mean": float(np.mean([f["half_life"] for f in fits])),
                "ou_hl_sd": float(np.std([f["half_life"] for f in fits], ddof=1))})

# --------------------------------------------------------------------------- #
# C27-DIAG-01: variance ratios, OU versus random walk
# --------------------------------------------------------------------------- #
def variance_ratio(x, k):
    d = np.diff(x)
    v1 = float(np.var(d, ddof=1))
    sums = np.convolve(d, np.ones(k), mode="valid")
    vk = float(np.var(sums, ddof=1))
    return vk / (k * v1) if v1 > 0 else float("nan")


diag_rows = []
for k in (5, 10, 20):
    ou_vals, rw_vals = [], []
    for rep in range(60):
        x_ou = simulate_ou(DAYS, THETA, MU0, SIGMA, x0=0.0, seed=275000 + rep)
        x_rw = simulate_ou(DAYS, 1e-12, MU0, SIGMA, x0=0.0, seed=275000 + rep)
        ou_vals.append(variance_ratio(x_ou, k))
        rw_vals.append(variance_ratio(x_rw, k))
    diag_rows.append([f"{k}", f"{np.mean(ou_vals):.2f}", f"{np.mean(rw_vals):.2f}",
                      f"{np.std(ou_vals, ddof=1):.2f}"])
table("diag", ["Horizon $k$", "OU mean VR", "Random walk mean VR", "OU SD"],
      diag_rows, "rrrr")
metrics["vr_ou_k10"] = diag_rows[1][1]

# --------------------------------------------------------------------------- #
# C27-Z-01: z-score grid
# --------------------------------------------------------------------------- #
grid = {}
for lb in LOOKBACKS:
    for entry in ENTRIES:
        srs = []
        for rep in range(REPS):
            x = simulate_ou(DAYS, THETA, MU0, SIGMA, x0=0.0, seed=270000 + rep)
            z = rolling_z(x, lb)
            pos = zscore_positions(z, entry, EXIT, MAX_HOLD)
            out = backtest_spread(x, pos, COST)
            srs.append(sharpe(out["net"]))
        grid[(lb, entry)] = np.array(srs)
z_rows = []
for lb in LOOKBACKS:
    z_rows.append([f"{lb}"] + [f"{grid[(lb, e)].mean():.2f}" for e in ENTRIES])
table("zgrid", ["Lookback (days)", "Entry 1.5", "Entry 2.0", "Entry 2.5"],
      z_rows, "rrrr")
best = max(grid, key=lambda k: grid[k].mean())
metrics.update({"z_best_lookback": best[0], "z_best_entry": best[1],
                "z_best_sharpe": float(grid[best].mean()),
                "z_best_frac_positive": float(np.mean(grid[best] > 0))})

# One illustrative path and the best grid cell.
x_show = simulate_ou(DAYS, THETA, MU0, SIGMA, x0=0.0, seed=270000)
z_show = rolling_z(x_show, best[0])
pos_show = zscore_positions(z_show, best[1], EXIT, MAX_HOLD)
out_show = backtest_spread(x_show, pos_show, COST)

# --------------------------------------------------------------------------- #
# C27-EXIT-01: exit threshold and holding cap
# --------------------------------------------------------------------------- #
exit_rows = []
for exit_level in (0.25, 0.5, 1.0):
    for cap in (63, 126, 252):
        srs = []
        for rep in range(REPS):
            x = simulate_ou(DAYS, THETA, MU0, SIGMA, x0=0.0, seed=270000 + rep)
            z = rolling_z(x, 252)
            pos = zscore_positions(z, 1.5, exit_level, cap)
            out = backtest_spread(x, pos, COST)
            srs.append(sharpe(out["net"]))
        exit_rows.append([f"{exit_level:.2f}", f"{cap}",
                          f"{np.mean(srs):.2f}", f"{np.mean(np.array(srs) > 0):.2f}"])
table("exit_grid", ["Exit threshold", "Holding cap (days)", "Mean Sharpe",
                    "Fraction positive"], exit_rows, "rrrr")
metrics["exit_best"] = max(exit_rows, key=lambda r: float(r[2]))[2]

# --------------------------------------------------------------------------- #
# C27-COST-01: cost sensitivity of the z-score rule
# --------------------------------------------------------------------------- #
cost_rows = []
for cost in (0.0, 1e-4, 5e-4, 1e-3):
    srs = []
    for rep in range(REPS):
        x = simulate_ou(DAYS, THETA, MU0, SIGMA, x0=0.0, seed=270000 + rep)
        z = rolling_z(x, 252)
        pos = zscore_positions(z, 1.5, EXIT, MAX_HOLD)
        srs.append(sharpe(backtest_spread(x, pos, cost)["net"]))
    cost_rows.append([f"{1e4 * cost:.0f}", f"{np.mean(srs):.2f}",
                      f"{np.mean(np.array(srs) > 0):.2f}"])
table("costs", ["Cost (bp)", "Mean Sharpe", "Fraction positive"], cost_rows, "rrr")
metrics["cost_0_sharpe"] = float(cost_rows[0][1])
metrics["cost_10_sharpe"] = float(cost_rows[-1][1])

# --------------------------------------------------------------------------- #
# C27-BREAK-01: structural break and adaptation
# --------------------------------------------------------------------------- #
BREAK_REPS, BREAK_LEN = 100, 1000
static_rows = {"pnl": [], "crisis": [], "dd": []}
aware_rows = {"pnl": [], "crisis": [], "dd": []}
example = None
for rep in range(BREAK_REPS):
    seed = 271000 + rep
    rng = np.random.default_rng(seed)
    z_shock = rng.standard_normal(2 * BREAK_LEN)
    decay = np.exp(-THETA * DT)
    sd = SIGMA * np.sqrt((1.0 - decay ** 2) / (2.0 * THETA))
    x = np.empty(2 * BREAK_LEN)
    x[0] = 0.0
    for t in range(2 * BREAK_LEN - 1):
        # A gradual, persistent shift: the mean ramps from 0 to 0.75 over 250
        # days starting at the break, then stays. A level jump that later
        # reverts would let the static rule recover and would not expose the
        # failure mode the study is designed to test.
        if t < BREAK_LEN:
            mu_t = 0.0
        else:
            mu_t = 0.75 * min((t - BREAK_LEN) / 250.0, 1.0)
        x[t + 1] = mu_t + (x[t] - mu_t) * decay + sd * z_shock[t]
    # Static rule: z-score against the pre-break long-run mean and volatility,
    # which is the practical error the break study is designed to expose.
    z_fixed = (x - MU0) / (SIGMA / np.sqrt(2.0 * THETA))
    pos_static = zscore_positions(z_fixed, 2.0, EXIT, MAX_HOLD)
    z = rolling_z(x, 120)
    out_static = backtest_spread(x, pos_static, COST)
    # Adaptive rule: the same thresholds applied to a rolling z-score, which
    # recalibrates the mean and volatility as the break persists. The CUSUM
    # diagnostic is reported separately; it is not used to trade here.
    pos_aware = zscore_positions(z, 2.0, EXIT, MAX_HOLD)
    out_aware = backtest_spread(x, pos_aware, COST)
    for store, out in ((static_rows, out_static), (aware_rows, out_aware)):
        net = out["net"]
        store["pnl"].append(float(np.sum(net)))
        store["crisis"].append(float(np.sum(net[1000:1300])))
        curve = np.cumsum(net)
        store["dd"].append(float(np.min(curve - np.maximum.accumulate(curve))))
    if rep == 0:
        example = dict(x=x, static=out_static["net"], aware=out_aware["net"])

break_rows = []
for label, store in (("Static (pre-break calibration)", static_rows),
                      ("Rolling recalibration", aware_rows)):
    break_rows.append([label, f"{np.mean(store['pnl']):+.3f}",
                       f"{np.mean(store['crisis']):+.3f}",
                       f"{np.mean(store['dd']):+.3f}"])
table("break", ["Rule", "Total P\\&L", "Break-window P\\&L", "Max drawdown"],
      break_rows, "lrrr")
metrics.update({"break_static_pnl": float(np.mean(static_rows["pnl"])),
                "break_aware_pnl": float(np.mean(aware_rows["pnl"])),
                "break_static_window": float(np.mean(static_rows["crisis"])),
                "break_aware_window": float(np.mean(aware_rows["crisis"]))})

# --------------------------------------------------------------------------- #
# C27-XS-01: cross-sectional reversal versus momentum
# --------------------------------------------------------------------------- #
N, MONTHS = 30, 240


def monthly_panel(phi, seed):
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.7, 1.3, N)
    sig = rng.uniform(0.04, 0.07, N)
    mkt = rng.normal(0.005, 0.04, MONTHS)
    u = np.zeros((N, MONTHS))
    innovation = 0.05 * np.sqrt(1.0 - phi ** 2) if abs(phi) < 1 else 0.02
    for t in range(1, MONTHS):
        u[:, t] = phi * u[:, t - 1] + rng.normal(0.0, innovation, N)
    eps = rng.normal(0.0, 1.0, (N, MONTHS))
    return beta[:, None] * mkt[None, :] + u + sig[:, None] * eps


xs_rows = []
xs_series = {}
for world, phi, seed in (("Transitory", -0.25, 272000),
                         ("Persistent", 0.89, 273000)):
    r = monthly_panel(phi, seed)
    rev = quantile_weights(reversal_scores(r, 1), 5)
    mom = quantile_weights(xs_scores(r, 12, 1), 5)
    for label, w in (("Reversal", rev), ("Momentum", mom)):
        out = xs_portfolio(w, r, 1e-3)
        st = xs_summary(out["net"][36:])
        xs_rows.append([world, label, f"{st['sharpe']:.2f}",
                        f"{st['skew']:+.2f}"])
        xs_series[(world, label)] = out["net"]
table("xs", ["World", "Book", "Net Sharpe", "Skew"], xs_rows, "llrr")
metrics.update({"xs_rev_transitory": float(xs_rows[0][2]),
                "xs_rev_persistent": float(xs_rows[2][2]),
                "xs_mom_transitory": float(xs_rows[1][2]),
                "xs_mom_persistent": float(xs_rows[3][2])})

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
axes[0].plot(x_show, lw=0.8, color=GREY)
axes[0].set_title("Spread path", fontsize=8)
axes[0].set_xlabel("Days")
axes[0].set_ylabel("Level")
axes[1].plot(np.cumprod(1.0 + out_show["net"]), lw=1.2, color=BLUE)
axes[1].set_title("Net value of the z-score rule", fontsize=8)
axes[1].set_xlabel("Days")
fig.tight_layout()
plot_save(fig, "zscore")

fig, ax = plt.subplots(figsize=(4.8, 2.8))
ax.plot(example["x"], lw=0.9, color=GREY, alpha=0.7, label="Spread")
ax.axvline(1000, color="k", lw=0.6, ls="--")
ax2 = ax.twinx()
ax2.plot(np.cumsum(example["static"]), lw=1.2, color=RED, label="Static")
ax2.plot(np.cumsum(example["aware"]), lw=1.2, color=BLUE, label="Break-aware")
ax2.set_ylabel("Cumulative P&L")
ax.set_xlabel("Days")
ax.set_ylabel("Spread level")
ax2.legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout()
plot_save(fig, "break")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
labels = [f"{w}\n{b}" for w, b in ((r[0], r[1]) for r in xs_rows)]
values = [float(r[2]) for r in xs_rows]
colors = [BLUE, ORANGE, BLUE, ORANGE]
ax.bar(range(len(values)), values, color=colors, width=0.6)
ax.set_xticks(range(len(values)))
ax.set_xticklabels(labels, fontsize=6.5)
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("Net Sharpe ratio")
fig.tight_layout()
plot_save(fig, "xs")

fig, ax = plt.subplots(figsize=(3.8, 2.7))
for lb in LOOKBACKS:
    ax.plot(ENTRIES, [grid[(lb, e)].mean() for e in ENTRIES], "o-", ms=3,
            lw=1.2, label=f"$L={lb}$")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("Entry threshold")
ax.set_ylabel("Mean net Sharpe")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "zgrid")

fig, ax = plt.subplots(figsize=(3.8, 2.7))
ax.hist([f["half_life"] for f in fits], bins=24, color=BLUE, alpha=0.7)
ax.axvline(np.log(2) / THETA, color=RED, lw=1.2, ls="--", label="True")
ax.set_xlabel("Estimated half-life (years)")
ax.set_ylabel("Paths")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "halflife")

fig, ax = plt.subplots(figsize=(4.4, 2.8))
for rep in range(8):
    x = simulate_ou(DAYS, THETA, MU0, SIGMA, x0=0.0, seed=276000 + rep)
    ax.plot(x, lw=0.7, alpha=0.8)
ax.axhline(0.0, color="k", lw=0.6)
ax.set_xlabel("Days")
ax.set_ylabel("Spread level")
fig.tight_layout()
plot_save(fig, "paths")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 27,
    "experiments": ["C27-OU-01", "C27-Z-01", "C27-BREAK-01", "C27-XS-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch27/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch27/run.py",
                         ROOT / "research/experiments/ch27/protocol.md",
                         ROOT / "evoquant/python/evoquant/strategies/reversion.py",
                         ROOT / "evoquant/python/evoquant/strategies/momentum.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
