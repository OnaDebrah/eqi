"""Execute the prespecified Chapter 29 synthetic factor studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch29/run.py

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

from evoquant.strategies.momentum import (portfolio as xs_portfolio,
                                          quantile_weights, summary as xs_summary)
from evoquant.strategies.scoring import (composite, sector_neutral, turnover,
                                         zscore_panel)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

N, MONTHS, BURN = 200, 240, 36
COST = 1e-3
SEEDS = {"premia": 290000, "null": 291000, "decay": 292000}
LAMBDA = dict(value=2.0e-3, profitability=1.5e-3, quality=1.0e-3,
              size=1.0e-3, lowvol=1.5e-3)
SECTORS = 10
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
    sectors = np.repeat(np.arange(SECTORS), N // SECTORS)
    sector_value = rng.normal(0.0, 0.6, SECTORS)[sectors]
    sector_profit = rng.normal(0.0, 0.5, SECTORS)[sectors]
    names = ("value", "profitability", "quality", "size", "lowvol")
    char = {k: np.zeros((N, MONTHS)) for k in names}
    char["value"][:, 0] = sector_value + rng.normal(0, 0.5, N)
    char["profitability"][:, 0] = sector_profit + rng.normal(0, 0.5, N)
    char["quality"][:, 0] = 0.7 * char["profitability"][:, 0] + rng.normal(0, 0.4, N)
    char["size"][:, 0] = rng.normal(0, 1.0, N)
    char["lowvol"][:, 0] = rng.uniform(0.04, 0.07, N)
    # Each characteristic mean-reverts around a firm fixed effect, so the
    # cross-section keeps dispersion instead of collapsing toward zero.
    fixed_effect = {k: char[k][:, 0].copy() for k in names}
    for k in names:
        phi = 0.97 if k == "lowvol" else 0.98
        sd = (0.004 if k == "lowvol" else 0.35) * np.sqrt(1 - phi ** 2)
        level = fixed_effect[k]
        for t in range(1, MONTHS):
            char[k][:, t] = (level + phi * (char[k][:, t - 1] - level)
                             + rng.normal(0, sd, N))
    char["quality"] = 0.7 * char["profitability"] + rng.normal(0, 0.4, (N, MONTHS))
    mkt = rng.normal(0.005, 0.04, MONTHS)
    eps = rng.normal(0, 1, (N, MONTHS))
    lam = {k: (0.0 if world == "null" else LAMBDA[k]) for k in names}
    returns = np.zeros((N, MONTHS))
    scores = factors(char)
    for t in range(1, MONTHS):
        coeff = dict(lam)
        if world == "decay" and t > MONTHS // 2:
            coeff = {k: 0.5 * v for k, v in coeff.items()}
        signal = (coeff["value"] * scores["value"][:, t - 1]
                  + coeff["profitability"] * scores["profitability"][:, t - 1]
                  + coeff["quality"] * scores["quality"][:, t - 1]
                  + coeff["size"] * scores["size"][:, t - 1]
                  + coeff["lowvol"] * scores["lowvol"][:, t - 1])
        returns[:, t] = (beta * mkt[t] + signal
                         + char["lowvol"][:, t - 1] * eps[:, t])
    # Observed characteristics carry measurement noise, so the ranking changes
    # as well as the fundamentals. This is what makes the book a portfolio that
    # turns over rather than a fixed basket held for the sample.
    obs_sd = {"value": 1.0, "profitability": 1.0, "quality": 1.0,
              "size": 1.0, "lowvol": 0.008}
    observed = {k: char[k] + rng.normal(0.0, obs_sd[k], (N, MONTHS))
                for k in names}
    return returns, observed, sectors


def factors(char):
    """Signed, standardised characteristic panels; high means expected winner."""
    return {
        "value": zscore_panel(char["value"]),
        "profitability": zscore_panel(char["profitability"]),
        "quality": zscore_panel(char["quality"]),
        "size": zscore_panel(-char["size"]),
        "lowvol": zscore_panel(-char["lowvol"]),
    }


def book(weights, returns, cost=COST):
    out = xs_portfolio(weights, returns, cost)
    return out, xs_summary(out["net"][BURN:])


def hold(weights, every):
    out = weights.copy()
    for t in range(every, weights.shape[1]):
        if t % every != 0:
            out[:, t] = out[:, t - 1]
    return out


panels = {w: simulate(w, SEEDS[w]) for w in SEEDS}

# --------------------------------------------------------------------------- #
# C29-SINGLE-01: single-characteristic books
# --------------------------------------------------------------------------- #
NAMES = ["value", "profitability", "quality", "size", "lowvol"]
single_rows = []
single_returns = {}
for name in NAMES:
    row = [name.capitalize()]
    for world in ("premia", "null"):
        r, char, _ = panels[world]
        fac = factors(char)
        out, st = book(quantile_weights(fac[name], 5), r)
        row.append(f"{st['sharpe']:.2f}")
        if world == "premia":
            single_returns[name] = out["net"]
    single_rows.append(row)
table("singles", ["Characteristic", "Premia world", "Null world"],
      single_rows, "lrr")
metrics.update({"single_value": float(single_rows[0][1]),
                "single_size": float(single_rows[3][1]),
                "single_lowvol": float(single_rows[4][1])})

# --------------------------------------------------------------------------- #
# C29-COMPOSITE-01: composite versus singles
# --------------------------------------------------------------------------- #
r_m, char_m, _ = panels["premia"]
fac_m = factors(char_m)
comp = composite([fac_m[k] for k in NAMES])
out_comp, st_comp = book(quantile_weights(comp, 5), r_m)
single_returns["composite"] = out_comp["net"]
comp_rows = [["Composite"] + [f"{st_comp[k]:.2f}" for k in
                              ("sharpe", "vol", "skew", "max_drawdown")]]
for name in NAMES:
    st = xs_summary(single_returns[name][BURN:])
    comp_rows.append([name.capitalize(),
                      f"{st['sharpe']:.2f}", f"{st['vol']:.2f}",
                      f"{st['skew']:+.2f}", f"{st['max_drawdown']:.2f}"])
table("composite", ["Book", "Sharpe", "Vol", "Skew", "Max DD"], comp_rows,
      "lrrrr")
metrics.update({"composite_sharpe": float(st_comp["sharpe"]),
                "composite_mdd": float(st_comp["max_drawdown"])})

corr = np.corrcoef(np.vstack([single_returns[k] for k in NAMES]))
corr_rows = []
for i, name in enumerate(NAMES):
    corr_rows.append([name.capitalize()] + [f"{corr[i, j]:.2f}"
                                           for j in range(len(NAMES))])
table("corr", ["Factor"] + [n.capitalize()[:4] for n in NAMES], corr_rows,
      "lrrrrr")

# --------------------------------------------------------------------------- #
# C29-SECTOR-01: raw versus sector-neutral composite
# --------------------------------------------------------------------------- #
_, _, sectors_m = panels["premia"]


def sector_share(weights, sectors):
    shares = []
    for t in range(weights.shape[1]):
        gross = np.sum(np.abs(weights[:, t]))
        if gross <= 0:
            continue
        by_sector = np.array([np.sum(np.abs(weights[sectors == s, t]))
                              for s in range(SECTORS)])
        shares.append(float(by_sector.max() / gross))
    return float(np.mean(shares))


raw_w = quantile_weights(comp, 5)
neutral_w = quantile_weights(sector_neutral(comp, sectors_m), 5)
sector_rows = []
for label, w in (("Raw composite", raw_w), ("Sector-neutral", neutral_w)):
    out, st = book(w, r_m)
    sector_rows.append([label, f"{st['sharpe']:.2f}",
                        f"{100 * sector_share(w, sectors_m):.1f}",
                        f"{turnover(w):.3f}"])
table("sector", ["Construction", "Sharpe", "Largest sector (\\% of gross)",
                 "Turnover"], sector_rows, "lrrr")
metrics.update({"sector_raw_sharpe": float(sector_rows[0][1]),
                "sector_neutral_sharpe": float(sector_rows[1][1]),
                "sector_raw_share": float(sector_rows[0][2])})

# --------------------------------------------------------------------------- #
# C29-TURN-01: rebalancing and costs
# --------------------------------------------------------------------------- #
turn_rows = []
for every in (1, 3, 6):
    held = hold(raw_w, every)
    row = [f"{every}"]
    for cost in (0.0, 1e-3, 2e-3):
        _, st = book(held, r_m, cost)
        row.append(f"{st['sharpe']:.2f}")
    row.append(f"{turnover(held):.3f}")
    turn_rows.append(row)
table("turnover", ["Rebalance (months)", "0 bp", "10 bp", "20 bp", "Turnover"],
      turn_rows, "rrrrr")
metrics["turnover_monthly"] = float(turn_rows[0][-1])

# --------------------------------------------------------------------------- #
# C29-REGIME-01: premia, null and decay
# --------------------------------------------------------------------------- #
regime_rows = []
for world in ("premia", "null", "decay"):
    r, char, _ = panels[world]
    fac = factors(char)
    comp_w = composite([fac[k] for k in NAMES])
    out, st = book(quantile_weights(comp_w, 5), r)
    half = (MONTHS - BURN) // 2
    first = xs_summary(out["net"][BURN:BURN + half])["sharpe"]
    second = xs_summary(out["net"][BURN + half:])["sharpe"]
    regime_rows.append([world.capitalize(), f"{st['sharpe']:.2f}",
                        f"{first:.2f}", f"{second:.2f}",
                        f"{st['max_drawdown']:.2f}"])
table("regime", ["World", "Full Sharpe", "First half", "Second half", "Max DD"],
      regime_rows, "lrrrr")
metrics.update({"regime_premia": float(regime_rows[0][1]),
                "regime_decay_second": float(regime_rows[2][3])})

# --------------------------------------------------------------------------- #
# C29-LONG-01: long-only, market and long-short; gross and net
# --------------------------------------------------------------------------- #
r_m, char_m, _ = panels["premia"]
fac_m = factors(char_m)
comp_m = composite([fac_m[k] for k in NAMES])
w_ls = quantile_weights(comp_m, 5)
w_long = np.where(w_ls > 0, w_ls, 0.0)
w_long = w_long / np.maximum(w_long.sum(axis=0, keepdims=True), 1e-12)
w_mkt = np.full((N, MONTHS), 1.0 / N)
long_rows = []
for label, w in (("Top-quintile long-only", w_long),
                 ("Equal-weight market", w_mkt),
                 ("Long--short composite", w_ls)):
    out, st = book(w, r_m)
    long_rows.append([label, f"{100 * st['mean']:.2f}", f"{100 * st['vol']:.2f}",
                      f"{st['sharpe']:.2f}", f"{100 * st['max_drawdown']:.1f}"])
table("longonly", ["Book", "Mean (\\%)", "Vol (\\%)", "Sharpe", "Max DD (\\%)"],
      long_rows, "lrrrr")
metrics["longonly_sharpe"] = float(long_rows[0][3])

gross_rows = []
for name in NAMES + ["composite"]:
    score = comp_m if name == "composite" else fac_m[name]
    w = quantile_weights(score, 5)
    _, st0 = book(w, r_m, 0.0)
    _, st1 = book(w, r_m, 1e-3)
    gross_rows.append([name.capitalize(), f"{st0['sharpe']:.2f}",
                       f"{st1['sharpe']:.2f}"])
table("grossnet", ["Book", "Gross Sharpe", "Net Sharpe"], gross_rows, "lrr")
metrics["gross_composite"] = float(gross_rows[-1][1])
metrics["net_composite"] = float(gross_rows[-1][2])

# --------------------------------------------------------------------------- #
# C29-WEIGHT-01: composite weighting schemes
# --------------------------------------------------------------------------- #
vols = {k: float(np.std(single_returns[k][BURN:], ddof=1)) for k in NAMES}
inv = {k: (1.0 / vols[k]) / sum(1.0 / v for v in vols.values()) for k in NAMES}
eq_w = {k: 1.0 / len(NAMES) for k in NAMES}
weight_rows = []
for label, weights in (("Equal", eq_w), ("Inverse volatility", inv)):
    comp_alt = sum(weights[k] * fac_m[k] for k in NAMES)
    _, st = book(quantile_weights(comp_alt, 5), r_m)
    weight_rows.append([label, f"{st['sharpe']:.2f}",
                        f"{100 * st['mean']:.2f}", f"{100 * st['vol']:.2f}"])
best = max(NAMES, key=lambda k: xs_summary(single_returns[k][BURN:])["sharpe"])
st_best = xs_summary(single_returns[best][BURN:])
weight_rows.append([f"Best single ({best})", f"{st_best['sharpe']:.2f}",
                    f"{100 * st_best['mean']:.2f}", f"{100 * st_best['vol']:.2f}"])
table("weights", ["Scheme", "Sharpe", "Mean (\\%)", "Vol (\\%)"], weight_rows, "lrrr")
metrics["weights_invvol"] = float(weight_rows[1][1])

# --------------------------------------------------------------------------- #
# C29-TILT-01: market exposure of the long-only and long-short books
# --------------------------------------------------------------------------- #
def ols(y, x):
    y = np.asarray(y); x = np.asarray(x)
    beta = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
    alpha = float(np.mean(y) - beta * np.mean(x))
    r2 = float(np.corrcoef(y, x)[0, 1] ** 2)
    return beta, 12 * alpha, r2


mkt_m = np.mean(r_m, axis=0)  # equal-weight market return
tilt_rows = []
for label, w in (("Long-only", w_long), ("Long--short", w_ls)):
    out, _ = book(w, r_m)
    y = out["net"][BURN:]
    x = mkt_m[BURN + 1:]
    beta, alpha, r2 = ols(y, x)
    tilt_rows.append([label, f"{beta:.2f}", f"{100 * alpha:.2f}", f"{r2:.2f}"])
table("tilt", ["Book", "Market beta", "Alpha (\\% per year)", "R-squared"],
      tilt_rows, "lrrr")
metrics["longonly_beta"] = float(tilt_rows[0][1])
metrics["ls_beta"] = float(tilt_rows[1][1])

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for world, ax, title in (("premia", axes[0], "Premia world"),
                         ("null", axes[1], "Null world")):
    r, char, _ = panels[world]
    fac = factors(char)
    comp_w = composite([fac[k] for k in NAMES])
    out, _ = book(quantile_weights(comp_w, 5), r)
    ax.plot(np.cumprod(1.0 + out["net"]), lw=1.2, color=BLUE, label="Composite")
    for name in ("value", "size"):
        out_s, _ = book(quantile_weights(fac[name], 5), r)
        ax.plot(np.cumprod(1.0 + out_s["net"]), lw=0.9,
                color=(ORANGE if name == "value" else GREEN),
                label=name.capitalize())
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("Months")
axes[0].set_ylabel("Growth of one unit")
axes[0].legend(frameon=False, fontsize=6.5)
fig.tight_layout()
plot_save(fig, "equity")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(NAMES)))
ax.set_yticks(range(len(NAMES)))
ax.set_xticklabels([n[:4] for n in NAMES], fontsize=7)
ax.set_yticklabels([n[:4] for n in NAMES], fontsize=7)
for i in range(len(NAMES)):
    for j in range(len(NAMES)):
        ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=6)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
plot_save(fig, "correlation")

fig, ax = plt.subplots(figsize=(3.8, 2.7))
labels = ["Raw", "Sector-neutral"]
sharpe_vals = [float(sector_rows[0][1]), float(sector_rows[1][1])]
share_vals = [float(sector_rows[0][2]) / 100.0, float(sector_rows[1][2]) / 100.0]
x = np.arange(2)
ax.bar(x - 0.18, sharpe_vals, width=0.34, color=BLUE, label="Sharpe")
ax.bar(x + 0.18, share_vals, width=0.34, color=ORANGE,
       label="Largest sector share")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7)
ax.legend(frameon=False, fontsize=6.5)
fig.tight_layout()
plot_save(fig, "sector")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
labels = [r[0] for r in gross_rows]
gross = [float(r[1]) for r in gross_rows]
net = [float(r[2]) for r in gross_rows]
x = np.arange(len(labels))
ax.bar(x - 0.18, gross, width=0.34, color=BLUE, label="Gross")
ax.bar(x + 0.18, net, width=0.34, color=ORANGE, label="Net")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=6.5, rotation=30, ha="right")
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("Sharpe ratio")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "grossnet")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 29,
    "experiments": ["C29-SINGLE-01", "C29-COMPOSITE-01", "C29-SECTOR-01",
                    "C29-TURN-01", "C29-REGIME-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch29/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch29/run.py",
                         ROOT / "research/experiments/ch29/protocol.md",
                         ROOT / "evoquant/python/evoquant/strategies/scoring.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
