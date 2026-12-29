"""Execute the prespecified Chapter 31 risk-parity studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch31/run.py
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

from evoquant.strategies.risk_parity import (component_risk, cov_ewma,
                                             cov_sample, effective_n,
                                             erc_weights, inverse_vol,
                                             marginal_risk, max_sharpe,
                                             min_variance, risk_contributions,
                                             scale_to_vol, turnover)

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

N, MONTHS, CALM, STRESS_END = 8, 360, 240, 300
COST = 1e-3
SEED = 310000
BLOCKS = ["Equity"] * 3 + ["Bond"] * 2 + ["Commodity"] * 3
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


def simulate(seed=SEED):
    rng = np.random.default_rng(seed)
    fvol = np.array([0.045, 0.016, 0.040])
    corr = np.array([[1.0, -0.10, 0.30],
                     [-0.10, 1.0, 0.05],
                     [0.30, 0.05, 1.0]])
    chol = np.linalg.cholesky(corr)
    load = np.array([[1.0, 0.05, 0.10], [0.95, 0.0, 0.15], [1.1, 0.0, 0.05],
                     [0.10, 1.0, 0.0], [0.15, 0.9, 0.0],
                     [0.10, 0.0, 1.0], [0.05, 0.0, 1.1], [0.15, 0.0, 0.9]])
    idio = np.array([0.025, 0.028, 0.022, 0.012, 0.010, 0.026, 0.030, 0.024])
    mu = np.array([0.0055] * 3 + [0.0035] * 2 + [0.0030] * 3)
    eps = rng.standard_normal((MONTHS, 3))
    factors = (eps @ chol.T) * fvol
    shocks = rng.standard_normal((MONTHS, N)) * idio
    returns = factors @ load.T + shocks + mu
    stress = slice(CALM, STRESS_END)
    returns[stress, :3] *= 2.0
    common = returns[stress, :3].mean(axis=1, keepdims=True)
    returns[stress, :3] = 0.5 * returns[stress, :3] + 0.5 * common
    returns[stress, 3:] += 0.15 * common
    return returns


def stats(returns):
    r = np.asarray(returns)
    sd = float(np.std(r, ddof=1))
    return {"mean": float(np.mean(r)), "vol": sd,
            "sharpe": float(np.mean(r) / sd * np.sqrt(12)) if sd > 0 else 0.0,
            "maxdd": float(np.min(np.cumprod(1 + r) /
                                  np.maximum.accumulate(np.cumprod(1 + r)) - 1))}


def path_returns(w, returns, cost=COST):
    return w @ returns.T - cost * np.sum(np.abs(w))


R = simulate()
S = cov_sample(R[:CALM])
mu = R[:CALM].mean(axis=0)
w_ew = np.full(N, 1.0 / N)
w_iv = inverse_vol(S)
w_erc = erc_weights(S)
w_mv = min_variance(S)
w_ms = max_sharpe(S, mu)

# --------------------------------------------------------------------------- #
# C31-DECOMP-01: 60/40 risk decomposition
# --------------------------------------------------------------------------- #
w_6040 = np.array([0.20] * 3 + [0.20] * 2 + [0.0] * 3)
dec_rows = []
for block in ("Equity", "Bond", "Commodity"):
    idx = [i for i, b in enumerate(BLOCKS) if b == block]
    wb = float(w_6040[idx].sum())
    mb = float(component_risk(w_6040, S)[idx].sum())
    dec_rows.append([block, f"{100 * wb:.1f}", f"{mb:.4f}",
                     f"{100 * mb / np.sqrt(w_6040 @ S @ w_6040):.1f}"])
table("decomp", ["Block", "Weight (\\%)", "Component risk", "Share of risk (\\%)"],
      dec_rows, "lrrr")
metrics["decomp_bond_risk_share"] = float(dec_rows[1][3])
metrics["decomp_equity_risk_share"] = float(dec_rows[0][3])

# --------------------------------------------------------------------------- #
# C31-WEIGHTS-01: portfolio comparison
# --------------------------------------------------------------------------- #
def block_weight(w, block):
    idx = [i for i, b in enumerate(BLOCKS) if b == block]
    return 100 * float(np.sum(w[idx]))


weight_rows = []
for label, w in (("Equal weight", w_ew), ("Inverse volatility", w_iv),
                 ("ERC", w_erc), ("Minimum variance", w_mv),
                 ("Maximum Sharpe", w_ms)):
    ex_ante = float(np.sqrt(w @ S @ w))
    stress = path_returns(w, R[CALM:STRESS_END])
    full = path_returns(w, R)
    st = stats(stress)
    weight_rows.append([label,
                        f"{block_weight(w, 'Equity'):.0f}/{block_weight(w, 'Bond'):.0f}/{block_weight(w, 'Commodity'):.0f}",
                        f"{100 * ex_ante:.2f}", f"{100 * st['mean']:.2f}",
                        f"{100 * st['vol']:.2f}", f"{st['maxdd']:.2f}",
                        f"{effective_n(w):.2f}"])
table("weights", ["Portfolio", r"\shortstack{E/B/C\\(\%)}",
                  r"\shortstack{Ex-ante\\vol (\%)}",
                  r"\shortstack{Stress\\mean (\%)}",
                  r"\shortstack{Stress\\vol (\%)}",
                  r"\shortstack{Stress\\max DD}",
                  r"\shortstack{Effective\\N}"], weight_rows, "lrrrrrr")
metrics.update({"erc_stress_sharpe": float(stats(path_returns(w_erc, R[CALM:STRESS_END]))["sharpe"]),
                "ew_stress_sharpe": float(stats(path_returns(w_ew, R[CALM:STRESS_END]))["sharpe"]),
                "erc_eff_n": float(effective_n(w_erc)),
                "mv_eff_n": float(effective_n(w_mv))})

# --------------------------------------------------------------------------- #
# C31-BUDGET-01: risk budgets
# --------------------------------------------------------------------------- #
budgets = np.array([0.5, 0.5, 0.5, 0.3, 0.3, 0.2, 0.2, 0.2])
budgets = budgets / budgets.sum()
w_bud = erc_weights(S, budgets)
rc_bud = risk_contributions(w_bud, S)
budget_rows = []
for block in ("Equity", "Bond", "Commodity"):
    idx = [i for i, b in enumerate(BLOCKS) if b == block]
    budget_rows.append([block,
                        f"{100 * float(np.sum(budgets[idx])):.0f}",
                        f"{100 * float(rc_bud[idx].sum()):.1f}",
                        f"{block_weight(w_bud, block):.0f}"])
table("budget", ["Block", "Target risk (\\%)", "Realized risk (\\%)",
                 "Weight (\\%)"], budget_rows, "lrrr")
metrics["budget_equity_realised"] = float(budget_rows[0][2])

# --------------------------------------------------------------------------- #
# C31-LEVER-01: leverage and volatility targets
# --------------------------------------------------------------------------- #
lev_rows = []
for target_annual in (0.08, 0.10, 0.12):
    target = target_annual / np.sqrt(12.0)
    w_lev, leverage = scale_to_vol(w_erc, S, target)
    stress = path_returns(w_lev, R[CALM:STRESS_END], cost=COST * leverage)
    stress = stress - (0.02 / 12.0) * max(leverage - 1.0, 0.0)
    st = stats(stress)
    lev_rows.append([f"{100 * target_annual:.0f}", f"{leverage:.2f}",
                     f"{100 * st['mean']:.2f}", f"{100 * st['vol']:.2f}",
                     f"{st['maxdd']:.2f}"])
table("leverage", ["Target vol (\\%)", "Leverage", "Stress mean (\\%)",
                   "Stress vol (\\%)", "Stress max DD"], lev_rows, "rrrrr")
metrics["leverage_10"] = float(lev_rows[1][1])

# --------------------------------------------------------------------------- #
# C31-EST-01: covariance estimator and conditioning
# --------------------------------------------------------------------------- #
from evoquant.strategies.risk_parity import cov_shrink
from evoquant.provenance import git

est_rows = []
for label, cov_est in (("Sample", S), ("EWMA (24m)", cov_ewma(R[:CALM], halflife=24)),
                       ("Shrinkage (0.5)", cov_shrink(R[:CALM], 0.5))):
    w = erc_weights(cov_est)
    ex_ante = float(np.sqrt(w @ cov_est @ w))
    stress = path_returns(w, R[CALM:STRESS_END])
    st = stats(stress)
    est_rows.append([label, f"{np.linalg.cond(cov_est):.1f}",
                     f"{100 * ex_ante:.2f}", f"{100 * st['mean']:.2f}",
                     f"{st['maxdd']:.2f}"])
table("estimators", ["Estimator", "Condition number", "Ex-ante vol (\\%)",
                     "Stress mean (\\%)", "Stress max DD"], est_rows, "lrrrr")
metrics["cond_sample"] = float(est_rows[0][1])

# --------------------------------------------------------------------------- #
# C31-UTIL-01: certainty equivalent at a stated risk aversion
# --------------------------------------------------------------------------- #
GAMMA = 5.0
util_rows = []
for label, w in (("Equal weight", w_ew), ("ERC", w_erc),
                 ("Minimum variance", w_mv), ("Maximum Sharpe", w_ms)):
    ce = float(w @ mu - 0.5 * GAMMA * (w @ S @ w))
    stress = path_returns(w, R[CALM:STRESS_END])
    st = stats(stress)
    util_rows.append([label, f"{100 * 12 * ce:.2f}", f"{st['sharpe']:.2f}",
                      f"{st['maxdd']:.2f}"])
table("utility", ["Portfolio", "CE (\\% per year)", "Stress Sharpe",
                  "Stress max DD"], util_rows, "lrrr")
metrics["ce_erc"] = float(util_rows[1][1])

# --------------------------------------------------------------------------- #
# C31-FACTOR-01: factor versus idiosyncratic risk
# --------------------------------------------------------------------------- #
block_returns = np.column_stack([R[:, :3].mean(axis=1), R[:, 3:5].mean(axis=1),
                                 R[:, 5:].mean(axis=1)])
F = cov_sample(block_returns[:CALM])
B = np.zeros((N, 3))
for block, idx in enumerate(([0, 1, 2], [3, 4], [5, 6, 7])):
    B[idx, block] = 1.0
exposure = B.T @ w_erc
systematic = float(np.sqrt(exposure @ F @ exposure))
total = float(np.sqrt(w_erc @ S @ w_erc))
factor_contrib = exposure * (F @ exposure) / total
factor_rows = []
for block, name in enumerate(("Equity", "Bond", "Commodity")):
    factor_rows.append([name, f"{exposure[block]:.2f}",
                        f"{100 * factor_contrib[block] / total:.1f}"])
factor_rows.append(["Idiosyncratic", "--",
                    f"{100 * max(0.0, 1 - systematic ** 2 / total ** 2):.1f}"])
table("factor", ["Source", "Exposure", "Share of variance (\\%)"], factor_rows, "lrr")
metrics["idio_share"] = float(factor_rows[-1][2])

# --------------------------------------------------------------------------- #
# C31-DYN-01: static versus rolling ERC
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
static = path_returns(w_erc, R[CALM:])
weights_dyn = []
for t in range(60, MONTHS):
    Sw = cov_ewma(R[:t], halflife=24)
    weights_dyn.append(erc_weights(Sw))
dynamic = np.array([weights_dyn[i] @ R[60 + i] for i in range(MONTHS - 60)])
dyn_turn = np.mean([np.sum(np.abs(weights_dyn[i] - weights_dyn[i - 1]))
                    for i in range(1, len(weights_dyn))])
dynamic = dynamic - COST * dyn_turn
dyn_rows = []
for label, series in (("Static ERC", static), ("Rolling ERC", dynamic)):
    st = stats(series)
    dyn_rows.append([label, f"{st['sharpe']:.2f}", f"{100 * st['vol']:.2f}",
                     f"{st['maxdd']:.2f}"])
table("dynamic", ["Portfolio", "Sharpe", "Vol (\\%)", "Max DD"], dyn_rows, "lrrr")
metrics.update({"static_erc_sharpe": float(dyn_rows[0][1]),
                "dynamic_erc_sharpe": float(dyn_rows[1][1]),
                "dynamic_turnover": float(dyn_turn)})

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
idx = np.arange(N)
axes[0].bar(idx, 100 * w_erc, color=[BLUE, BLUE, BLUE, ORANGE, ORANGE,
                                     GREEN, GREEN, GREEN], width=0.6)
axes[0].set_xticks(idx)
axes[0].set_xticklabels([f"{b[0]}{i+1}" for i, b in enumerate(BLOCKS)], fontsize=7)
axes[0].set_ylabel("Weight (%)")
axes[0].set_title("ERC weights", fontsize=8)
axes[1].bar(idx, 100 * risk_contributions(w_erc, S), color=[BLUE, BLUE, BLUE,
                                                            ORANGE, ORANGE,
                                                            GREEN, GREEN, GREEN],
            width=0.6)
axes[1].set_xticks(idx)
axes[1].set_xticklabels([f"{b[0]}{i+1}" for i, b in enumerate(BLOCKS)], fontsize=7)
axes[1].set_ylabel("Risk contribution (%)")
axes[1].set_title("ERC risk contributions", fontsize=8)
fig.tight_layout()
plot_save(fig, "weights")

fig, ax = plt.subplots(figsize=(4.8, 2.8))
for label, w, color in (("ERC", w_erc, BLUE), ("Equal weight", w_ew, ORANGE),
                        ("Minimum variance", w_mv, GREEN)):
    series = path_returns(w, R)
    ax.plot(np.cumprod(1 + series), lw=1.2, color=color, label=label)
ax.axvline(CALM, color="k", lw=0.6, ls="--")
ax.set_xlabel("Months")
ax.set_ylabel("Growth of one unit")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "paths")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
ax.bar([0, 1], [metrics["decomp_equity_risk_share"],
                metrics["decomp_bond_risk_share"]], color=[BLUE, ORANGE],
       width=0.5)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Equity", "Bond"], fontsize=8)
ax.set_ylabel("Share of 60/40 risk (%)")
fig.tight_layout()
plot_save(fig, "decomp")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
labels = [r[0] for r in est_rows]
ax.bar(range(len(labels)), [float(r[1]) for r in est_rows], color=BLUE, width=0.5)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=6.5)
ax.set_ylabel("Condition number")
fig.tight_layout()
plot_save(fig, "estimators")

fig, ax = plt.subplots(figsize=(3.8, 2.7))
ax.barh([r[0] for r in factor_rows[:-1]],
        [float(r[2]) for r in factor_rows[:-1]], color=[BLUE, ORANGE, GREEN])
ax.set_xlabel("Share of variance (%)")
fig.tight_layout()
plot_save(fig, "factor")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
labels = [r[0] for r in util_rows]
ax.bar(range(len(labels)), [float(r[1]) for r in util_rows], color=BLUE, width=0.5)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=6.5)
ax.set_ylabel("CE (% per year)")
fig.tight_layout()
plot_save(fig, "utility")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 31,
    "experiments": ["C31-DECOMP-01", "C31-WEIGHTS-01", "C31-BUDGET-01",
                    "C31-LEVER-01", "C31-DYN-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch31/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch31/run.py",
                         ROOT / "research/experiments/ch31/protocol.md",
                         ROOT / "evoquant/python/evoquant/strategies/risk_parity.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
