"""Execute the prespecified Chapter 34 tail-risk studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch34/run.py
"""
from pathlib import Path
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evoquant.risk.tail import (christoffersen_independence, component_es,
                                cornish_fisher_var, evt_var_es,
                                historical_es, historical_var, kupiec_pof,
                                normal_es, normal_var, pot_fit, t_es, t_var)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

N, T, WINDOW, STEP = 8, 3000, 250, 21
SEED = 340000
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


def standardised_t(rng, df, size):
    x = rng.standard_t(df, size)
    return x / np.sqrt(df / (df - 2.0))


def simulate(seed=SEED, n=T):
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.6, 1.4, N)
    factor = standardised_t(rng, 5, n) * 0.010
    idio = standardised_t(rng, 5, (n, N)) * 0.005
    returns = factor[:, None] * beta[None, :] + idio
    return returns


R = simulate()
W = np.full(N, 1.0 / N)
port = R @ W

# True one-day VaR/ES by simulation.
rng_true = np.random.default_rng(349999)
beta_true = np.random.default_rng(SEED).uniform(0.6, 1.4, N)
factor_true = standardised_t(rng_true, 5, 1_000_000) * 0.010
idio_true = standardised_t(rng_true, 5, (1_000_000, N)) * 0.005
port_true = factor_true * beta_true.mean() + idio_true @ W
true_loss = -port_true
true_var = {0.95: historical_var(true_loss, 0.95),
            0.99: historical_var(true_loss, 0.99)}
true_es = {0.95: historical_es(true_loss, 0.95),
           0.99: historical_es(true_loss, 0.99)}

# --------------------------------------------------------------------------- #
# Rolling estimation and out-of-sample evaluation
# --------------------------------------------------------------------------- #
METHODS = ["Historical", "Normal", "Student-t", "Cornish-Fisher", "EVT", "Monte Carlo"]
hits = {m: [] for m in METHODS}
es_ratio = {m: {0.95: [], 0.99: []} for m in METHODS}
var_pred = {m: [] for m in METHODS}
xi_estimates = []
n_days = 0

for start in range(WINDOW, T - STEP, STEP):
    window = port[start - WINDOW:start]
    mu = float(window.mean())
    sd = float(window.std(ddof=1))
    skew = float(stats.skew(window))
    exkurt = float(stats.kurtosis(window, fisher=True))
    # Method-of-moments degrees of freedom: for a standardised t,
    # excess kurtosis = 6 / (df - 4), so df = 4 + 6 / excess kurtosis.
    df_fit = 4.0 + 6.0 / exkurt if exkurt > 1e-6 else 30.0
    df_fit = float(np.clip(df_fit, 3.0, 30.0))
    var_pred["Historical"].append(historical_var(-window, 0.99))
    var_pred["Normal"].append(normal_var(mu, sd, 0.99))
    var_pred["Student-t"].append(t_var(mu, sd, df_fit, 0.99))
    var_pred["Cornish-Fisher"].append(cornish_fisher_var(mu, sd, skew, exkurt, 0.99))
    var_pred["EVT"].append(evt_var_es(-window, 0.99, 0.90)[0])
    var_pred["Monte Carlo"].append(
        historical_var(-rng_true.choice(window, 5000, replace=True), 0.99))
    try:
        xi_estimates.append(pot_fit(-window, 0.90)["xi"])
    except ValueError:
        pass

    models = {}
    draws = -rng_true.choice(window, 5000, replace=True)
    for m in METHODS:
        if m == "Historical":
            models[m] = (historical_var(-window, 0.95), historical_var(-window, 0.99),
                         historical_es(-window, 0.95), historical_es(-window, 0.99))
        elif m == "Normal":
            models[m] = (normal_var(mu, sd, 0.95), normal_var(mu, sd, 0.99),
                         normal_es(mu, sd, 0.95), normal_es(mu, sd, 0.99))
        elif m == "Student-t":
            models[m] = (t_var(mu, sd, df_fit, 0.95), t_var(mu, sd, df_fit, 0.99),
                         t_es(mu, sd, df_fit, 0.95), t_es(mu, sd, df_fit, 0.99))
        elif m == "Cornish-Fisher":
            models[m] = (cornish_fisher_var(mu, sd, skew, exkurt, 0.95),
                         cornish_fisher_var(mu, sd, skew, exkurt, 0.99),
                         np.nan, np.nan)
        elif m == "EVT":
            v95, e95 = evt_var_es(-window, 0.95, 0.90)
            v99, e99 = evt_var_es(-window, 0.99, 0.90)
            models[m] = (v95, v99, e95, e99)
        else:
            models[m] = (historical_var(draws, 0.95), historical_var(draws, 0.99),
                         historical_es(draws, 0.95), historical_es(draws, 0.99))

    for t in range(start, min(start + STEP, T)):
        loss = -port[t]
        n_days += 1
        for m in METHODS:
            v95, v99, e95, e99 = models[m]
            hits[m].append(1 if loss > v99 else 0)
            es_ratio[m][0.95].append(e95 / true_es[0.95])
            es_ratio[m][0.99].append(e99 / true_es[0.99])
            hits.setdefault(m + "_95", []).append(1 if loss > v95 else 0)

# --------------------------------------------------------------------------- #
# C34-CALIB-01
# --------------------------------------------------------------------------- #
calib_rows = []
for m in METHODS:
    h99 = np.array(hits[m])
    h95 = np.array(hits[m + "_95"])
    def fmt(values):
        arr = np.asarray(values, dtype=float)
        return "n/a" if not np.isfinite(arr).any() else f"{np.nanmean(arr):.2f}"
    calib_rows.append([m, f"{100 * h95.mean():.2f}", f"{100 * h99.mean():.2f}",
                       fmt(es_ratio[m][0.95]), fmt(es_ratio[m][0.99])])
table("calib", ["Method", "95\\% hits (\\%)", "99\\% hits (\\%)",
                "ES95 ratio", "ES99 ratio"], calib_rows, "lrrrr")
metrics.update({"hits_hist_99": float(calib_rows[0][2]),
                "hits_normal_99": float(calib_rows[1][2]),
                "hits_evt_99": float(calib_rows[4][2]),
                "es95_hist": float(calib_rows[0][3]),
                "es99_hist": float(calib_rows[0][4])})

# --------------------------------------------------------------------------- #
# C34-TESTS-01
# --------------------------------------------------------------------------- #
test_rows = []
for m in METHODS:
    h = np.array(hits[m])
    lr, p = kupiec_pof(h, h.size, 0.99)
    lr_i, p_i = christoffersen_independence(h, 0.99)
    test_rows.append([m, f"{lr:.2f}", f"{p:.3f}", f"{lr_i:.2f}", f"{p_i:.3f}"])
table("tests", ["Method", "Kupiec LR", "p-value", "Christoffersen LR", "p-value"],
      test_rows, "lrrrr")
metrics["kupiec_hist_p"] = float(test_rows[0][2])

# --------------------------------------------------------------------------- #
# C34-EVT-01
# --------------------------------------------------------------------------- #
xi = np.array(xi_estimates)
evt_rows = [["Mean $\\xi$", f"{xi.mean():.3f}"],
            ["SD $\\xi$", f"{xi.std(ddof=1):.3f}"],
            ["True tail index", "0.200"],
            ["Windows", f"{xi.size}"]]
table("evt", ["Quantity", "Value"], evt_rows, "lr")
metrics["xi_mean"] = float(xi.mean())

# --------------------------------------------------------------------------- #
# C34-STRESS-01
# --------------------------------------------------------------------------- #
base_var = historical_var(-port, 0.99)
stress_rows = []
scenarios = [("Equity -5\%", 0.05 * beta_true.mean()),
             ("Equity -10\%", 0.10 * beta_true.mean()),
             ("Volatility doubled", 2.0 * true_var[0.99]),
             ("Correlation to one", 3.0 * float(np.std(port, ddof=1)))]
for label, loss in scenarios:
    stress_rows.append([label, f"{loss:.4f}", f"{base_var:.4f}",
                        f"{loss / base_var:.2f}"])
table("stress", ["Scenario", "Stress loss", "VaR99", "Ratio"], stress_rows, "lrrr")
metrics["stress_ratio_10"] = float(stress_rows[1][3])

# --------------------------------------------------------------------------- #
# C34-COMP-01
# --------------------------------------------------------------------------- #
# Use the true tail sample: reconstruct asset returns for the simulated tail.
tail_mask = true_loss >= true_var[0.99]
asset_tail = factor_true[tail_mask, None] * beta_true[None, :] \
    + idio_true[tail_mask, :]
comp = -(asset_tail * W).mean(axis=0)
total = float(-(port_true[tail_mask]).mean())
comp_rows = []
for i in range(N):
    comp_rows.append([f"A{i+1}", f"{100 * W[i]:.1f}", f"{comp[i]:.4f}",
                      f"{100 * comp[i] / total:.1f}"])
table("component", ["Asset", "Weight (\\%)", "Component ES", "Share (\\%)"],
      comp_rows, "lrrr")
metrics["component_sum"] = float(comp.sum())
metrics["component_total"] = total

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(4.8, 2.8))
ax.hist(-port, bins=80, color=GREY, alpha=0.7, density=True)
for level, color in ((0.95, ORANGE), (0.99, RED)):
    ax.axvline(true_var[level], color=color, lw=1.2,
               label=f"VaR {int(100 * level)}%")
    ax.axvline(true_es[level], color=color, lw=1.2, ls="--")
ax.set_xlabel("Loss")
ax.set_ylabel("Density")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "losses")

fig, ax = plt.subplots(figsize=(4.8, 2.8))
stats.probplot(port, dist="norm", plot=ax)
ax.set_title("Normal QQ plot of portfolio returns", fontsize=8)
fig.tight_layout()
plot_save(fig, "qq")

fig, ax = plt.subplots(figsize=(5.0, 2.8))
for m, color in (("Historical", BLUE), ("Normal", ORANGE), ("EVT", GREEN)):
    ax.plot(np.cumsum(hits[m]), lw=1.1, color=color, label=m)
ax.set_xlabel("Out-of-sample days")
ax.set_ylabel("Cumulative 99% hits")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "hits")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 34,
    "experiments": ["C34-CALIB-01", "C34-TESTS-01", "C34-EVT-01",
                    "C34-STRESS-01", "C34-COMP-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch34/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch34/run.py",
                         ROOT / "research/experiments/ch34/protocol.md",
                         ROOT / "evoquant/python/evoquant/risk/tail.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
