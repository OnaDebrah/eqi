"""Execute the prespecified Chapter 32 robust-portfolio studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch32/run.py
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

from evoquant.strategies.robust import (certainty_equivalent, estimate,
                                        nominal_weights, robust_weights,
                                        scenario_weights, turnover,
                                        worst_case_return)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

N, MONTHS, EST, HOLD = 8, 240, 60, 12
SEED = 320000
LAM = 3.0
KAPPA, RHO, GAMMA = 0.002, 0.05, 0.1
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
    fmu = np.array([0.0045, 0.0030, 0.0035])
    fvol = np.array([0.040, 0.018, 0.035])
    fcorr = np.array([[1.0, -0.10, 0.25],
                      [-0.10, 1.0, 0.05],
                      [0.25, 0.05, 1.0]])
    chol = np.linalg.cholesky(fcorr)
    load = rng.uniform(0.6, 1.3, (N, 3))
    idio = rng.uniform(0.015, 0.030, N)
    factors = (rng.standard_normal((MONTHS, 3)) @ chol.T) * fvol + fmu
    shocks = rng.standard_normal((MONTHS, N)) * idio
    returns = factors @ load.T + shocks
    mu_true = load @ fmu
    cov_true = load @ (chol * fvol[:, None]) @ (chol * fvol[:, None]).T @ load.T \
        + np.diag(idio ** 2)
    return returns, mu_true, cov_true


def weights_for(mu, cov, method):
    if method == "Nominal":
        return nominal_weights(mu, cov, LAM)
    if method == "Ridge":
        return robust_weights(mu, cov, 0.0, 0.0, GAMMA, LAM)
    if method == "Ellipsoidal":
        return robust_weights(mu, cov, KAPPA, 0.0, 0.0, LAM)
    if method == "Covariance":
        return robust_weights(mu, cov, 0.0, RHO, 0.0, LAM)
    if method == "Combined":
        return robust_weights(mu, cov, KAPPA, RHO, GAMMA, LAM)
    raise ValueError(method)


R, mu_true, cov_true = simulate()
METHODS = ["Nominal", "Ridge", "Ellipsoidal", "Covariance", "Combined"]

# --------------------------------------------------------------------------- #
# C32-WALK-01: walk-forward comparison
# --------------------------------------------------------------------------- #
series = {m: [] for m in METHODS + ["Equal weight", "Minimum variance"]}
weight_paths = {m: [] for m in METHODS + ["Equal weight", "Minimum variance"]}
for start in range(EST, MONTHS - HOLD + 1, HOLD):
    mu_hat, cov_hat = estimate(R[start - EST:start], shrink=0.1)
    for method in METHODS:
        w = weights_for(mu_hat, cov_hat, method)
        weight_paths[method].append(w)
        series[method].append(w @ R[start:start + HOLD].T)
    w_ew = np.full(N, 1.0 / N)
    # Minimum variance: flat mean and unit risk aversion.
    w_min = robust_weights(np.zeros(N), cov_hat, 0.0, 0.0, 0.0, 1.0)
    for label, w in (("Equal weight", w_ew), ("Minimum variance", w_min)):
        weight_paths[label].append(w)
        series[label].append(w @ R[start:start + HOLD].T)

walk_rows = []
for method in METHODS + ["Equal weight", "Minimum variance"]:
    r = np.concatenate(series[method])
    mu_r, sd_r = float(np.mean(r)), float(np.std(r, ddof=1))
    eq = np.cumprod(1 + r)
    dd = float(np.min(eq / np.maximum.accumulate(eq) - 1))
    wmat = np.array(weight_paths[method])
    ce = float(np.mean([certainty_equivalent(w, mu_true, cov_true, LAM)
                        for w in wmat])) * 12
    walk_rows.append([method, f"{mu_r / sd_r * np.sqrt(12):.2f}",
                      f"{100 * sd_r * np.sqrt(12):.2f}", f"{dd:.2f}",
                      f"{turnover(wmat):.3f}", f"{100 * ce:.2f}"])
table("walk", ["Method", "Sharpe", "Vol (\\%)", "Max DD", "Turnover",
               "CE (\\% per year)"], walk_rows, "lrrrrr")
metrics.update({"walk_nominal_sharpe": float(walk_rows[0][1]),
                "walk_ellip_sharpe": float(walk_rows[2][1]),
                "walk_nominal_ce": float(walk_rows[0][5]),
                "walk_ellip_ce": float(walk_rows[2][5])})

# --------------------------------------------------------------------------- #
# C32-INJECT-01: estimation error injection
# --------------------------------------------------------------------------- #
sample = R[120:180]
mu_hat, cov_hat = estimate(sample, shrink=0.1)
noise_scale = 0.005
inject_rows = []
for eta in (0.0, 0.5, 1.0, 2.0):
    rng = np.random.default_rng(321000 + int(10 * eta))
    ce_nominal, ce_robust = [], []
    for _ in range(25):
        noisy = mu_hat + eta * noise_scale * rng.standard_normal(N)
        w_n = nominal_weights(noisy, cov_hat, LAM)
        w_r = robust_weights(noisy, cov_hat, KAPPA, RHO, GAMMA, LAM)
        ce_nominal.append(certainty_equivalent(w_n, mu_true, cov_true, LAM))
        ce_robust.append(certainty_equivalent(w_r, mu_true, cov_true, LAM))
    inject_rows.append([f"{eta:.1f}", f"{100 * 12 * np.mean(ce_nominal):.2f}",
                        f"{100 * 12 * np.mean(ce_robust):.2f}"])
table("inject", ["Noise (x 0.5\\%)", "Nominal CE (\\%)", "Robust CE (\\%)"],
      inject_rows, "rrr")
metrics["inject_nominal_eta2"] = float(inject_rows[-1][1])
metrics["inject_robust_eta2"] = float(inject_rows[-1][2])

# --------------------------------------------------------------------------- #
# C32-WEIGHTS-01: weights across methods
# --------------------------------------------------------------------------- #
w_nom = nominal_weights(mu_hat, cov_hat, LAM)
weight_rows = []
for label, w in (("Nominal", w_nom),
                 ("Ellipsoidal 0.002", robust_weights(mu_hat, cov_hat, 0.002, 0, 0, LAM)),
                 ("Ellipsoidal 0.008", robust_weights(mu_hat, cov_hat, 0.008, 0, 0, LAM)),
                 ("Equal weight", np.full(N, 1.0 / N)),
                 ("Minimum variance", robust_weights(np.zeros(N), cov_hat, 0, 0, 0, 1.0))):
    weight_rows.append([label] + [f"{100 * x:.1f}" for x in w] + [f"{np.linalg.norm(w):.3f}"])
table("weights", ["Method"] + [f"A{i+1}" for i in range(N)] + ["Norm"],
      weight_rows, "l" + "r" * (N + 1))
metrics["weights_erc_like_norm"] = float(weight_rows[2][-1])

# --------------------------------------------------------------------------- #
# C32-AVERSION-01: risk aversion and the value of robustness
# --------------------------------------------------------------------------- #
aversion_rows = []
for lam in (1.0, 3.0, 5.0):
    w_n = nominal_weights(mu_hat, cov_hat, lam)
    w_r = robust_weights(mu_hat, cov_hat, KAPPA, RHO, GAMMA, lam)
    ce_n = 100 * 12 * certainty_equivalent(w_n, mu_true, cov_true, lam)
    ce_r = 100 * 12 * certainty_equivalent(w_r, mu_true, cov_true, lam)
    aversion_rows.append([f"{lam:.0f}", f"{ce_n:.2f}", f"{ce_r:.2f}",
                          f"{ce_r - ce_n:+.2f}"])
table("aversion", ["Risk aversion", "Nominal CE (\\%)", "Robust CE (\\%)",
                   "Difference"], aversion_rows, "rrrr")
metrics["aversion_lambda5_gain"] = float(aversion_rows[-1][3])

# --------------------------------------------------------------------------- #
# C32-RADIUS-01: in-sample versus true certainty equivalent
# --------------------------------------------------------------------------- #
radius_rows = []
for kappa in (0.0, 0.001, 0.002, 0.004, 0.008, 0.016):
    w = robust_weights(mu_hat, cov_hat, kappa, 0, 0, LAM)
    ce_in = 100 * 12 * certainty_equivalent(w, mu_hat, cov_hat, LAM)
    ce_true = 100 * 12 * certainty_equivalent(w, mu_true, cov_true, LAM)
    radius_rows.append([f"{kappa:.3f}", f"{ce_in:.2f}", f"{ce_true:.2f}"])
table("radius", ["Kappa", "In-sample CE (\\%)", "True-moment CE (\\%)"],
      radius_rows, "rrr")
metrics["radius_best_in_sample"] = max(radius_rows, key=lambda r: float(r[1]))[0]
metrics["radius_best_true"] = max(radius_rows, key=lambda r: float(r[2]))[0]

# --------------------------------------------------------------------------- #
# C32-PRICE-01: price of robustness
# --------------------------------------------------------------------------- #
price_rows = []
w_nom = nominal_weights(mu_hat, cov_hat, LAM)
for kappa in (0.0, 0.001, 0.002, 0.004, 0.008):
    w_r = robust_weights(mu_hat, cov_hat, kappa, 0.0, 0.0, LAM)
    price_rows.append([f"{kappa:.3f}",
                       f"{100 * 12 * certainty_equivalent(w_r, mu_true, cov_true, LAM):.2f}",
                       f"{np.linalg.norm(w_r):.3f}",
                       f"{np.sum(np.abs(w_r - w_nom)):.3f}"])
# Box uncertainty on a long-only fully invested book: no effect.
box_rows = ["Box (long-only)", "same", "same", "0.000"]
table("price", ["Robust kappa", "CE (\\% per year)", "$\\|w\\|_2$",
                "L1 change vs nominal"], price_rows + [box_rows], "rrrr")
metrics["price_kappa0_ce"] = float(price_rows[0][1])
metrics["price_kappa008_ce"] = float(price_rows[-1][1])

# --------------------------------------------------------------------------- #
# C32-WASS-01: scenario worst-case versus ellipsoidal robustness
# --------------------------------------------------------------------------- #
rng = np.random.default_rng(322000)
boot_means = []
for _ in range(100):
    idx = rng.integers(0, sample.shape[0], sample.shape[0])
    boot_means.append(sample[idx].mean(axis=0))
boot_means = np.array(boot_means)
w_scen = scenario_weights(boot_means, cov_hat, LAM)
w_ell = robust_weights(mu_hat, cov_hat, KAPPA, 0.0, 0.0, LAM)
scen_rows = [["Ellipsoidal", f"{100 * 12 * certainty_equivalent(w_ell, mu_true, cov_true, LAM):.2f}",
              f"{np.linalg.norm(w_ell):.3f}",
              f"{np.sum(np.abs(w_ell - w_nom)):.3f}"],
             ["Scenario worst case", f"{100 * 12 * certainty_equivalent(w_scen, mu_true, cov_true, LAM):.2f}",
              f"{np.linalg.norm(w_scen):.3f}",
              f"{np.sum(np.abs(w_scen - w_nom)):.3f}"]]
table("scenario", ["Method", "CE (\\% per year)", "$\\|w\\|_2$",
                   "L1 change vs nominal"], scen_rows, "lrrr")
metrics["scenario_ce"] = float(scen_rows[1][1])
metrics["scenario_worst_mean"] = float(np.min(boot_means @ w_scen))
metrics["ellipsoid_worst_mean"] = float(worst_case_return(w_ell, mu_hat, KAPPA))

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(4.8, 2.8))
for method, color in (("Nominal", BLUE), ("Combined", ORANGE),
                      ("Equal weight", GREEN)):
    r = np.concatenate(series[method])
    ax.plot(np.cumprod(1 + r), lw=1.2, color=color, label=method)
ax.set_xlabel("Out-of-sample months")
ax.set_ylabel("Growth of one unit")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "walk")

fig, ax = plt.subplots(figsize=(4.0, 2.8))
kappas = [float(r[0]) for r in price_rows]
ax.plot(kappas, [float(r[1]) for r in price_rows], "o-", color=BLUE, ms=3)
ax.set_xlabel("Uncertainty radius $\\kappa$")
ax.set_ylabel("CE (% per year)")
fig.tight_layout()
plot_save(fig, "price")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
x = np.arange(len(inject_rows))
ax.bar(x - 0.18, [float(r[1]) for r in inject_rows], width=0.34,
       color=BLUE, label="Nominal")
ax.bar(x + 0.18, [float(r[2]) for r in inject_rows], width=0.34,
       color=ORANGE, label="Robust")
ax.set_xticks(x)
ax.set_xticklabels([r[0] for r in inject_rows])
ax.set_xlabel("Noise multiplier")
ax.set_ylabel("CE (% per year)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "inject")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
kappas = [float(r[0]) for r in radius_rows]
ax.plot(kappas, [float(r[1]) for r in radius_rows], "o-", color=BLUE, ms=3,
        label="In-sample")
ax.plot(kappas, [float(r[2]) for r in radius_rows], "s-", color=ORANGE, ms=3,
        label="True moments")
ax.set_xlabel("Uncertainty radius $\\kappa$")
ax.set_ylabel("CE (% per year)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "radius")

fig, ax = plt.subplots(figsize=(6.2, 2.8))
width = 0.27
idx = np.arange(N)
for offset, (label, weights, color) in enumerate((
        ("Nominal", w_nom, BLUE),
        ("Ellipsoidal 0.008", robust_weights(mu_hat, cov_hat, 0.008, 0, 0, LAM), ORANGE),
        ("Equal weight", np.full(N, 1.0 / N), GREEN))):
    ax.bar(idx + (offset - 1) * width, 100 * weights, width=width,
           color=color, label=label)
ax.set_xticks(idx)
ax.set_xticklabels([f"A{i+1}" for i in range(N)])
ax.set_ylabel("Weight (%)")
ax.legend(frameon=False, fontsize=6.5)
fig.tight_layout()
plot_save(fig, "weights")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 32,
    "experiments": ["C32-WALK-01", "C32-INJECT-01", "C32-PRICE-01",
                    "C32-WASS-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch32/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch32/run.py",
                         ROOT / "research/experiments/ch32/protocol.md",
                         ROOT / "evoquant/python/evoquant/strategies/robust.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
