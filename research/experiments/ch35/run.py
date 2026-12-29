"""Execute the prespecified Chapter 35 regime-switching studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch35/run.py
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

from evoquant.strategies.reversion import cusum_detect
from evoquant.strategies.regimes import (baum_welch, blend_weights,
                                         detection_delay, filtered_probabilities,
                                         forward_backward, regime_weights,
                                         simulate_hmm, viterbi)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

MU = np.array([[0.008, 0.004], [-0.005, 0.005]])
COV = np.array([[[0.0016, -0.0001], [-0.0001, 0.000225]],
                [[0.0064, 0.0005], [0.0005, 0.0004]]])
P = np.array([[0.97, 0.03], [0.10, 0.90]])
PI = np.array([0.8, 0.2])
SEED = 350000
LAM = 3.0
COST = 1e-3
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


def order_states(mu, cov, P, pi):
    # Order by equity volatility: the calm state has the lower volatility, which
    # is more reliably estimated than the mean.
    order = np.argsort(np.sqrt(cov[:, 0, 0]))
    return mu[order], cov[order], P[np.ix_(order, order)], pi[order]


# --------------------------------------------------------------------------- #
# C35-EST-01: estimation accuracy
# --------------------------------------------------------------------------- #
est_reps = 100
acc, mu_bias, vol_bias, p_bias = [], [], [], []
for rep in range(est_reps):
    x, states = simulate_hmm(MU, COV, P, PI, 300, seed=SEED + rep)
    fit = baum_welch(x, 2, n_iter=30, seed=rep)
    mu, cov, Pt, pi = order_states(fit["mu"], fit["cov"], fit["P"], fit["pi"])
    path = viterbi(x, mu, cov, Pt, pi)
    acc.append(max(np.mean(path == states), np.mean(path == 1 - states)))
    mu_bias.append(mu[:, 0] - MU[:, 0])
    vol_bias.append(np.sqrt(cov[:, 0, 0]) - np.sqrt(COV[:, 0, 0]))
    p_bias.append(np.diag(Pt) - np.diag(P))

est_rows = [
    ["State accuracy", f"{100 * np.mean(acc):.1f}", "--"],
    ["Mean bias: equity calm", f"{100 * np.mean(np.array(mu_bias)[:, 0]):+.2f}", "--"],
    ["Mean bias: equity stress", f"{100 * np.mean(np.array(mu_bias)[:, 1]):+.2f}", "--"],
    ["Vol bias: equity calm (pp)", f"{100 * np.mean(np.array(vol_bias)[:, 0]):+.2f}", "--"],
    ["Vol bias: equity stress (pp)", f"{100 * np.mean(np.array(vol_bias)[:, 1]):+.2f}", "--"],
    ["P(calm|calm) bias", f"{100 * np.mean(np.array(p_bias)[:, 0]):+.2f}", "--"],
    ["P(stress|stress) bias", f"{100 * np.mean(np.array(p_bias)[:, 1]):+.2f}", "--"],
]
table("estimation", ["Quantity", "Value", ""], est_rows, "lrr")
metrics.update({"accuracy": float(100 * np.mean(acc)),
                "mu_stress_bias": float(100 * np.mean(np.array(mu_bias)[:, 1]))})
for key, bias in (("mu", mu_bias), ("vol", vol_bias), ("p", p_bias)):
    b = 100 * np.array(bias)
    metrics[f"est_{key}_bias_pp"] = b.mean(axis=0).tolist()
    metrics[f"est_{key}_bias_se_pp"] = (b.std(axis=0, ddof=1) / np.sqrt(est_reps)).tolist()

# --------------------------------------------------------------------------- #
# C35-DELAY-01: detection delay with the true parameters
# --------------------------------------------------------------------------- #
x_long, states_long = simulate_hmm(MU, COV, P, PI, 3000, seed=SEED + 7)
filt = filtered_probabilities(x_long, MU, COV, P, PI)
delays = detection_delay(states_long, filt, 1, 0.5)
delay_rows = [["Onsets", f"{len(delays)}"],
              ["Mean delay (months)", f"{np.nanmean(delays):.1f}"],
              ["Median delay", f"{np.nanmedian(delays):.1f}"],
              ["90th percentile", f"{np.nanpercentile(delays, 90):.1f}"],
              ["Never detected", f"{int(np.sum(np.isnan(delays)))}"]]
table("delay", ["Quantity", "Value"], delay_rows, "lr")
metrics.update({"delay_mean": float(np.nanmean(delays)),
                "delay_median": float(np.nanmedian(delays))})

# --------------------------------------------------------------------------- #
# C35-ALLOC-01: static versus filtered regime allocation
# --------------------------------------------------------------------------- #
T_ALLOC = 600
x_a, states_a = simulate_hmm(MU, COV, P, PI, T_ALLOC, seed=SEED + 11)
START, EST_WIN = 120, 120
static_ret, regime_ret = [], []
static_w_prev = np.zeros(2)
regime_w_prev = np.zeros(2)
static_turn, regime_turn = [], []
regime_weights_path = []

year_params = None
for t in range(START, T_ALLOC):
    if (t - START) % 12 == 0:
        window = x_a[t - EST_WIN:t]
        pooled_mu = window.mean(axis=0)
        pooled_cov = np.cov(window, rowvar=False)
        w_static = regime_weights(pooled_mu, pooled_cov, LAM)
        fit = baum_welch(window, 2, n_iter=30, seed=t)
        mu_s, cov_s, P_s, pi_s = order_states(fit["mu"], fit["cov"], fit["P"], fit["pi"])
        w_states = np.array([regime_weights(mu_s[k], cov_s[k], LAM) for k in range(2)])
        year_params = (mu_s, cov_s, P_s, pi_s, w_static, w_states)
    mu_s, cov_s, P_s, pi_s, w_static, w_states = year_params
    # Filter on the trailing window with the parameters fixed for the year.
    window = x_a[max(t - EST_WIN, 0):t + 1]
    p = filtered_probabilities(window, mu_s, cov_s, P_s, pi_s)[-1]
    w_regime = blend_weights(p, w_states)
    regime_weights_path.append(w_regime)
    static_turn.append(float(np.sum(np.abs(w_static - static_w_prev))))
    regime_turn.append(float(np.sum(np.abs(w_regime - regime_w_prev))))
    static_ret.append(float(w_static @ x_a[t]))
    regime_ret.append(float(w_regime @ x_a[t]))
    static_w_prev, regime_w_prev = w_static, w_regime

static_ret = np.array(static_ret) - COST * np.array(static_turn)
regime_ret = np.array(regime_ret) - COST * np.array(regime_turn)


def stats(r):
    sd = float(np.std(r, ddof=1))
    eq = np.cumprod(1 + r)
    return {"sharpe": float(np.mean(r) / sd * np.sqrt(12)),
            "vol": sd * np.sqrt(12),
            "maxdd": float(np.min(eq / np.maximum.accumulate(eq) - 1))}


alloc_rows = []
for label, r, turn in (("Static mean--variance", static_ret, static_turn),
                       ("Regime-blended", regime_ret, regime_turn)):
    st = stats(r)
    alloc_rows.append([label, f"{st['sharpe']:.2f}", f"{100 * st['vol']:.2f}",
                       f"{st['maxdd']:.2f}", f"{np.mean(turn):.3f}"])
table("allocation", ["Book", "Sharpe", "Vol (\\%)", "Max DD", "Turnover"],
      alloc_rows, "lrrrr")
metrics.update({"static_sharpe": float(alloc_rows[0][1]),
                "regime_sharpe": float(alloc_rows[1][1]),
                "static_mdd": float(alloc_rows[0][3]),
                "regime_mdd": float(alloc_rows[1][3])})

# --------------------------------------------------------------------------- #
# C35-CP-01: CUSUM change-point rule
# --------------------------------------------------------------------------- #
CP_WINDOW, CP_HORIZON = 60, 24
cusum_alarm = cusum_detect(x_a[:, 0], window=CP_WINDOW, threshold=4.0, drift=0.5)
p_true = filtered_probabilities(x_a, MU, COV, P, PI)[:, 1]
filter_alarm = p_true >= 0.5
filter_cross = filter_alarm & ~np.concatenate([[False], filter_alarm[:-1]])
onsets = np.where((states_a[1:] == 1) & (states_a[:-1] == 0))[0] + 1
onsets = onsets[onsets >= CP_WINDOW]


def score_alarms(alarm, raised):
    """Detections, timely detections, mean delay and false alarms on one path."""
    delays, timely = [], 0
    for onset in onsets:
        hit = np.where(alarm[onset:onset + CP_HORIZON])[0]
        calm = np.where(states_a[onset:] == 0)[0]
        length = int(calm[0]) if calm.size else T_ALLOC - onset
        if hit.size:
            delays.append(int(hit[0]))
            timely += int(hit[0] < length)
    false = int(np.sum(raised[CP_WINDOW:] & (states_a[CP_WINDOW:] == 0)))
    return {"detected": len(delays), "timely": timely, "false_alarms": false,
            "delay": float(np.mean(delays)) if delays else None}


cp = {"cusum": score_alarms(cusum_alarm, cusum_alarm),
      "filter": score_alarms(filter_alarm, filter_cross)}
cp_rows = [["True stress onsets", len(onsets), len(onsets)]]
for label, key in (("Alarm within 24 months", "detected"),
                   ("Alarm before the episode ends", "timely")):
    cp_rows.append([label, cp["cusum"][key], cp["filter"][key]])
cp_rows.append(["Mean delay (months)"] + ["n/a" if cp[k]["delay"] is None
                                         else f"{cp[k]['delay']:.1f}"
                                         for k in ("cusum", "filter")])
cp_rows.append(["False alarms in calm months", cp["cusum"]["false_alarms"],
                cp["filter"]["false_alarms"]])
table("changepoint", ["Quantity", "CUSUM", "HMM filter"], cp_rows, "lrr")
metrics["changepoint"] = dict(cp, onsets=len(onsets),
                              calm_months=int(np.sum(states_a[CP_WINDOW:] == 0)),
                              cusum_alarms=int(cusum_alarm.sum()))

# --------------------------------------------------------------------------- #
# C35-UNC-01: bootstrap dispersion of the state weights
# --------------------------------------------------------------------------- #
rng = np.random.default_rng(SEED + 13)
window = x_a[START:START + EST_WIN]
eq_weights_calm, eq_weights_stress, blend_changes = [], [], []
base_fit = baum_welch(window, 2, n_iter=30, seed=SEED)
mu_s, cov_s, P_s, pi_s = order_states(base_fit["mu"], base_fit["cov"],
                                       base_fit["P"], base_fit["pi"])
base_states = np.array([regime_weights(mu_s[k], cov_s[k], LAM) for k in range(2)])
base_p = filtered_probabilities(window, mu_s, cov_s, P_s, pi_s)[-1]
base_blend = blend_weights(base_p, base_states)
for _ in range(30):
    idx = rng.integers(0, EST_WIN, EST_WIN)
    fit = baum_welch(window[idx], 2, n_iter=30, seed=int(rng.integers(1e6)))
    mu_b, cov_b, P_b, pi_b = order_states(fit["mu"], fit["cov"], fit["P"], fit["pi"])
    wb = np.array([regime_weights(mu_b[k], cov_b[k], LAM) for k in range(2)])
    eq_weights_calm.append(wb[0, 0])
    eq_weights_stress.append(wb[1, 0])
    pb = filtered_probabilities(window, mu_b, cov_b, P_b, pi_b)[-1]
    blend_changes.append(float(np.sum(np.abs(blend_weights(pb, wb) - base_blend))))
unc_rows = [["Equity weight, calm state", f"{100 * np.mean(eq_weights_calm):.1f}",
             f"{100 * np.std(eq_weights_calm, ddof=1):.1f}"],
            ["Equity weight, stress state", f"{100 * np.mean(eq_weights_stress):.1f}",
             f"{100 * np.std(eq_weights_stress, ddof=1):.1f}"],
            ["Blended weight L1 change", f"{np.mean(blend_changes):.3f}",
             f"{np.std(blend_changes, ddof=1):.3f}"]]
table("uncertainty", ["Quantity", "Mean", "SD"], unc_rows, "lrr")
metrics["unc_blend_l1"] = float(np.mean(blend_changes))

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(6.0, 2.6))
ax.plot(x_a[:, 0], lw=0.7, color=GREY, label="Equity return")
stress = states_a == 1
ax.fill_between(np.arange(T_ALLOC), x_a[:, 0].min(), x_a[:, 0].max(),
                where=stress, color=RED, alpha=0.15, label="Stress")
ax.set_xlabel("Months")
ax.set_ylabel("Return")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "regimes")

fig, ax = plt.subplots(figsize=(4.8, 2.6))
ax.plot(filt[:, 1], lw=0.8, color=BLUE, label="Filtered stress probability")
ax.plot(states_long, lw=0.6, color=RED, alpha=0.6, label="True state")
ax.set_xlabel("Months")
ax.set_ylabel("Probability / state")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "filter")

fig, ax = plt.subplots(figsize=(5.0, 2.8))
ax.plot(np.cumprod(1 + static_ret), lw=1.2, color=BLUE, label="Static")
ax.plot(np.cumprod(1 + regime_ret), lw=1.2, color=ORANGE, label="Regime-blended")
ax.set_xlabel("Out-of-sample months")
ax.set_ylabel("Growth of one unit")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "allocation")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 35,
    "experiments": ["C35-EST-01", "C35-DELAY-01", "C35-ALLOC-01",
                    "C35-CP-01", "C35-UNC-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch35/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch35/run.py",
                         ROOT / "research/experiments/ch35/protocol.md",
                         ROOT / "evoquant/python/evoquant/strategies/regimes.py",
                         ROOT / "evoquant/python/evoquant/strategies/reversion.py",
                         ROOT / "evoquant/python/evoquant/sampling.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
