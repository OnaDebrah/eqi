"""Execute the prespecified Chapter 39 execution-scheduling studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch39/run.py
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

from evoquant.execution.schedule import ExecutionProblem, frontier
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

SEED = 390000
PRICE = 100.0
QUANTITY = 1.0e6
HORIZON = 5.0
INTERVALS = 50
SIGMA = 2.0          # dollar volatility per sqrt(day)
ETA = 1.0e-6         # temporary impact, currency per (share/day)
GAMMA = 1.0e-7       # permanent impact, currency per (share/day)
LAM = 1.0e-6         # risk aversion, 1/currency
FIXED = 0.01         # fees and half-spread, currency per share (= 1 bp)
NOTIONAL = QUANTITY * PRICE
VOLUME = 4.0e6       # shares per day, for participation only

metrics = {}


def bp(x):
    """Currency cost in basis points of the initial notional."""
    return 1e4 * np.asarray(x, dtype=float) / NOTIONAL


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


def problem(**over):
    params = dict(quantity=QUANTITY, horizon=HORIZON, intervals=INTERVALS,
                  volatility=SIGMA, temporary=ETA, permanent=GAMMA,
                  risk_aversion=LAM, fixed_cost=FIXED)
    params.update(over)
    return ExecutionProblem(**params)


BASE = problem()

# --------------------------------------------------------------------------- #
# C39-FRONTIER-01: the efficient frontier and its verification
# --------------------------------------------------------------------------- #
LAMBDAS = [0.0, 1e-7, 5e-7, 1e-6, 5e-6]
points = frontier(BASE, LAMBDAS)

frontier_rows = []
for lam, pt in zip(LAMBDAS, points):
    first = BASE.trade_list(pt["inventory"])[0] / QUANTITY
    frontier_rows.append([f"{lam / 1e-6:.1f}", f"{pt['kappa']:.3f}",
                          f"{float(bp(pt['mean'])):.2f}",
                          f"{float(bp(pt['sd'])):.2f}",
                          f"{100 * first:.1f}"])
block = np.zeros(INTERVALS + 1)
block[0] = QUANTITY
block_mean, block_var = BASE.moments(block)
frontier_rows.append(["$\\infty$", "--", f"{float(bp(block_mean)):.0f}",
                      "0.00", "100.0"])
table("frontier", ["$\\lambda/10^{-6}$", "$\\kappa$", "$E$ (bp)", "SD (bp)",
                   "First (\\%)"], frontier_rows, "lrrrr")
metrics["frontier"] = {f"lam_{l / 1e-6:.1f}": {
    "kappa": round(pt["kappa"], 4), "E_bp": round(float(bp(pt["mean"])), 3),
    "sd_bp": round(float(bp(pt["sd"])), 3),
    "first_pct": round(100 * float(BASE.trade_list(pt["inventory"])[0]
                                   / QUANTITY), 2)}
    for l, pt in zip(LAMBDAS, points)}
metrics["twap_E_bp"] = round(float(bp(points[0]["mean"])), 3)
metrics["twap_sd_bp"] = round(float(bp(points[0]["sd"])), 3)
metrics["base_E_bp"] = round(float(bp(points[3]["mean"])), 3)
metrics["base_sd_bp"] = round(float(bp(points[3]["sd"])), 3)
metrics["block_E_bp"] = round(float(bp(block_mean)), 3)
metrics["kappa_base"] = round(points[3]["kappa"], 5)
metrics["permanent_bp"] = round(float(bp(0.5 * GAMMA * QUANTITY ** 2)), 3)
metrics["fixed_bp"] = round(float(bp(FIXED * QUANTITY)), 3)


def grad_residual(p, x, rel_step=1e-5):
    h = rel_step * p.quantity
    worst, scale = 0.0, abs(p.objective(x))
    for k in range(1, p.intervals):
        if x[k] <= 2 * h:
            continue
        up, dn = x.copy(), x.copy()
        up[k] += h
        dn[k] -= h
        grad = (p.objective(up) - p.objective(dn)) / (2 * h)
        worst = max(worst, abs(grad) * p.quantity / scale)
    return float(worst)


x_base = points[3]["inventory"]
metrics["foc_residual"] = grad_residual(BASE, x_base)
metrics["analytic_max_gap"] = float(np.max(np.abs(x_base - BASE.analytic())))

draws = BASE.simulate(x_base, paths=200_000, seed=SEED)
mean_exact, var_exact = BASE.moments(x_base)
metrics["mc_mean_bp"] = round(float(bp(draws.mean())), 3)
metrics["mc_sd_bp"] = round(float(bp(draws.std(ddof=1))), 3)
metrics["mc_mean_se_bp"] = round(
    float(bp(draws.std(ddof=1) / np.sqrt(draws.size))), 3)
metrics["exact_mean_bp"] = round(float(bp(mean_exact)), 3)
metrics["exact_sd_bp"] = round(float(bp(np.sqrt(var_exact))), 3)
metrics["mc_sd_ratio"] = round(float(draws.std(ddof=1) / np.sqrt(var_exact)), 5)

# Closed-form moments of the optimal schedule (geometric approximation).
def closed_form(p, lam):
    kappa = np.arccosh(1.0 + lam * p.volatility ** 2 * p.tau ** 2
                       / (2.0 * p.eta_effective))
    r = np.exp(-kappa)
    n = p.intervals
    mean = (0.5 * p.permanent * p.quantity ** 2 + p.fixed_cost * p.quantity
            + (p.eta_effective / p.tau) * p.quantity ** 2
            * (1 - r) * (1 - r ** (2 * n)) / (1 + r))
    var = (p.volatility ** 2 * p.tau * p.quantity ** 2 * r ** 2
           * (1 - r ** (2 * (n - 1))) / (1 - r ** 2))
    return float(mean), float(var)


cf_rows, cf_metrics = [], {}
for lam in (1e-7, 1e-6, 5e-6):
    p = problem(risk_aversion=lam)
    m, v = p.moments(p.optimal())
    cm, cv = closed_form(p, lam)
    cf_rows.append([f"{lam / 1e-6:.1f}",
                    f"{float(bp(cm)):.2f}", f"{float(bp(m)):.2f}",
                    f"{float(bp(np.sqrt(cv))):.2f}",
                    f"{float(bp(np.sqrt(v))):.2f}"])
    cf_metrics[f"lam_{lam / 1e-6:.1f}"] = {
        "E_closed_bp": round(float(bp(cm)), 3),
        "E_computed_bp": round(float(bp(m)), 3),
        "sd_closed_bp": round(float(bp(np.sqrt(cv))), 3),
        "sd_computed_bp": round(float(bp(np.sqrt(v))), 3)}
table("closedform", ["$\\lambda/10^{-6}$", "$E$ closed (bp)",
                     "$E$ computed (bp)", "SD closed (bp)",
                     "SD computed (bp)"], cf_rows, "lrrrr")
metrics["closed_form"] = cf_metrics

# --------------------------------------------------------------------------- #
# C39-SENS-01: volatility and liquidity
# --------------------------------------------------------------------------- #
sens_rows, sens_metrics = [], {}
for sigma in (1.0, 2.0, 3.0):
    for eta in (5e-7, 1e-6, 2e-6):
        p = problem(volatility=sigma, temporary=eta)
        x = p.optimal()
        mean, var = p.moments(x)
        twap = p.moments(p.twap())[0]
        sens_rows.append([f"{sigma:.0f}", f"{eta * 1e6:.1f}",
                          f"{float(bp(mean)):.2f}",
                          f"{float(bp(np.sqrt(var))):.2f}",
                          f"{100 * p.trade_list(x)[0] / QUANTITY:.1f}",
                          f"{mean / twap:.2f}"])
        sens_metrics[f"s{int(sigma)}_e{int(eta * 1e6)}"] = {
            "E_bp": round(float(bp(mean)), 3),
            "sd_bp": round(float(bp(np.sqrt(var))), 3),
            "vs_twap": round(float(mean / twap), 3)}
table("sensitivity", ["$\\sigma$", "$\\eta/10^{-6}$", "$E$ (bp)", "SD (bp)",
                      "First (\\%)", "$E/E_{\\mathrm{TWAP}}$"], sens_rows,
      "rrrrrr")
metrics["sensitivity"] = sens_metrics

# Local elasticities of the expected cost at the base point.
def cost_at(**over):
    p = problem(**over)
    return p.moments(p.optimal())[0]


def elasticity(**over):
    up = cost_at(**{k: v * 1.01 for k, v in over.items()})
    dn = cost_at(**{k: v * 0.99 for k, v in over.items()})
    return float((up - dn) / (2 * 0.01) / cost_at())


metrics["elasticity"] = {
    "sigma": elasticity(volatility=SIGMA),
    "eta": elasticity(temporary=ETA),
    "lambda": elasticity(risk_aversion=LAM)}

# --------------------------------------------------------------------------- #
# C39-URGENCY-01: the horizon as the urgency control
# --------------------------------------------------------------------------- #
urgency_rows, urg_metrics = [], {}
for horizon in (0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
    p = problem(horizon=horizon, intervals=int(round(20 * horizon)))
    x = p.optimal()
    mean, var = p.moments(x)
    twap_mean = p.moments(p.twap())[0]
    urgency_rows.append([f"{horizon:g}", f"{p.kappa() * horizon:.2f}",
                         f"{float(bp(mean)):.1f}",
                         f"{float(bp(np.sqrt(var))):.1f}",
                         f"{float(bp(twap_mean)):.1f}",
                         f"{100 * p.trade_list(x)[0] / QUANTITY:.1f}"])
    urg_metrics[f"T_{horizon:g}"] = {
        "E_bp": round(float(bp(mean)), 2),
        "sd_bp": round(float(bp(np.sqrt(var))), 2),
        "twap_E_bp": round(float(bp(twap_mean)), 2),
        "kappaT": round(float(p.kappa() * horizon), 3),
        "first_pct": round(100 * float(p.trade_list(x)[0] / QUANTITY), 2)}
table("urgency", ["$T$ (days)", "$\\kappa T$", "$E$ (bp)", "SD (bp)",
                  "$E_{\\mathrm{TWAP}}$ (bp)", "First (\\%)"], urgency_rows,
      "rrrrrr")
metrics["urgency"] = urg_metrics

# --------------------------------------------------------------------------- #
# C39-VOLUME-01: volume-profile schedules and forecast error
# --------------------------------------------------------------------------- #
u = np.linspace(-1.0, 1.0, INTERVALS)
profile = 0.6 + 1.4 * u ** 2
profile = profile / profile.mean() * VOLUME
eta_path = ETA * VOLUME / profile

schedules = {"TWAP": BASE.twap(), "VWAP": BASE.volume_schedule(profile),
             "Almgren--Chriss": BASE.optimal()}
realised = profile.copy()
realised[3 * INTERVALS // 4:] *= 0.5          # the close trades half as much
eta_realised = ETA * VOLUME / realised

vol_rows = []
for name, x in schedules.items():
    mean, var = BASE.moments(x, eta_path=eta_path)
    mean_r, _ = BASE.moments(x, eta_path=eta_realised)
    vol_rows.append([name, f"{float(bp(mean)):.2f}",
                     f"{float(bp(np.sqrt(var))):.2f}",
                     f"{float(bp(mean_r)):.2f}",
                     f"{100 * (mean_r / mean - 1):+.1f}"])
table("volume", ["Schedule", "$E$ correct (bp)", "SD (bp)",
                 "$E$ mis-forecast (bp)", "Penalty (\\%)"], vol_rows, "lrrrr")
metrics["volume"] = {r[0]: {"E_bp": r[1], "sd_bp": r[2], "E_mis_bp": r[3],
                            "penalty_pct": r[4]} for r in vol_rows}
metrics["volume_peak_ratio"] = round(float(profile.max() / profile.min()), 3)

# --------------------------------------------------------------------------- #
# C39-ADAPT-01: a liquidity shock and the value of reoptimisation
# --------------------------------------------------------------------------- #
ADAPT_LAM = 1e-7
p_adapt = problem(risk_aversion=ADAPT_LAM)
shock_factor = 2.0
eta_shock = np.full(INTERVALS, ETA)


def shock_paths(k_shock):
    """Static schedule, and the schedule reoptimised at the shock."""
    eta = eta_shock.copy()
    eta[k_shock:] *= shock_factor
    static = p_adapt.optimal()
    left = float(static[k_shock])
    tail = ExecutionProblem(quantity=left,
                            horizon=HORIZON - k_shock * p_adapt.tau,
                            intervals=INTERVALS - k_shock, volatility=SIGMA,
                            temporary=ETA * shock_factor, permanent=GAMMA,
                            risk_aversion=ADAPT_LAM, fixed_cost=FIXED)
    adaptive = static.copy()
    adaptive[k_shock:] = tail.optimal()
    return eta, static, adaptive, left


adapt_rows, adapt_metrics = [], {}
adapt_curves = {}
for k_shock in (10, 25):
    eta, static, adaptive, left = shock_paths(k_shock)
    static_E = p_adapt.moments(static, eta_path=eta)[0]
    adapt_E = p_adapt.moments(adaptive, eta_path=eta)[0]
    static_sd = np.sqrt(p_adapt.moments(static, eta_path=eta)[1])
    adapt_sd = np.sqrt(p_adapt.moments(adaptive, eta_path=eta)[1])
    adapt_rows.append([f"{k_shock * p_adapt.tau:g}",
                       f"{100 * left / QUANTITY:.1f}",
                       f"{float(bp(static_E)):.2f}",
                       f"{float(bp(adapt_E)):.2f}",
                       f"{float(bp(static_E - adapt_E)):.2f}",
                       f"{100 * (1 - adapt_E / static_E):.1f}"])
    adapt_metrics[f"shock_day_{k_shock * p_adapt.tau:g}"] = {
        "remaining_pct": round(100 * left / QUANTITY, 2),
        "static_E_bp": round(float(bp(static_E)), 3),
        "adapt_E_bp": round(float(bp(adapt_E)), 3),
        "gain_bp": round(float(bp(static_E - adapt_E)), 3),
        "gain_pct": round(100 * float(1 - adapt_E / static_E), 3),
        "static_sd_bp": round(float(bp(static_sd)), 3),
        "adapt_sd_bp": round(float(bp(adapt_sd)), 3)}
    adapt_curves[k_shock] = (static, adaptive)
table("adapt", ["Day", "Left (\\%)", "Static (bp)", "Reoptimized (bp)",
                "Gain (bp)", "Gain (\\%)"], adapt_rows, "rrrrrr")
metrics["adapt"] = adapt_metrics
metrics["adapt_lambda"] = ADAPT_LAM
metrics["adapt_shock_factor"] = shock_factor

twap_E = p_adapt.moments(p_adapt.twap(),
                         eta_path=shock_paths(10)[0])[0]
metrics["adapt_twap_E_bp"] = round(float(bp(twap_E)), 3)

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(4.3, 2.9))
sds = [float(bp(p["sd"])) for p in points]
es = [float(bp(p["mean"])) for p in points]
ax.plot(sds, es, "o-", color=BLUE, ms=3.5)
ax.annotate("TWAP\n$\\lambda=0$", (sds[0], es[0]), textcoords="offset points",
            xytext=(-6, 6), fontsize=7, ha="right")
ax.text(0.98, 0.93, "block ($\\lambda\\to\\infty$):\n1001 bp, SD 0",
        transform=ax.transAxes, fontsize=7, ha="right", va="top")
ax.set_xlabel("Standard deviation of cost (bp)")
ax.set_ylabel("Expected cost (bp)")
fig.tight_layout()
plot_save(fig, "frontier")

fig, ax = plt.subplots(figsize=(4.5, 2.9))
t = np.arange(INTERVALS + 1) * BASE.tau
for lam, style, colour in ((0.0, "-", BLUE), (1e-7, "--", ORANGE),
                           (1e-6, "-.", GREEN), (5e-6, ":", RED)):
    p = problem(risk_aversion=lam)
    ax.plot(t, 100 * p.optimal() / QUANTITY, style, color=colour,
            label=f"$\\lambda/10^{{-6}}={lam / 1e-6:g}$")
ax.set_xlabel("Time (days)")
ax.set_ylabel("Inventory (%)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "paths")

fig, ax = plt.subplots(figsize=(4.5, 2.9))
centres = (np.arange(INTERVALS) + 0.5) * BASE.tau
ax.bar(centres, profile / 1e6, width=0.9 * BASE.tau, color=GREY, alpha=0.40,
       label="Volume (m shares)")
ax2 = ax.twinx()
for name, colour in (("TWAP", BLUE), ("VWAP", ORANGE),
                     ("Almgren--Chriss", RED)):
    n = BASE.trade_list(schedules[name])
    ax2.plot(centres, 100 * n / QUANTITY, "-", color=colour, lw=1.4,
             label=name.replace("--", "–"))
ax2.set_ylim(0.0, 21.0)
ax.set_xlabel("Time (days)")
ax.set_ylabel("Interval volume (m shares)")
ax2.set_ylabel("Traded (% of order)")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, ncol=2,
          loc="lower center", bbox_to_anchor=(0.5, 1.01))
fig.tight_layout()
plot_save(fig, "volume")

fig, ax = plt.subplots(figsize=(4.5, 2.9))
t_adapt = np.arange(INTERVALS + 1) * p_adapt.tau
static, adaptive = adapt_curves[10]
ax.plot(t_adapt, 100 * static / QUANTITY, "-", color=BLUE, label="Static")
ax.plot(t_adapt, 100 * adaptive / QUANTITY, "--", color=ORANGE,
        label="Reoptimized")
ax.axvline(10 * p_adapt.tau, color=RED, lw=0.8, ls=":")
ax.annotate("impact doubles", (10 * p_adapt.tau + 0.1, 70), fontsize=7,
            color=RED)
ax.set_xlabel("Time (days)")
ax.set_ylabel("Inventory (%)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "adapt")

fig, ax = plt.subplots(figsize=(4.3, 2.9))
Ts = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
E_opt = [urg_metrics[f"T_{T:g}"]["E_bp"] for T in Ts]
E_twap = [urg_metrics[f"T_{T:g}"]["twap_E_bp"] for T in Ts]
ax.loglog(Ts, E_twap, "o--", color=GREY, ms=3, label="TWAP")
ax.loglog(Ts, E_opt, "o-", color=BLUE, ms=3.5, label="Optimal")
ax.set_xlabel("Horizon $T$ (days)")
ax.set_ylabel("Expected cost (bp)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "urgency")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 39,
    "experiments": ["C39-FRONTIER-01", "C39-SENS-01", "C39-URGENCY-01",
                    "C39-VOLUME-01", "C39-ADAPT-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "seed": SEED,
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch39/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch39/run.py",
                         ROOT / "research/experiments/ch39/protocol.md",
                         ROOT / "evoquant/python/evoquant/execution/schedule.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(metrics, indent=2, sort_keys=True))
