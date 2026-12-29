"""Execute the prespecified Chapter 38 transaction-cost studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch38/run.py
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

from evoquant.execution.costs import (ImplementationShortfall, PowerLawCostModel,
                                      calibrate_impact, capacity_aum,
                                      net_alpha_bp, participation_for_aum)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

SEED = 380000
PRICE = 100.0
SIGMA_D_BP = 150.0          # daily return volatility, bp
DAY_MIN = 390.0             # minutes in the trading day
ADV = 2.0e6                 # average daily volume, shares
HALF_SPREAD_BP = 2.5        # quoted half-spread, bp
FEE_BP = 0.8                # commissions and fees, bp of traded notional
ETA, DELTA = 0.5, 0.5       # true impact coefficients of the simulator
ADVERSE_DRIFT = 0.15        # fraction of the delay volatility, signal decay
SIGMA_MIN = SIGMA_D_BP * 1e-4 / np.sqrt(DAY_MIN)   # return per sqrt(minute)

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


def ols(y, x):
    """Simple regression with intercept; returns slope, se, intercept, r2."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = y.size
    slope = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
    intercept = float(y.mean() - slope * x.mean())
    resid = y - intercept - slope * x
    s2 = float(resid @ resid / (n - 2))
    se = float(np.sqrt(s2 / (np.var(x, ddof=1) * (n - 1))))
    r2 = float(np.corrcoef(y, x)[0, 1] ** 2)
    return slope, se, intercept, r2


def ols_multi(y, X):
    """OLS with an explicit design matrix (first column ones)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, float(np.sqrt(np.mean(resid ** 2)))


# --------------------------------------------------------------------------- #
# C38-IS-01: implementation shortfall decomposition
# --------------------------------------------------------------------------- #
def blotter(rng, kind, n=300):
    rows = []
    for _ in range(n):
        side = "buy" if rng.random() < 0.5 else "sell"
        s = 1.0 if side == "buy" else -1.0
        p_d = PRICE * (1.0 + rng.normal(0.0, 0.02))
        delay = rng.uniform(2.0, 60.0)
        drift = ADVERSE_DRIFT * SIGMA_MIN * np.sqrt(delay)
        p_a = p_d * (1.0 + s * drift + SIGMA_MIN * np.sqrt(delay) * rng.normal())
        size = float(np.exp(rng.normal(np.log(20_000.0), 0.8)))
        sigma_rest = SIGMA_MIN * np.sqrt(max(DAY_MIN - delay, 1.0))
        z = rng.normal()
        p_t = p_a * (1.0 + sigma_rest * z)

        if kind == "patient":
            nu = rng.normal()
            filled = (s * z + nu) < 0.0
            fills = []
            if filled:
                px = p_a * (1.0 - s * HALF_SPREAD_BP * 1e-4)
                fills = [(px, size)]
        else:
            slices = [size] if kind == "immediate" else [size / 5.0] * 5
            fills, cum = [], 0.0
            for i, qty in enumerate(slices):
                cum += qty
                impact_bp = ETA * SIGMA_D_BP * (cum / ADV) ** DELTA
                # Every share crosses the spread, so the spread is charged on
                # every slice; the impact is charged on the cumulative size.
                px = p_a * (1.0 + s * (HALF_SPREAD_BP + impact_bp) * 1e-4)
                fills.append((px, qty))
        traded = sum(p * q for p, q in fills)
        order = ImplementationShortfall(
            side=side, decision_price=p_d, arrival_price=p_a, final_price=p_t,
            target_quantity=size, fills=fills, fees=FEE_BP * 1e-4 * traded)
        rows.append(order)
    return rows


is_rows, is_metrics, is_detail = [], [], {}
rng = np.random.default_rng(SEED)
for kind, label in (("immediate", "Immediate"), ("worked", "Worked"),
                    ("patient", "Patient")):
    orders = blotter(rng, kind)
    parts = np.array([[o.parts_bp()[k] for k in
                       ("delay", "execution", "opportunity", "fixed")]
                      for o in orders])
    totals = np.array([o.total_bp() for o in orders])
    worst = max(abs(o.reconcile()) for o in orders)
    mean_parts = parts.mean(axis=0)
    is_rows.append([label] + [f"{v:.1f}" for v in mean_parts]
                   + [f"{totals.mean():.1f}", f"{totals.std(ddof=1):.1f}"])
    is_detail[kind] = {"mean_parts": mean_parts.tolist(),
                       "mean_total": float(totals.mean()),
                       "sd_total": float(totals.std(ddof=1)),
                       "sd_execution": float(parts[:, 1].std(ddof=1)),
                       "worst_reconcile": float(worst),
                       "fill_rate": float(np.mean([o.executed_quantity > 0
                                                   for o in orders]))}
table("is", ["Class", "Delay", "Execution", "Opportunity", "Fixed",
             "Total", "SD of total"], is_rows, "lrrrrrr")
metrics["is"] = {k: {"total_bp": round(v["mean_total"], 2),
                     "sd_bp": round(v["sd_total"], 2),
                     "sd_execution_bp": round(v["sd_execution"], 2),
                     "opportunity_bp": round(v["mean_parts"][2], 2),
                     "execution_bp": round(v["mean_parts"][1], 2),
                     "fill_rate": round(v["fill_rate"], 3)}
                 for k, v in is_detail.items()}
metrics["is_identity_max_error"] = max(v["worst_reconcile"]
                                       for v in is_detail.values())

# Selection identity check: E[Z 1{Z > c}] = phi(c) for a standard normal.
z_draws = np.random.default_rng(SEED + 1).normal(size=400_000)
sel_rows = []
for c in (0.0, 0.5, 1.0):
    empirical = float(np.mean(z_draws * (z_draws > c)))
    analytic = float(np.exp(-0.5 * c * c) / np.sqrt(2.0 * np.pi))
    sel_rows.append([f"{c:.1f}", f"{analytic:.4f}", f"{empirical:.4f}",
                     f"{empirical - analytic:+.4f}"])
table("selection", ["Threshold $c$", "$\\varphi(c)$", "Simulated",
                    "Error"], sel_rows, "rrrr")
metrics["selection_error_max"] = max(abs(float(r[3])) for r in sel_rows)

# --------------------------------------------------------------------------- #
# C38-IMPACT-01: calibration and specification error
# --------------------------------------------------------------------------- #
cal_rng = np.random.default_rng(SEED + 10)
n_fit, n_test = 600, 200


def draw_impact(n, rng):
    p = np.exp(rng.uniform(np.log(0.002), np.log(0.25), n))
    sigma = np.exp(rng.uniform(np.log(60.0), np.log(320.0), n))
    clean = 0.55 * sigma * p ** 0.5
    y = clean * np.exp(rng.normal(0.0, 0.3, n))
    return p, sigma, y


p_fit, s_fit, y_fit = draw_impact(n_fit, cal_rng)
p_test, s_test, y_test = draw_impact(n_test, cal_rng)

free = calibrate_impact(p_fit, s_fit, y_fit)
fixed = calibrate_impact(p_fit, s_fit, y_fit, delta=0.5)
pred_free = free["eta"] * s_test * p_test ** free["delta"]
pred_fixed = fixed["eta"] * s_test * p_test ** 0.5
beta_lin, _ = ols_multi(y_fit, np.column_stack([np.ones(n_fit), p_fit]))
pred_lin = beta_lin[0] + beta_lin[1] * p_test
# The same line with intercept and slope scaled by volatility, which separates
# the error of the wrong exponent from the error of leaving volatility out.
beta_scaled, _ = ols_multi(y_fit, np.column_stack([s_fit, s_fit * p_fit]))
pred_scaled = s_test * (beta_scaled[0] + beta_scaled[1] * p_test)

rmse = lambda pred: float(np.sqrt(np.mean((y_test - pred) ** 2)))
imp_rows = []
imp_rows.append(["Free power law", f"{free['eta']:.3f}",
                 f"{free['delta']:.4f}", f"{free['r2']:.3f}",
                 f"{rmse(pred_free):.2f}"])
imp_rows.append(["Imposed $\\delta=1/2$", f"{fixed['eta']:.3f}", "0.5000",
                 "--", f"{rmse(pred_fixed):.2f}"])
imp_rows.append(["Linear in $p$", f"{beta_lin[1]:.1f} (slope)", "1.0000",
                 "--", f"{rmse(pred_lin):.2f}"])
imp_rows.append(["Linear in $p$, scaled by $\\sigma$",
                 f"{beta_scaled[1]:.3f} (slope)", "1.0000",
                 "--", f"{rmse(pred_scaled):.2f}"])
table("impact", ["Specification", "$\\hat\\eta$", "$\\hat\\delta$",
                 "$R^2$ (log)", "Out-of-sample RMSE (bp)"], imp_rows,
      "lrrrr")
metrics.update({"impact_eta_free": round(free["eta"], 3),
                "impact_delta_free": round(free["delta"], 4),
                "impact_eta_fixed": round(fixed["eta"], 3),
                "impact_r2": round(free["r2"], 3),
                "impact_rmse_free": round(rmse(pred_free), 2),
                "impact_rmse_fixed": round(rmse(pred_fixed), 2),
                "impact_rmse_linear": round(rmse(pred_lin), 2),
                "impact_rmse_linear_scaled": round(rmse(pred_scaled), 2),
                "impact_noise_sd": 0.3})

# Impact grid: the model's cost surface, and the effect of slicing.
PARTICIPATIONS = (0.001, 0.01, 0.05, 0.25)
SLICES = 5
slice_factor = float(np.mean([(i / SLICES) ** DELTA for i in range(1, SLICES + 1)]))
grid_rows = []
for p in PARTICIPATIONS:
    cells = [f"{ETA * s * p ** DELTA:.1f}" for s in (60.0, 150.0, 300.0)]
    grid_rows.append([f"{100 * p:.1f}"] + cells
                     + [f"{slice_factor * ETA * 150.0 * p ** DELTA:.1f}"])
table("impactgrid", ["Participation (\\%)", "$\\sigma=60$", "$\\sigma=150$",
                     "$\\sigma=300$", "Five slices at $\\sigma=150$"],
      grid_rows, "rrrrr")
metrics["slicing_factor"] = round(slice_factor, 4)
metrics["impactgrid"] = {
    f"p_{int(1000 * p)}": round(float(ETA * SIGMA_D_BP * p ** DELTA), 2)
    for p in PARTICIPATIONS}

# --------------------------------------------------------------------------- #
# C38-CAPACITY-01: gross-to-net and capacity
# --------------------------------------------------------------------------- #
model = PowerLawCostModel(c_bp=HALF_SPREAD_BP + FEE_BP, eta=ETA, delta=DELTA)
ALPHA_BP = 400.0
ADV_CURRENCY = ADV * PRICE
REBALANCES, DAYS = 252.0, 1.0
CAP = 0.25
cap_rows = []
for turnover in (1.0, 3.0, 10.0):
    res = capacity_aum(ALPHA_BP, model, turnover, REBALANCES, DAYS,
                       ADV_CURRENCY, SIGMA_D_BP, participation_cap=CAP)
    net1 = net_alpha_bp(ALPHA_BP, model, 1e9, turnover, REBALANCES, DAYS,
                        ADV_CURRENCY, SIGMA_D_BP)
    net5 = net_alpha_bp(ALPHA_BP, model, 5e9, turnover, REBALANCES, DAYS,
                        ADV_CURRENCY, SIGMA_D_BP)
    cap_rows.append([f"{turnover:.0f}", f"{res['capacity'] / 1e9:.2f}",
                     f"{100 * res['participation']:.1f}"
                     if res["binding"] == "alpha"
                     else f"{100 * res['participation']:.0f} (cap)",
                     f"{net1:.0f}", f"{net5:.0f}",
                     "alpha" if res["binding"] == "alpha" else "cap"])
table("capacity", ["Turnover", "$A^{*}$ (\\$bn)", "$p^{*}$ (\\%)",
                   "$\\alpha$ at \\$1bn", "$\\alpha$ at \\$5bn", "Binding"],
      cap_rows, "rrrrrl")
metrics["capacity"] = {f"turnover_{int(r[0])}": {"aum_bn": float(r[1]),
                                                 "net_1bn": float(r[3]),
                                                 "net_5bn": float(r[4]),
                                                 "binding": r[5]}
                       for r in cap_rows}

# Net Sharpe of the high-turnover strategy by capital.
SIGMA_STRAT_BP = 800.0
sharpe_rows, sharpe_metrics = [], {}
for capital in (1e8, 5e8, 1e9, 2e9):
    net = net_alpha_bp(ALPHA_BP, model, capital, 10.0, REBALANCES, DAYS,
                       ADV_CURRENCY, SIGMA_D_BP)
    p = participation_for_aum(capital, 10.0, REBALANCES, DAYS, ADV_CURRENCY)
    sharpe_rows.append([f"{capital / 1e9:.1f}", f"{100 * p:.1f}",
                        f"{net:.0f}", f"{net / SIGMA_STRAT_BP:.2f}"])
    sharpe_metrics[f"aum_{capital / 1e9:.1f}bn"] = round(net / SIGMA_STRAT_BP, 3)
table("sharpe", ["Capital (\\$bn)", "Participation (\\%)", "Net $\\alpha$ (bp)",
                 "Net Sharpe"], sharpe_rows, "rrrr")
metrics["sharpe"] = sharpe_metrics
metrics["sharpe_participation_at_2bn"] = round(
    100 * participation_for_aum(2e9, 10.0, REBALANCES, DAYS, ADV_CURRENCY), 1)

# --------------------------------------------------------------------------- #
# C38-SLIP-01: delay cost distribution
# --------------------------------------------------------------------------- #
slip_rng = np.random.default_rng(SEED + 20)
slip_rows = []
slip_metrics = {}
for sigma_bp in (60.0, 150.0, 300.0):
    for minutes in (5.0, 30.0, 120.0):
        share = minutes / DAY_MIN
        sd_analytic = sigma_bp * np.sqrt(share)
        draws = sigma_bp * np.sqrt(share) * slip_rng.normal(size=20_000)
        slip_rows.append([f"{sigma_bp:.0f}", f"{minutes:.0f}",
                          f"{sd_analytic:.1f}",
                          f"{np.mean(np.abs(draws)):.1f}",
                          f"{np.percentile(np.abs(draws), 95):.1f}"])
        slip_metrics[f"{int(sigma_bp)}_{int(minutes)}"] = {
            "sd": round(float(sd_analytic), 2),
            "mean_abs": round(float(np.mean(np.abs(draws))), 2),
            "p95": round(float(np.percentile(np.abs(draws), 95)), 2)}
table("slippage", ["$\\sigma$ (bp/day)", "Delay (min)", "SD (bp)",
                   "Mean $|$slippage$|$ (bp)", "$P_{95}$ (bp)"],
      slip_rows, "rrrrr")
metrics["slippage"] = slip_metrics
metrics["breakeven_delay_150bp"] = round(
    DAY_MIN * (100.0 / SIGMA_D_BP) ** 2, 1)

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
labels = ["Immediate", "Worked", "Patient"]
components = ["Delay", "Execution", "Opportunity", "Fixed"]
data = np.array([is_detail[k]["mean_parts"] for k in
                 ("immediate", "worked", "patient")])
fig, ax = plt.subplots(figsize=(4.2, 2.9))
bottom = np.zeros(len(labels))
colors = [BLUE, ORANGE, GREEN, GREY]
for j, name in enumerate(components):
    ax.bar(labels, data[:, j], bottom=bottom, color=colors[j], label=name,
           width=0.6)
    bottom += data[:, j]
ax.axhline(0.0, color="black", lw=0.6)
ax.set_ylabel("Cost (bp)")
ax.legend(frameon=False, fontsize=7, ncol=2)
fig.tight_layout()
plot_save(fig, "shortfall")

fig, ax = plt.subplots(figsize=(4.4, 2.9))
ax.loglog(p_fit, y_fit / s_fit, ".", color=BLUE, ms=2.5, alpha=0.6,
          label="Executions")
grid = np.logspace(np.log10(0.002), np.log10(0.25), 60)
ax.loglog(grid, free["eta"] * grid ** free["delta"], "-", color=RED,
          label=f"Free ($\\delta={free['delta']:.2f}$)")
ax.loglog(grid, fixed["eta"] * grid ** 0.5, "--", color=GREEN,
          label="Imposed $\\delta=1/2$")
ax.set_xlabel("Participation $p=Q/V$")
ax.set_ylabel("Impact / $\\sigma$")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "impact")

fig, ax = plt.subplots(figsize=(4.4, 2.9))
for turnover, style in ((1.0, "-"), (3.0, "--"), (10.0, ":")):
    colour = BLUE if turnover == 1.0 else (ORANGE if turnover == 3.0 else RED)
    # Plot only the feasible region: participation at or below the 25% cap.
    aum_cap = CAP * REBALANCES * DAYS * ADV_CURRENCY / turnover
    grid_aum = np.logspace(8, np.log10(aum_cap), 160)
    net = np.array([net_alpha_bp(ALPHA_BP, model, a, turnover, REBALANCES,
                                 DAYS, ADV_CURRENCY, SIGMA_D_BP)
                    for a in grid_aum])
    ax.semilogx(grid_aum / 1e9, net, style, color=colour,
                label=f"Turnover {turnover:.0f}x")
    ax.plot([aum_cap / 1e9], [net[-1]], "o", color=colour, ms=3)
ax.axhline(0.0, color="black", lw=0.6)
ax.set_ylim(-120, 450)
ax.set_xlabel("Capital (\\$bn)")
ax.set_ylabel("Net $\\alpha$ (bp/yr)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "capacity")

fig, ax = plt.subplots(figsize=(4.2, 2.9))
minutes = np.linspace(1.0, 180.0, 120)
for sigma_bp in (60.0, 150.0, 300.0):
    ax.plot(minutes, sigma_bp * np.sqrt(minutes / DAY_MIN), "-",
            color=BLUE if sigma_bp == 60 else
            (ORANGE if sigma_bp == 150 else RED),
            label=f"$\\sigma={sigma_bp:.0f}$ bp/day")
ax.set_xlabel("Delay (minutes)")
ax.set_ylabel("SD of delay cost (bp)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "slippage")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 38,
    "experiments": ["C38-IS-01", "C38-IMPACT-01", "C38-CAPACITY-01",
                    "C38-SLIP-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "seed": SEED,
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch38/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch38/run.py",
                         ROOT / "research/experiments/ch38/protocol.md",
                         ROOT / "evoquant/python/evoquant/execution/costs.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(metrics, indent=2, sort_keys=True))
