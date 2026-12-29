"""Execute the prespecified Chapter 23 synthetic studies and generate artifacts.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch23/run.py

Design and thresholds are fixed in protocol.md. Every table and figure in the
chapter is emitted here; no numerical value in the manuscript is typed by hand.
"""
from pathlib import Path
import csv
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
from scipy.stats import t as student_t

from evoquant.pricing.rates import (bond_price, bond_risk, bootstrap_zero_curve,
                                   cir_quasi_mle, cir_simulate, cir_yield,
                                   cir_zero_price, fit_nelson_siegel,
                                   fit_svensson, hull_white_zero_price,
                                   nelson_siegel, par_coupon, svensson,
                                   vasicek_ols, vasicek_simulate, vasicek_yield,
                                   vasicek_zero_price)
from evoquant.pricing.credit import (cds_par_spread, implied_hazard_rate,
                                     merton_credit, merton_spread_curve)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

# --------------------------------------------------------------------------- #
# Shared objects
# --------------------------------------------------------------------------- #
SV = dict(beta0=0.045, beta1=-0.022, beta2=-0.012, beta3=0.018,
          lambda1=1.2, lambda2=6.0)
PILLARS = np.arange(1.0, 11.0)
GRID = np.arange(0.5, 30.0 + 1e-9, 0.25)


def svensson_forward(tau, p=SV):
    """Instantaneous forward f(0,tau) = y(tau) + tau * y'(tau), analytically."""
    tau = np.asarray(tau, dtype=float)

    def loadings(x):
        x = np.asarray(x, dtype=float)
        small = np.abs(x) < 1e-8
        xs = np.where(small, 1.0, x)
        s = np.where(small, 1.0 - 0.5 * x, (1 - np.exp(-xs)) / xs)
        ds = np.where(small, -0.5, (np.exp(-xs) * (1 + xs) - 1) / xs ** 2)
        c = s - np.exp(-xs)
        dc = ds + np.exp(-xs)
        return s, c, ds, dc

    s1, c1, ds1, dc1 = loadings(tau / p["lambda1"])
    _, c2, _, dc2 = loadings(tau / p["lambda2"])
    y = p["beta0"] + p["beta1"] * s1 + p["beta2"] * c1 + p["beta3"] * c2
    slope = (p["beta1"] * ds1 + p["beta2"] * dc1) / p["lambda1"] \
        + p["beta3"] * dc2 / p["lambda2"]
    return y, y + tau * slope


TRUE_ZERO_PILLARS = svensson(PILLARS, SV["beta0"], SV["beta1"], SV["beta2"],
                             SV["beta3"], SV["lambda1"], SV["lambda2"])
PAR_COUPONS = np.array([par_coupon(PILLARS[:i + 1], TRUE_ZERO_PILLARS[:i + 1])
                        for i in range(PILLARS.size)])
TRUE_GRID, TRUE_FWD = svensson_forward(GRID)


def csvwrite(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(name, headers, rows, fmt="lrrrrr"):
    text = "\\begin{tabular}{" + fmt + "}\\toprule\n"
    text += " & ".join(headers) + " \\\\\n\\midrule\n"
    text += "\n".join(" & ".join(map(str, row)) + " \\\\" for row in rows)
    text += "\n\\bottomrule\\end{tabular}\n"
    (OUT / (name + ".tex")).write_text(text)


def plot_save(fig, name):
    fig.savefig(OUT / (name + ".pdf"),
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def bp(x):
    return 1e4 * np.asarray(x, dtype=float)


def bp_par(x):
    """Basis points of par for a currency amount on a face-100 bond."""
    return 1e4 * np.asarray(x, dtype=float) / 100.0


def stats(values):
    v = np.asarray(values, dtype=float)
    n = v.size
    lo, hi = student_t.interval(0.95, n - 1, loc=v.mean(),
                                scale=v.std(ddof=1) / np.sqrt(n))
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)),
                rmse=float(np.sqrt(np.mean((v - np.mean(v)) ** 2))),
                ci_lo=float(lo), ci_hi=float(hi), n=n)


metrics = {}

# --------------------------------------------------------------------------- #
# C23-CURVE-01
# --------------------------------------------------------------------------- #
boot = bootstrap_zero_curve(PILLARS, PAR_COUPONS)
boot_err = np.max(np.abs(boot - TRUE_ZERO_PILLARS))
repricing = []
for i in range(PILLARS.size):
    cfs = np.r_[np.full(i, PAR_COUPONS[i]), 1 + PAR_COUPONS[i]]
    repricing.append(bond_price(PILLARS[:i + 1], cfs, boot[:i + 1]) - 1.0)
metrics["curve_exact_boot_max_error_bp"] = float(bp(boot_err))
metrics["curve_exact_repricing_max_bp"] = float(bp(np.max(np.abs(repricing))))

NOISE_SD = 5e-5
REPS = 100
store = {k: [] for k in ("ns_in", "ns_out", "sv_in", "sv_out", "ns_10y",
                         "sv_10y", "lam_ns", "lam_sv",
                         "b0_ns", "b1_ns", "b2_ns")}
example = None
rng_master = np.random.default_rng(230100)
for rep in range(REPS):
    rng = np.random.default_rng(230100 + rep)
    noisy = PAR_COUPONS + NOISE_SD * rng.standard_normal(PILLARS.size)
    z = bootstrap_zero_curve(PILLARS, noisy)
    ns = fit_nelson_siegel(PILLARS, z)
    sv = fit_svensson(PILLARS, z)
    ns_curve = nelson_siegel(GRID, ns["beta0"], ns["beta1"], ns["beta2"],
                            ns["lambda"])
    sv_curve = svensson(GRID, sv["beta0"], sv["beta1"], sv["beta2"], sv["beta3"],
                        sv["lambda1"], sv["lambda2"])
    inside = GRID <= 10.0
    store["ns_in"].append(bp(np.sqrt(np.mean((ns_curve[inside] - TRUE_GRID[inside]) ** 2))))
    store["ns_out"].append(bp(np.sqrt(np.mean((ns_curve[~inside] - TRUE_GRID[~inside]) ** 2))))
    store["sv_in"].append(bp(np.sqrt(np.mean((sv_curve[inside] - TRUE_GRID[inside]) ** 2))))
    store["sv_out"].append(bp(np.sqrt(np.mean((sv_curve[~inside] - TRUE_GRID[~inside]) ** 2))))
    store["ns_10y"].append(bp(np.interp(10.0, GRID, ns_curve) -
                              np.interp(10.0, GRID, TRUE_GRID)))
    store["sv_10y"].append(bp(np.interp(10.0, GRID, sv_curve) -
                              np.interp(10.0, GRID, TRUE_GRID)))
    store["lam_ns"].append(ns["lambda"])
    store["lam_sv"].append(sv["lambda1"])
    store["b0_ns"].append(bp(ns["beta0"] - SV["beta0"]))
    store["b1_ns"].append(bp(ns["beta1"] - SV["beta1"]))
    store["b2_ns"].append(bp(ns["beta2"] - SV["beta2"]))
    if rep == 0:
        example = dict(z=z, ns=ns, sv=sv, ns_curve=ns_curve, sv_curve=sv_curve)

lam_bound_frac = float(np.mean([l < 0.0505 for l in store["lam_ns"]]))
rows = []
for label, key in [("Nelson--Siegel, inside pillars", "ns_in"),
                   ("Nelson--Siegel, 10--30 years", "ns_out"),
                   ("Svensson, inside pillars", "sv_in"),
                   ("Svensson, 10--30 years", "sv_out"),
                   ("Nelson--Siegel, 10-year error", "ns_10y"),
                   ("Svensson, 10-year error", "sv_10y")]:
    s = stats(store[key])
    rows.append([label, f"{s['mean']:.3f}", f"{s['sd']:.3f}",
                 f"{np.percentile(store[key], 5):.3f}",
                 f"{np.percentile(store[key], 95):.3f}"])
table("curve_noise", ["Fit and region (errors, bp)", "Mean", "SD", "P5", "P95"],
      rows, "lrrrr")
csvwrite("curve_noise.csv",
         [dict(metric=label, mean=stats(store[key])["mean"],
               sd=stats(store[key])["sd"], p5=float(np.percentile(store[key], 5)),
               p95=float(np.percentile(store[key], 95)))
          for label, key in [("ns_in", "ns_in"), ("ns_out", "ns_out"),
                             ("sv_in", "sv_in"), ("sv_out", "sv_out"),
                             ("ns_10y", "ns_10y"), ("sv_10y", "sv_10y")]])
metrics.update({
    "curve_noise_rep": int(REPS),
    "curve_noise_quote_sd_bp": float(bp(NOISE_SD)),
    "curve_ns_inside_rmse_bp": float(stats(store["ns_in"])["mean"]),
    "curve_ns_extrap_rmse_bp": float(stats(store["ns_out"])["mean"]),
    "curve_sv_inside_rmse_bp": float(stats(store["sv_in"])["mean"]),
    "curve_ns_10y_mean_bp": float(stats(store["ns_10y"])["mean"]),
    "curve_sv_10y_mean_bp": float(stats(store["sv_10y"])["mean"]),
    "curve_ns_lambda_at_bound_frac": lam_bound_frac,
    "curve_ns_lambda_mean": float(np.mean(store["lam_ns"])),
})

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax = axes[0]
ax.plot(GRID, bp(TRUE_GRID), color=GREY, lw=1.8, label="True curve")
ax.plot(PILLARS, bp(example["z"]), "o", ms=3.2, color=BLUE,
        label="Bootstrapped quotes")
ax.plot(GRID, bp(example["ns_curve"]), color=ORANGE, ls="--", lw=1.3,
        label="Nelson–Siegel")
ax.plot(GRID, bp(example["sv_curve"]), color=GREEN, ls=":", lw=1.4,
        label="Svensson")
ax.set_xlabel("Maturity (years)")
ax.set_ylabel("Zero rate (bp)")
ax.legend(frameon=False, fontsize=7.5)
ax = axes[1]
ax.axhline(0, color="k", lw=0.6)
ax.plot(GRID, bp(example["ns_curve"] - TRUE_GRID), color=ORANGE, ls="--",
        lw=1.3, label="Nelson–Siegel")
ax.plot(GRID, bp(example["sv_curve"] - TRUE_GRID), color=GREEN, ls=":",
        lw=1.4, label="Svensson")
ax.axvline(10.0, color=GREY, lw=0.7, ls="-.")
ax.set_xlabel("Maturity (years)")
ax.set_ylabel("Fit error (bp)")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "curve_fit")

# --------------------------------------------------------------------------- #
# C23-CAL-01
# --------------------------------------------------------------------------- #
VAS = dict(r0=0.02, kappa=0.8, theta=0.035, sigma=0.012)
CIR = dict(r0=0.02, kappa=1.0, theta=0.05, sigma=0.06)
HORIZON, STEPS = 10.0, 2520
DT = HORIZON / STEPS
REPS_CAL = 100
vas_fit = {k: [] for k in ("kappa", "theta", "sigma", "y10_err")}
cir_fit = {k: [] for k in ("kappa", "theta", "sigma")}
cir_zero_hits = 0.0
for rep in range(REPS_CAL):
    r, _ = vasicek_simulate(1, STEPS, HORIZON, VAS["r0"], VAS["kappa"],
                            VAS["theta"], VAS["sigma"], seed=232000 + rep)
    est = vasicek_ols(r[0], DT)
    for k in ("kappa", "theta", "sigma"):
        vas_fit[k].append(est[k])
    y_est = -np.log(vasicek_zero_price(VAS["r0"], est["kappa"], est["theta"],
                                       est["sigma"], 10.0)) / 10.0
    y_true = -np.log(vasicek_zero_price(VAS["r0"], VAS["kappa"], VAS["theta"],
                                        VAS["sigma"], 10.0)) / 10.0
    vas_fit["y10_err"].append(bp(y_est - y_true))
    rc, _ = cir_simulate(1, STEPS, HORIZON, CIR["r0"], CIR["kappa"],
                         CIR["theta"], CIR["sigma"], seed=233000 + rep)
    cf = cir_quasi_mle(rc[0], DT)
    for k in ("kappa", "theta", "sigma"):
        cir_fit[k].append(cf[k])
    cir_zero_hits += float(np.mean(rc[0] <= 1e-12))

vas_stats = {k: stats(v) for k, v in vas_fit.items()}
cir_stats = {k: stats(v) for k, v in cir_fit.items()}
rows = []
for name, truth, s in [("$\\kappa$", VAS["kappa"], vas_stats["kappa"]),
                       ("$\\theta$", VAS["theta"], vas_stats["theta"]),
                       ("$\\sigma$", VAS["sigma"], vas_stats["sigma"])]:
    rows.append(["Vasicek " + name, f"{truth:.4f}", f"{s['mean']:.4f}",
                 f"{s['mean'] - truth:+.4f}", f"{s['sd']:.4f}"])
for name, truth, s in [("$\\kappa$", CIR["kappa"], cir_stats["kappa"]),
                       ("$\\theta$", CIR["theta"], cir_stats["theta"]),
                       ("$\\sigma$", CIR["sigma"], cir_stats["sigma"])]:
    rows.append(["CIR " + name, f"{truth:.4f}", f"{s['mean']:.4f}",
                 f"{s['mean'] - truth:+.4f}", f"{s['sd']:.4f}"])
s = vas_stats["y10_err"]
rows.append(["Vasicek, 10-year yield error (bp)", "--",
             f"{s['mean']:+.3f}", f"{s['ci_lo']:+.3f} to {s['ci_hi']:+.3f}",
             f"{s['sd']:.3f}"])
table("calibration", ["Estimator", "True", "Mean", "Bias / 95\\% CI", "SD"],
      rows, "lrrrr")
with (OUT / "calibration.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "param", "truth", "mean", "bias", "sd", "ci_lo", "ci_hi"])
    for model, truth, st in (("Vasicek", VAS, vas_stats), ("CIR", CIR, cir_stats)):
        for p in ("kappa", "theta", "sigma"):
            w.writerow([model, p, truth[p], st[p]["mean"],
                        st[p]["mean"] - truth[p], st[p]["sd"], st[p]["ci_lo"],
                        st[p]["ci_hi"]])
    w.writerow(["Vasicek", "y10_error_bp", 0.0, vas_stats["y10_err"]["mean"],
                vas_stats["y10_err"]["mean"], vas_stats["y10_err"]["sd"],
                vas_stats["y10_err"]["ci_lo"], vas_stats["y10_err"]["ci_hi"]])

metrics.update({
    "cal_rep": int(REPS_CAL),
    "cal_vasicek_kappa_mean": vas_stats["kappa"]["mean"],
    "cal_vasicek_theta_mean": vas_stats["theta"]["mean"],
    "cal_vasicek_sigma_mean": vas_stats["sigma"]["mean"],
    "cal_vasicek_y10_bias_bp": vas_stats["y10_err"]["mean"],
    "cal_cir_kappa_mean": cir_stats["kappa"]["mean"],
    "cal_cir_theta_mean": cir_stats["theta"]["mean"],
    "cal_cir_sigma_mean": cir_stats["sigma"]["mean"],
    "cal_cir_zero_hit_fraction": cir_zero_hits / REPS_CAL,
})

# Closed form versus simulated discount factor (Vasicek).
_, integral = vasicek_simulate(20000, 1260, 5.0, VAS["r0"], VAS["kappa"],
                               VAS["theta"], VAS["sigma"], seed=234000)
disc = np.exp(-integral)
mc_price = float(np.mean(disc))
mc_se = float(np.std(disc, ddof=1) / np.sqrt(disc.size))
hw_price = float(vasicek_zero_price(VAS["r0"], VAS["kappa"], VAS["theta"],
                                    VAS["sigma"], 5.0))
metrics.update({"mc_vasicek_price": mc_price, "mc_vasicek_se": mc_se,
                "mc_vasicek_analytic": hw_price,
                "mc_vasicek_bias_bp": float(bp(mc_price - hw_price)),
                "mc_vasicek_se_bp": float(bp(mc_se))})

# Hull-White exact curve reproduction and t = 3 prices.
_, f0_all = svensson_forward(GRID, SV)
r0_curve = float(SV["beta0"] + SV["beta1"])   # f(0,0) on the input curve
hw_errors = []
for tau in GRID:
    p = float(np.exp(-np.interp(tau, GRID, TRUE_GRID) * tau))
    model = hull_white_zero_price(r0_curve, 0.05, 0.01, 0.0, tau, 1.0, p,
                                  r0_curve)
    hw_errors.append(model - p)
hw_errors = np.asarray(hw_errors)
metrics["hw_max_repricing_error"] = float(np.max(np.abs(hw_errors)))

T0 = 3.0
p0_t = float(np.exp(-np.interp(T0, GRID, TRUE_GRID) * T0))
f0_t = float(np.interp(T0, GRID, f0_all))
hw_curve = np.array([hull_white_zero_price(0.03, 0.05, 0.01, T0, tau,
                                           p0_t, float(np.exp(-np.interp(tau, GRID, TRUE_GRID) * tau)),
                                           f0_t) for tau in GRID[GRID > T0]])
metrics["hw_t3_min_price"] = float(hw_curve.min())
metrics["hw_t3_max_price"] = float(hw_curve.max())
metrics["hw_t3_monotone_decreasing"] = bool(np.all(np.diff(hw_curve) < 0))

# Fan chart and model yield curves.
paths, _ = vasicek_simulate(24, 252 * 5, 5.0, VAS["r0"], VAS["kappa"],
                            VAS["theta"], VAS["sigma"], seed=235000)
taus = np.array([1.0, 2.0, 5.0, 10.0])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax = axes[0]
for i in range(paths.shape[0]):
    ax.plot(np.arange(paths.shape[1]) / 252.0, 100 * paths[i], lw=0.6,
            color=BLUE, alpha=0.35)
ax.axhline(100 * VAS["theta"], color=RED, lw=1.0, ls="--",
           label="Long-run mean")
ax.set_xlabel("Years")
ax.set_ylabel("Short rate (%)")
ax.legend(frameon=False, fontsize=7.5)
ax = axes[1]
ax.plot(taus, bp(vasicek_yield(VAS["r0"], VAS["kappa"], VAS["theta"],
                               VAS["sigma"], taus)), "o-", color=BLUE,
        lw=1.2, ms=3.5, label="Vasicek")
ax.plot(taus, bp(cir_yield(CIR["r0"], CIR["kappa"], CIR["theta"], CIR["sigma"],
                           taus)), "s--", color=ORANGE, lw=1.2, ms=3.5,
        label="CIR")
ax.plot(taus, bp(np.interp(taus, GRID, TRUE_GRID)), "^:", color=GREY, lw=1.2,
        ms=3.5, label="Svensson input")
ax.set_xlabel("Maturity (years)")
ax.set_ylabel("Zero yield (bp)")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "shortrate")

# --------------------------------------------------------------------------- #
# C23-HEDGE-01
# --------------------------------------------------------------------------- #
BASE = 0.04
TIMES10 = np.arange(1.0, 11.0)
CF10 = np.r_[np.full(9, 4.0), 104.0]          # face 100, annual 4% coupon
TIMES5 = np.arange(1.0, 6.0)
CF5 = np.r_[np.full(4, 3.0), 103.0]
TIMES2 = np.array([1.0, 2.0])
CF2 = np.array([2.0, 102.0])
r10 = bond_risk(TIMES10, CF10, BASE, 1)
r5 = bond_risk(TIMES5, CF5, BASE, 1)
r2 = bond_risk(TIMES2, CF2, BASE, 1)
table("bond_risk", ["Bond", "Price", "Macaulay", "Modified", "Convexity",
                    "DV01 (per bp)"],
      [["10y 4\\%", f"{r10.price:.4f}", f"{r10.macaulay:.4f}",
        f"{r10.modified:.4f}", f"{r10.convexity:.4f}", f"{r10.dv01:.4f}"],
       ["5y 3\\%", f"{r5.price:.4f}", f"{r5.macaulay:.4f}",
        f"{r5.modified:.4f}", f"{r5.convexity:.4f}", f"{r5.dv01:.4f}"],
       ["2y 2\\%", f"{r2.price:.4f}", f"{r2.macaulay:.4f}",
        f"{r2.modified:.4f}", f"{r2.convexity:.4f}", f"{r2.dv01:.4f}"]],
      "lrrrrr")


def zero_risk(times, cfs, base=BASE):
    """Price, first and second zero-rate sensitivities of a cash-flow set.

    For ``P(s) = sum cf_i exp(-(base + s) t_i)`` a parallel shift gives
    ``dP/ds = -sum t_i PV_i`` and ``d²P/ds² = sum t_i² PV_i``. The scaled
    quantities ``D = sum t_i w_i`` and ``C = sum t_i² w_i`` are the continuous-
    compounding analogues of Macaulay duration and convexity; they are used for
    every approximation in this study so that repricing and risk measures share
    one compounding convention.
    """
    pv = np.asarray(cfs) * np.exp(-base * np.asarray(times))
    price = float(pv.sum())
    w = pv / price
    return price, float(np.sum(np.asarray(times) * w)), \
        float(np.sum(np.asarray(times) ** 2 * w))


P10, D10, C10 = zero_risk(TIMES10, CF10)
P5, D5, C5 = zero_risk(TIMES5, CF5)
P2, D2, C2 = zero_risk(TIMES2, CF2)
metrics.update({"bond10_price": P10, "bond10_zero_duration": D10,
                "bond10_zero_convexity": C10,
                "bond10_ytm_modified": r10.modified,
                "bond10_ytm_convexity": r10.convexity})

shocks = np.array([-200, -100, -50, -10, 10, 50, 100, 200]) / 1e4
rows = []
for s in shocks:
    exact = bond_price(TIMES10, CF10, np.full(TIMES10.size, BASE + s))
    first = P10 - D10 * s * P10
    second = first + 0.5 * C10 * s ** 2 * P10
    rows.append([f"{1e4 * s:+.0f}", f"{bp_par(exact - P10):+.1f}",
                 f"{bp_par(first - exact):+.1f}",
                 f"{bp_par(second - exact):+.1f}"])
table("hedge_parallel", ["Shock (bp)", "Exact $\\Delta P$ (bp of par)",
                         "First-order error (bp)", "Second-order error (bp)"],
      rows, "rrrr")


def twist_shift(tau, short_bp=100.0, long_bp=-50.0):
    a, b = short_bp / 1e4, long_bp / 1e4
    tau = np.asarray(tau, dtype=float)
    return np.where(tau <= 2.0, a,
                    np.where(tau >= 10.0, b, a + (b - a) * (tau - 2.0) / 8.0))


def price_with_shift(times, cfs, shift):
    return bond_price(times, cfs, BASE + shift(times))


dv01z = {"10": P10 * D10 * 1e-4, "5": P5 * D5 * 1e-4, "2": P2 * D2 * 1e-4}
cvxz = {"10": P10 * C10, "5": P5 * C5, "2": P2 * C2}
q5 = dv01z["10"] / dv01z["5"]
q5c, q2c = np.linalg.solve(
    np.array([[dv01z["5"], dv01z["2"]], [cvxz["5"], cvxz["2"]]]),
    np.array([dv01z["10"], cvxz["10"]]))

par_shock = 100.0 / 1e4
p10_s = price_with_shift(TIMES10, CF10, lambda t: np.full_like(t, par_shock))
p5_s = price_with_shift(TIMES5, CF5, lambda t: np.full_like(t, par_shock))
p2_s = price_with_shift(TIMES2, CF2, lambda t: np.full_like(t, par_shock))
res_par = (p10_s - P10) - q5 * (p5_s - P5)
res_par_cvx = (p10_s - P10) - q5c * (p5_s - P5) - q2c * (p2_s - P2)

p10_t = price_with_shift(TIMES10, CF10, twist_shift)
p5_t = price_with_shift(TIMES5, CF5, twist_shift)
p2_t = price_with_shift(TIMES2, CF2, twist_shift)
res_tw = (p10_t - P10) - q5 * (p5_t - P5)
res_tw_cvx = (p10_t - P10) - q5c * (p5_t - P5) - q2c * (p2_t - P2)

# First-order curve-shift approximation error for the unhedged 10-year bond.
pv10 = CF10 * np.exp(-BASE * TIMES10)
tw_first = P10 - float(np.sum(TIMES10 * pv10 * twist_shift(TIMES10)))
tw_second = P10 - float(np.sum(TIMES10 * pv10 * twist_shift(TIMES10))) \
    + 0.5 * float(np.sum(TIMES10 ** 2 * pv10 * twist_shift(TIMES10) ** 2))

table("hedge_residual", ["Hedge and scenario", "Residual (bp of 10y value)"],
      [["DV01-neutral 5y, parallel $+100$bp", f"{bp(res_par / P10):+.2f}"],
       ["DV01 and convexity, 5y/2y, parallel $+100$bp",
        f"{bp(res_par_cvx / P10):+.2f}"],
       ["DV01-neutral 5y, twist $+100/-50$bp", f"{bp(res_tw / P10):+.2f}"],
       ["DV01 and convexity, 5y/2y, twist $+100/-50$bp",
        f"{bp(res_tw_cvx / P10):+.2f}"]], "lr")
metrics.update({"hedge_q5_dv01": float(q5), "hedge_q5_cvx": float(q5c),
                "hedge_q2_cvx": float(q2c),
                "hedge_par_residual_bp": float(bp(res_par / P10)),
                "hedge_par_cvx_residual_bp": float(bp(res_par_cvx / P10)),
                "hedge_twist_residual_bp": float(bp(res_tw / P10)),
                "hedge_twist_cvx_residual_bp": float(bp(res_tw_cvx / P10)),
                "hedge_twist_exact_bp_of_par": float(bp_par(p10_t - P10)),
                "hedge_twist_first_order_error_bp": float(bp_par(tw_first - p10_t)),
                "hedge_twist_second_order_error_bp": float(bp_par(tw_second - p10_t))})

fig, ax = plt.subplots(figsize=(3.6, 2.7))
grid_bp = np.linspace(-300, 300, 121)
err1, err2 = [], []
for s in grid_bp / 1e4:
    exact = bond_price(TIMES10, CF10, np.full(TIMES10.size, BASE + s))
    first = P10 - D10 * s * P10
    second = first + 0.5 * C10 * s ** 2 * P10
    err1.append(bp_par(first - exact))
    err2.append(bp_par(second - exact))
ax.plot(grid_bp, err1, color=RED, lw=1.3, label="First order")
ax.plot(grid_bp, err2, color=BLUE, lw=1.3, ls="--", label="Second order")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("Parallel zero-rate shock (bp)")
ax.set_ylabel("Approximation error (bp of par)")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "hedge")

# --------------------------------------------------------------------------- #
# C23-CREDIT-01
# --------------------------------------------------------------------------- #
SIGMAS = (0.15, 0.25, 0.40)
MATS = np.arange(1.0, 11.0)
spread_rows = []
for T in (1.0, 3.0, 5.0, 10.0):
    row = [f"{T:.0f}"]
    for sig in SIGMAS:
        row.append(f"{bp(merton_credit(100.0, 80.0, sig, 0.03, T).spread):.1f}")
    spread_rows.append(row)
table("credit_merton", ["Maturity", "$\\sigma_V=15\\%$", "$\\sigma_V=25\\%$",
                        "$\\sigma_V=40\\%$"], spread_rows, "rrrr")

merton25 = merton_spread_curve(100.0, 80.0, 0.25, 0.03, MATS)
schedule5 = np.arange(1.0, 6.0)
lam_hat = implied_hazard_rate(0.03, float(merton25[4]), 0.4, schedule5)
intensity = np.array([cds_par_spread(0.03, lam_hat, 0.4, np.arange(1.0, T + 1))
                      for T in MATS])
rows = [[f"{T:.0f}", f"{bp(merton25[i]):.1f}", f"{bp(intensity[i]):.1f}"]
        for i, T in enumerate(MATS)]
table("credit_compare", ["Maturity", "Merton 25\\% (bp)", "Intensity, $R=40\\%$ (bp)"],
      rows, "rrr")

rec_rows = []
for R in (0.0, 0.2, 0.4, 0.6):
    s = cds_par_spread(0.03, lam_hat, R, schedule5)
    rec_rows.append([f"{R:.1f}", f"{bp(lam_hat):.2f}", f"{bp(s):.1f}"])
table("credit_recovery", ["Recovery $R$", "Hazard held fixed (bp)",
                          "5y par spread (bp)"], rec_rows, "rrr")

metrics.update({
    "credit_merton_5y_bp": float(bp(merton25[4])),
    "credit_merton_10y_bp": float(bp(merton25[-1])),
    "credit_hazard_bp": float(bp(lam_hat)),
    "credit_intensity_1y_bp": float(bp(intensity[0])),
    "credit_intensity_10y_bp": float(bp(intensity[-1])),
    "credit_merton_pd_5y": float(merton_credit(100.0, 80.0, 0.25, 0.03, 5.0).risk_neutral_pd),
})

fig, ax = plt.subplots(figsize=(3.8, 2.7))
for sig in SIGMAS:
    ax.plot(MATS, bp(merton_spread_curve(100.0, 80.0, sig, 0.03, MATS)), "o-",
            ms=3, lw=1.2, label=f"Merton, $\\sigma_V={100 * sig:.0f}\\%$")
ax.plot(MATS, bp(intensity), "k--", lw=1.4, label="Intensity, matched at 5y")
ax.axvline(5.0, color=GREY, lw=0.6, ls="-.")
ax.set_xlabel("Maturity (years)")
ax.set_ylabel("Credit spread (bp)")
ax.legend(frameon=False, fontsize=6.8)
fig.tight_layout()
plot_save(fig, "credit")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 23,
    "experiments": ["C23-CURVE-01", "C23-CAL-01", "C23-HEDGE-01", "C23-CREDIT-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch23/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch23/run.py",
                         ROOT / "research/experiments/ch23/protocol.md",
                         ROOT / "evoquant/python/evoquant/pricing/rates.py",
                         ROOT / "evoquant/python/evoquant/pricing/credit.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
