"""Execute the prespecified Chapter 24 synthetic studies and generate artifacts.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch24/run.py

Design and parameters are fixed in protocol.md. No number in the manuscript is
typed by hand.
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
from scipy.stats import skew

from evoquant.pricing.black_scholes import greeks, price
from evoquant.pricing.strategies import (breakevens, butterfly_density,
                                         butterfly_violations,
                                         calendar_violations, delta_hedge_pnl,
                                         fit_svi, implied_correlation,
                                         realized_variance, svi_implied_vol,
                                         variance_swap_fair_strike)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

S0, RATE = 100.0, 0.03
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


def csvwrite(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pnl_summary(pnl, grid):
    """Extremes and breakevens for an arbitrary terminal P&L vector."""
    pnl = np.asarray(pnl, dtype=float)
    rising = bool(pnl[-1] > pnl[-2] + 1e-12)
    falling = bool(pnl[-1] < pnl[-2] - 1e-12)
    be = breakevens(grid, pnl)
    return dict(max_loss=-np.inf if falling else float(pnl.min()),
                max_gain=np.inf if rising else float(pnl.max()),
                breakevens=be, min=float(pnl.min()))


def tail_stats(pnl):
    p = np.asarray(pnl, dtype=float)
    q01 = float(np.quantile(p, 0.01))
    tail = p[p <= q01]
    return dict(mean=float(p.mean()), sd=float(p.std(ddof=1)),
                skew=float(skew(p)), p05=float(np.quantile(p, 0.05)),
                es01=float(tail.mean()), worst=float(p.min()))


def fmt_be(values):
    return ", ".join(f"{v:.2f}" for v in values) if values else "--"


# --------------------------------------------------------------------------- #
# C24-STRUCT-01
# --------------------------------------------------------------------------- #
T1, IV = 1.0, 0.20
C100 = float(price(S0, 100, IV, T1, RATE))
P100 = float(price(S0, 100, IV, T1, RATE, 0.0, True))
C110 = float(price(S0, 110, IV, T1, RATE))
C120 = float(price(S0, 120, IV, T1, RATE))
P90 = float(price(S0, 90, IV, T1, RATE, 0.0, True))
GRID = np.arange(0.0, 160.0 + 1e-9, 0.5)

strategies = {
    "Long stock": (lambda S: S - S0, 0.0),
    "Covered call, $K=110$": (lambda S: (S - S0) - np.maximum(S - 110, 0) + C110, -C110),
    "Protective put, $K=90$": (lambda S: (S - S0) + np.maximum(90 - S, 0) - P90, P90),
    "Bull call spread 100/120": (lambda S: np.maximum(S - 100, 0)
                                - np.maximum(S - 120, 0) - (C100 - C120), C100 - C120),
    "Long straddle": (lambda S: np.maximum(S - 100, 0) + np.maximum(100 - S, 0)
                      - (C100 + P100), C100 + P100),
    "Short straddle": (lambda S: -(np.maximum(S - 100, 0) + np.maximum(100 - S, 0))
                       + (C100 + P100), -(C100 + P100)),
}
rows = []
for name, (func, net) in strategies.items():
    s = pnl_summary(func(GRID), GRID)
    max_loss = "--" if not np.isfinite(s["max_loss"]) else f"{s['max_loss']:.2f}"
    max_gain = "--" if not np.isfinite(s["max_gain"]) else f"{s['max_gain']:.2f}"
    rows.append([name, f"{net:+.2f}", fmt_be(s["breakevens"]),
                 max_loss, max_gain])
table("structure", ["Strategy", "Premium paid", "Breakeven(s)", "Max loss",
                    "Max gain"], rows, "lrrrr")
SPOTS = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
greek_rows = []
for spot in SPOTS:
    gc = greeks(spot, 100.0, IV, T1, RATE, 0.0, False)
    gp = greeks(spot, 100.0, IV, T1, RATE, 0.0, True)
    delta = float(gc["delta"]) + float(gp["delta"])
    gamma = 2.0 * float(gc["gamma"])
    vega = 2.0 * float(gc["vega"]) / 100.0
    theta = float(gc["theta"]) + float(gp["theta"])
    greek_rows.append([f"{spot:.0f}", f"{delta:+.3f}", f"{gamma:.4f}",
                       f"{vega:.2f}", f"{theta / 252.0:+.3f}",
                       f"{100.0 * 0.20 / np.sqrt(252.0):.2f}"])
table("greeks", ["Spot", "Straddle delta", "Gamma", "Vega (per vol pt)",
                 "Theta per day", "Daily 1$\\sigma$ move (\\%)"], greek_rows,
      "rrrrrr")
metrics.update({"greeks_gamma_atm": 2.0 * float(greeks(100.0, 100.0, IV, T1,
                                                        RATE)["gamma"]),
                "greeks_vega_atm": 2.0 * float(greeks(100.0, 100.0, IV, T1,
                                                      RATE)["vega"])})

metrics.update({"struct_call_atm": C100, "struct_put_atm": P100,
                "struct_covered_call_premium": C110,
                "struct_protective_put_premium": P90})

fig, ax = plt.subplots(figsize=(4.4, 2.9))
for name, (func, _) in strategies.items():
    if name == "Long stock":
        continue
    ax.plot(GRID, func(GRID), lw=1.1, label=name.replace("$", ""))
ax.axhline(0, color="k", lw=0.6)
ax.set_xlim(60, 140)
ax.set_ylim(-30, 30)
ax.set_xlabel("Terminal underlying price")
ax.set_ylabel("Profit and loss")
ax.legend(frameon=False, fontsize=6.2, ncol=2)
fig.tight_layout()
plot_save(fig, "payoffs")

REPS_MC = 20000
rng = np.random.default_rng(240000)
z = rng.standard_normal(REPS_MC)
gauss = S0 * np.exp((RATE - 0.5 * 0.20 ** 2) * T1 + 0.20 * np.sqrt(T1) * z)
rng_j = np.random.default_rng(240001)
nj = rng_j.poisson(1.0 * T1, REPS_MC)
jump = rng_j.normal(-0.20, 0.15, REPS_MC)
zj = rng_j.standard_normal(REPS_MC)
jump_world = S0 * np.exp((RATE - 0.5 * 0.15 ** 2) * T1 + 0.15 * np.sqrt(T1) * zj
                         - 0.5 * 0.15 ** 2 * nj + jump * nj)


def pnl_at(terminal, name):
    return strategies[name][0](np.asarray(terminal, dtype=float))


dist_rows = []
for name in strategies:
    for world, terminal in (("GBM 20\\%", gauss), ("Jumps", jump_world)):
        s = tail_stats(pnl_at(terminal, name))
        dist_rows.append([name, world, f"{s['mean']:.2f}", f"{s['sd']:.2f}",
                          f"{s['p05']:.2f}", f"{s['es01']:.2f}"])
table("distributions", ["Strategy", "World", "Mean", "SD", "5\\% quantile",
                        "1\\% ES"], dist_rows, "llrrrr")
metrics.update({"struct_gauss_mean_short_straddle": tail_stats(
    pnl_at(gauss, "Short straddle"))["mean"],
    "struct_jump_es_short_straddle": tail_stats(
        pnl_at(jump_world, "Short straddle"))["es01"],
    "struct_gauss_es_short_straddle": tail_stats(
        pnl_at(gauss, "Short straddle"))["es01"]})

# --------------------------------------------------------------------------- #
# C24-SURF-01
# --------------------------------------------------------------------------- #
MATS = np.array([0.25, 0.50, 1.00, 2.00])
KGRID = np.linspace(-0.8, 0.8, 17)
true_svi = dict(rho=-0.40, m=-0.02, sigma=0.15)
surface = []
fit_rows = []
for noise_sd, seed in ((0.002, 241000), (0.005, 241100)):
    rng_s = np.random.default_rng(seed)
    for T in MATS:
        a, b = 0.02 * T, 0.10 * T
        iv_true = svi_implied_vol(KGRID, T, a, b, true_svi["rho"],
                                  true_svi["m"], true_svi["sigma"])
        iv_obs = iv_true + noise_sd * rng_s.standard_normal(KGRID.size)
        fwd = S0 * np.exp(RATE * T)
        strikes = fwd * np.exp(KGRID)
        quotes = np.array([float(price(S0, k, v, T, RATE))
                           for k, v in zip(strikes, iv_obs)])
        fit = fit_svi(KGRID, iv_obs, T)
        iv_fit = svi_implied_vol(KGRID, T, fit["a"], fit["b"], fit["rho"],
                                 fit["m"], fit["sigma"])
        prices_fit = np.array([float(price(S0, k, v, T, RATE))
                               for k, v in zip(strikes, iv_fit)])
        raw_arb = butterfly_violations(strikes, quotes, RATE, T)
        fit_arb = butterfly_violations(strikes, prices_fit, RATE, T)
        dens = butterfly_density(strikes, prices_fit, RATE, T)
        rmse_obs = 1e4 * float(np.sqrt(np.mean((iv_fit - iv_obs) ** 2)))
        rmse_true = 1e4 * float(np.sqrt(np.mean((iv_fit - iv_true) ** 2)))
        fit_rows.append([f"{T:.2f}", f"{1e4 * noise_sd:.0f}",
                         f"{rmse_true:.2f}", f"{rmse_obs:.2f}",
                         f"{raw_arb['count']:.0f}", f"{fit_arb['count']:.0f}"])
        surface.append(dict(T=T, k=KGRID, strikes=strikes, iv_obs=iv_obs,
                            iv_fit=iv_fit, fit=fit, dens=dens, quotes=quotes,
                            arb=fit_arb, noise=noise_sd))
table("surface", ["Maturity", "Noise (bp)", "RMSE vs true", "RMSE vs quotes",
                  "Raw violations", "Fitted violations"], fit_rows, "rrrrrr")
metrics.update({"surface_fit_rmse_true_bp_mean": float(np.mean(
    [float(r[2]) for r in fit_rows])),
    "surface_raw_violations": float(sum(float(r[4]) for r in fit_rows)),
    "surface_fitted_violations": float(sum(float(r[5]) for r in fit_rows)),
    "surface_raw_violations_noise_0002": float(sum(
        float(r[4]) for r in fit_rows if r[1] == "20")),
    "surface_raw_violations_noise_0005": float(sum(
        float(r[4]) for r in fit_rows if r[1] == "50")),
    "surface_min_density": float(min(s["dens"].min() for s in surface))})

# Calendar check on fitted curves at common strikes.
KCOMMON = np.linspace(70.0, 130.0, 13)
price_matrix = []
for T in MATS:
    a, b = 0.02 * T, 0.10 * T
    fwd = S0 * np.exp(RATE * T)
    kk = np.log(KCOMMON / fwd)
    # Use each slice's fitted parameters recovered above.
    idx = int(np.where(MATS == T)[0][0])
    f = surface[idx]["fit"]
    iv = svi_implied_vol(kk, T, f["a"], f["b"], f["rho"], f["m"], f["sigma"])
    price_matrix.append([float(price(S0, k, v, T, RATE))
                         for k, v in zip(KCOMMON, iv)])
cal = calendar_violations(MATS, KCOMMON, np.array(price_matrix))
metrics["surface_calendar_violations"] = float(cal["count"])

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax = axes[0]
for s in surface[:len(MATS)]:
    ax.plot(s["k"], 100 * s["iv_obs"], "o", ms=2.4, color=GREY, alpha=0.6)
    ax.plot(s["k"], 100 * s["iv_fit"], lw=1.2,
            label=f"$T={s['T']:.2f}$")
ax.set_xlabel("Log-moneyness")
ax.set_ylabel("Implied volatility (%)")
ax.legend(frameon=False, fontsize=6.5)
ax = axes[1]
one = surface[2]
ax.plot(one["strikes"][1:-1], one["dens"], color=BLUE, lw=1.4)
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("Strike")
ax.set_ylabel("Risk-neutral density")
fig.tight_layout()
plot_save(fig, "surface")

# --------------------------------------------------------------------------- #
# C24-HEDGE-01
# --------------------------------------------------------------------------- #
HEPS = 5000
STEPS = 252
rng_h = np.random.default_rng(242000)
dt = 1.0 / STEPS
zz = rng_h.standard_normal((HEPS, STEPS))
logpath = np.cumsum((RATE - 0.5 * 0.20 ** 2) * dt + 0.20 * np.sqrt(dt) * zz,
                    axis=1)
paths_daily = S0 * np.exp(logpath)
paths_daily = np.column_stack((np.full(HEPS, S0), paths_daily))
daily_times = np.linspace(0.0, 1.0, STEPS + 1)


def straddle_hedge(rebalance, cost):
    idx = np.linspace(0, STEPS, rebalance + 1).round().astype(int)
    p = paths_daily[:, idx]
    t = daily_times[idx]
    call = delta_hedge_pnl(p, t, S0, "call", IV, -1.0, RATE, None, cost)
    put = delta_hedge_pnl(p, t, S0, "put", IV, -1.0, RATE, None, cost)
    return {"net": call["net"] + put["net"], "gross": call["gross"] + put["gross"],
            "cost": call["cost"] + put["cost"],
            "notional": call["notional"] + put["notional"]}


hedge_rows = []
means_by = {}
break_even = {}
hedge_sd = {}
hedge_p5 = {}
for rebal in (21, 63, 252):
    means = []
    sds = []
    for cost in (0.0, 1e-4, 5e-4, 1e-3):
        out = straddle_hedge(rebal, cost)
        means.append(float(out["net"].mean()))
        sds.append(float(out["net"].std(ddof=1)))
        means_by[(rebal, cost)] = means[-1]
    base = straddle_hedge(rebal, 0.0)
    p5 = float(np.quantile(base["net"], 0.05))
    base_notional = float(base["notional"].mean())
    gross_mean = float(base["gross"].mean())
    be = "--"
    if gross_mean > 0 and base_notional > 0:
        be = f"{1e4 * gross_mean / base_notional:.2f}"
    break_even[rebal] = be
    hedge_rows.append([f"{rebal}", f"{means[0]:+.3f}", f"{means[1]:+.3f}",
                       f"{means[2]:+.3f}", f"{means[3]:+.3f}", be])
    hedge_sd[rebal] = sds[0]
    hedge_p5[rebal] = p5
table("hedge", ["Rebalances", "Mean 0 bp", "Mean 1 bp", "Mean 5 bp",
                "Mean 10 bp", "Break-even (bp)"], hedge_rows, "lrrrrr")

cheap = straddle_hedge(252, 0.0)
metrics.update({"hedge_sd_21": hedge_sd.get(21), "hedge_sd_63": hedge_sd.get(63),
                "hedge_sd_252": hedge_sd.get(252),
                "hedge_p5_21": hedge_p5.get(21), "hedge_p5_63": hedge_p5.get(63),
                "hedge_p5_252": hedge_p5.get(252),
                "hedge_mean_daily_no_cost": means_by[(252, 0.0)],
                "hedge_mean_daily_10bp": means_by[(252, 1e-3)],
                "hedge_breakeven_bp_daily": break_even.get(252, "--"),
                "hedge_sd_daily": float(cheap["net"].std(ddof=1))})

# Marked and hedged at 15% against 20% realised volatility.
idx = np.linspace(0, STEPS, STEPS + 1).round().astype(int)
p = paths_daily[:, idx]
t = daily_times[idx]
call15 = delta_hedge_pnl(p, t, S0, "call", 0.15, -1.0, RATE, None, 0.0)
put15 = delta_hedge_pnl(p, t, S0, "put", 0.15, -1.0, RATE, None, 0.0)
metrics["hedge_cheap_mean"] = float((call15["net"] + put15["net"]).mean())

fig, ax = plt.subplots(figsize=(4.2, 2.8))
free = straddle_hedge(252, 0.0)["net"]
costly = straddle_hedge(252, 1e-3)["net"]
ax.hist(free, bins=60, density=True, histtype="step", color=BLUE, lw=1.2,
        label="No costs")
ax.hist(costly, bins=60, density=True, histtype="step", color=RED, lw=1.2,
        label="10 bp costs")
ax.axvline(0, color="k", lw=0.6)
ax.set_xlim(-6, 6)
ax.set_xlabel("Net profit and loss per straddle")
ax.set_ylabel("Density")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "hedge")

# --------------------------------------------------------------------------- #
# C24-VRP-01
# --------------------------------------------------------------------------- #
NSTEPS = 252
M = 20000
worlds = {}
rng_v = np.random.default_rng(243000)
zv = rng_v.standard_normal((M, NSTEPS))
vols = {"calm": (0.15, 0.0), "high vol": (0.25, 0.0), "jumps": (0.15, 1.0)}
for name, (sig, lam) in vols.items():
    if lam == 0.0:
        inc = (RATE - 0.5 * sig ** 2) * dt + sig * np.sqrt(dt) * zv
        sp = S0 * np.exp(np.cumsum(inc, axis=1))
    else:
        nj = rng_v.poisson(lam * dt, (M, NSTEPS))
        jm = rng_v.normal(-0.20, 0.15, (M, NSTEPS))
        inc = (RATE - 0.5 * sig ** 2) * dt + sig * np.sqrt(dt) * zv \
            - 0.5 * 0.15 ** 2 * nj + jm * nj
        sp = S0 * np.exp(np.cumsum(inc, axis=1))
    full = np.column_stack((np.full(M, S0), sp))
    logret = np.log(full[:, 1:] / full[:, :-1])
    rv = np.sum(logret ** 2, axis=1) / 1.0
    worlds[name] = dict(terminal=full[:, -1], rv=rv)

payoff_straddle = np.abs(GRID - 100)
premium_straddle = C100 + P100
var_notional = 1.0 / (2.0 * 0.20)
vrp_rows = []
for name, w in worlds.items():
    straddle_pnl = premium_straddle - np.abs(w["terminal"] - 100.0)
    vs_pnl = var_notional * (0.04 - w["rv"])
    st = tail_stats(straddle_pnl)
    vt = tail_stats(vs_pnl)
    rv_bp = 1e4 * w["rv"].mean()
    vrp_rows.append([name, f"{rv_bp:.1f}", f"{1e4 * 0.04 - rv_bp:.1f}",
                     f"{st['mean']:+.2f}", f"{st['es01']:+.2f}",
                     f"{1e4 * vs_pnl.mean():+.1f}", f"{1e4 * vt['es01']:+.1f}"])
    metrics[f"vrp_mean_rv_bp2_{name}"] = float(rv_bp)
    metrics[f"vrp_straddle_es_{name}"] = float(st["es01"])
    metrics[f"vrp_varswap_es_bp2_{name}"] = float(1e4 * vt["es01"])
table("vrp", ["World", "Mean RV", "VRP", "Straddle mean", "Straddle ES",
              "Var-swap mean", "Var-swap ES"], vrp_rows, "lrrrrrr")
metrics["vrp_es_calm"] = float(tail_stats(
    premium_straddle - np.abs(worlds["calm"]["terminal"] - 100))["es01"])
metrics["vrp_es_jumps"] = float(tail_stats(
    premium_straddle - np.abs(worlds["jumps"]["terminal"] - 100))["es01"])

fig, ax = plt.subplots(figsize=(4.2, 2.8))
for name, color in (("calm", BLUE), ("jumps", RED)):
    p = premium_straddle - np.abs(worlds[name]["terminal"] - 100.0)
    ax.hist(p, bins=np.linspace(-60, 10, 140), density=True, histtype="step",
            lw=1.2, color=color, label=name)
ax.set_xlim(-60, 10)
ax.set_xlabel("Short-straddle profit and loss")
ax.set_ylabel("Density")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plot_save(fig, "tails")

# --------------------------------------------------------------------------- #
# C24-DISP-01
# --------------------------------------------------------------------------- #
W = np.full(5, 0.2)
SV = np.array([0.20, 0.25, 0.30, 0.22, 0.28])
own = float(np.sum(W ** 2 * SV ** 2))
cross = float(np.sum(W[:, None] * W[None, :] * SV[:, None] * SV[None, :])) - own
rho_implied = 0.60
index_var = own + rho_implied * cross
index_vol = float(np.sqrt(index_var))
disp_rows = []
for rho_true in (0.20, 0.50, 0.80):
    rv_index = own + rho_true * cross
    pnl = (index_var - rv_index) / (2.0 * index_vol)
    disp_rows.append([f"{rho_true:.2f}", f"{100 * np.sqrt(rv_index):.2f}",
                      f"{pnl:+.4f}"])
table("dispersion", ["Realized correlation", "Realized index vol (\\%)",
                     "P\\&L per unit index vega"], disp_rows, "rrr")
implied_corr_rows = []
for iv_index in (0.15, 0.20, 0.25):
    try:
        rho = implied_correlation(iv_index, W, SV)
    except ValueError:
        rho = float("nan")
    implied_corr_rows.append([f"{100 * iv_index:.0f}", f"{rho:.3f}"])
table("implied_corr", ["Index implied vol (\\%)", "Implied correlation"],
      implied_corr_rows, "rr")
metrics.update({"disp_index_implied_vol": index_vol,
                "disp_index_implied_var": index_var,
                "disp_pnl_rho20": float((index_var - (own + 0.2 * cross))
                                        / (2 * index_vol)),
                "disp_pnl_rho80": float((index_var - (own + 0.8 * cross))
                                        / (2 * index_vol)),
                "disp_implied_corr_at_20": float(implied_correlation(0.20, W, SV))})

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 24,
    "experiments": ["C24-STRUCT-01", "C24-SURF-01", "C24-HEDGE-01",
                    "C24-VRP-01", "C24-DISP-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch24/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch24/run.py",
                         ROOT / "research/experiments/ch24/protocol.md",
                         ROOT / "evoquant/python/evoquant/pricing/strategies.py",
                         ROOT / "evoquant/python/evoquant/pricing/black_scholes.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
