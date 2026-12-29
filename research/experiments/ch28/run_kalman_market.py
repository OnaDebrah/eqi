"""Causal Kalman hedge illustration for SPY/IVV adjusted closes."""
from __future__ import annotations
import csv
import os
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
MPL_CACHE = ROOT / "datasets/private/matplotlib-cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANEL = ROOT / "datasets/private/market-returns-market-pilot-20261212T162009Z-yahoo-only"
OUT = ROOT / "research/experiments/ch28/figures/market_kalman_spy_ivv.pdf"
SUMMARY = ROOT / "research/experiments/ch28/kalman_market_summary.csv"

def load(symbol):
    with (PANEL / f"{symbol.lower()}_daily_returns.csv").open(newline="") as f:
        return {r["date"]: float(r["yahoo_adj_close_total_return_basis"])
                for r in csv.DictReader(f) if r["yahoo_adj_close_total_return_basis"]}

def main():
    dates = sorted(set(load("SPY")) & set(load("IVV")))
    py, px = load("SPY"), load("IVV")
    dates = [d for d in dates if "2011-01-01" <= d <= "2026-12-11"]
    y = np.log(np.array([py[d] for d in dates])); x = np.log(np.array([px[d] for d in dates]))
    train = np.array([d <= "2015-12-31" for d in dates])
    a0, b0 = np.linalg.lstsq(np.c_[np.ones(train.sum()), x[train]], y[train], rcond=None)[0]
    resid = y[train] - a0 - b0*x[train]
    R = float(np.var(resid, ddof=2))
    q = 1e-10
    m = np.array([a0, b0], dtype=float)
    P = np.diag([R, 1e-4])
    rows = []
    for i, (day, yi, xi) in enumerate(zip(dates, y, x)):
        if train[i]:
            continue
        P = P + q*np.eye(2)
        H = np.array([1., xi])
        innovation = yi - H@m
        S = float(H@P@H + R)
        gain = P@H/S
        beta_pre = float(m[1])
        m = m + gain*innovation
        A = np.eye(2)-np.outer(gain,H)
        P = A@P@A.T + R*np.outer(gain,gain)
        rows.append((day, beta_pre, innovation, innovation/np.sqrt(S), float(a0+b0*xi), yi))
    e = np.array([r[2] for r in rows]); static = np.array([r[5]-r[4] for r in rows])
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY.open("w", newline="") as f:
        w=csv.writer(f); w.writerow(["pair","formation","evaluation","n","q","R","static_ols_innovation_rmse","kalman_preupdate_innovation_rmse","kalman_innovation_sd"])
        w.writerow(["SPY-IVV","2011-01-03/2015-12-31",f"{rows[0][0]}/{rows[-1][0]}",len(rows),q,R,float(np.sqrt(np.mean(static**2))),float(np.sqrt(np.mean(e**2))),float(np.std([r[3] for r in rows],ddof=1))])
    fig, axes=plt.subplots(3,1,figsize=(9.2,7.1),sharex=True,gridspec_kw={"height_ratios":[1,1,1]})
    axis_dates=[r[0] for r in rows]
    axes[0].plot(axis_dates,[r[1] for r in rows],color="#245a8d",lw=1.1); axes[0].axhline(b0,color="#555",ls="--",lw=1,label="formation OLS slope"); axes[0].set_ylabel("Hedge slope β"); axes[0].legend(frameon=False,loc="best")
    axes[1].plot(axis_dates,e,color="#397c67",lw=.8); axes[1].axhline(0,color="#555",lw=.6); axes[1].set_ylabel("Pre-update innovation\n(log-price units)")
    axes[2].plot(axis_dates,[r[3] for r in rows],color="#8c5a35",lw=.7); axes[2].axhline(0,color="#555",lw=.6); axes[2].set_ylabel("Standardized innovation"); axes[2].set_xlabel("Evaluation date")
    for ax in axes: ax.grid(alpha=.22)
    axes[-1].set_xticks(axis_dates[::504], [d[:4] for d in axis_dates[::504]], rotation=0)
    fig.suptitle("Causal Kalman hedge illustration: SPY / IVV",y=.995)
    fig.tight_layout(); OUT.parent.mkdir(parents=True,exist_ok=True); fig.savefig(OUT,bbox_inches="tight"); plt.close(fig)
    print(SUMMARY.read_text())
if __name__ == "__main__": main()
