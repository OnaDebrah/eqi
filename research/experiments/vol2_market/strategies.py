"""Volume II market tests. Rules are fixed in protocol.md."""
from __future__ import annotations
import importlib.util, math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from evoquant.ml.trees import GradientBoosting
from evoquant.portfolio.multiperiod import threshold_trade
from evoquant.strategies.hrp import hrp_weights
from evoquant.strategies.momentum import quantile_weights, xs_scores
from evoquant.strategies.regimes import baum_welch, filtered_probabilities
from evoquant.strategies.risk_parity import cov_shrink, erc_weights
from evoquant.strategies.robust import estimate, robust_weights

spec = importlib.util.spec_from_file_location("vol1_analysis", Path(__file__).resolve().parents[1] / "vol1_market/analysis.py")
V1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(V1)

COST, SEED = 1e-3, 20261228
BAND = dict(curvature=5 * .06 ** 2, cost=COST)
START = {"C31-MKT-02": 201101, "C32-MKT-02": 200401, "C33-MKT-02": 201701, "C35-MKT-02": 200301,
         "C36-MKT-02": 201801, "C48-MKT-02": 200901, "C50-MKT-02": 202101, "C51-MKT-02": 202101, "C54-MKT-02": 202101}


# --- accounting: W[:, t] is set at the end of month t and earns month t + 1 ----------------
def account(W, R, bill):
    """Excess return and dollars traded per month; NaN before the first position."""
    n, T = R.shape; excess, traded = np.full(T, np.nan), np.full(T, np.nan); held = np.zeros(n)
    for t in range(T - 1):
        w = W[:, t]
        if not np.isfinite(w).all():
            continue
        traded[t + 1] = np.abs(w - held).sum()
        excess[t + 1] = w @ (R[:, t + 1] - bill[t + 1])
        held = drift(w, R[:, t + 1], bill[t + 1])
    return excess, traded


def drift(w, r, bill):
    return w * (1 + r) / (1 + w @ r + (1 - w.sum()) * bill)


def window(W, acct, i, stop):
    """Months i..stop-1, paying to open the position held over month i."""
    x, tr = acct[0][i:stop].copy(), acct[1][i:stop].copy(); tr[0] = np.abs(W[:, i - 1]).sum()
    return x, tr


# --- weights --------------------------------------------------------------------------------
def rolling(R, first, rule):
    W = np.full_like(R, np.nan)
    for t in range(first - 1, R.shape[1]):
        W[:, t] = rule(R[:, t - first + 1:t + 1].T)
    return W


def blank(W, t):
    """No position before month index t."""
    W = W.copy(); W[:, :t] = np.nan
    return W


def mean_variance(robust):
    k = dict(kappa=.002, rho=.05, gamma=.10) if robust else {}
    def rule(x):
        mu, s = estimate(x, .10)
        return robust_weights(12 * mu, 12 * s, lam=3.0, **k)
    return rule


def regime(market_excess, dates):
    x = market_excess[:, None]; W = np.full((1, x.size), np.nan); fit = None
    for t in range(119, x.size):
        if fit is None or dates[t] % 100 == 12:
            fit = baum_welch(x[t - 119:t + 1], 2, n_iter=60); calm = int(np.argmin(fit["cov"][:, 0, 0]))
        W[0, t] = filtered_probabilities(x[t - 119:t + 1], fit["mu"], fit["cov"], fit["P"], fit["pi"])[-1, calm]
    return W


def momentum(R, lookback=12):
    return blank(quantile_weights(xs_scores(R, lookback, 1), 5), lookback + 1)


def band_trade(target, held):
    """Per-industry cost-aware trades, with one shift chosen so that positions sum to zero."""
    c = BAND["curvature"]
    w = lambda m: np.array([threshold_trade(c * g - m, c, h, BAND["cost"]) for g, h in zip(target, held)])
    lo, hi = -1.0, 1.0                                         # the sum falls as the shift rises
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if w(mid).sum() > 0 else (lo, mid)
    return w((lo + hi) / 2)


def banded(target, R, bill):
    W = np.full_like(target, np.nan); held = np.zeros(R.shape[0])
    for t in range(R.shape[1]):
        if np.isfinite(target[:, t]).all():
            W[:, t] = band_trade(target[:, t], held)
            if t + 1 < R.shape[1]:
                held = drift(W[:, t], R[:, t + 1], bill[t + 1])
    return W


def selected(R, bill):
    family = [momentum(R, k) for k in (3, 6, 9, 12)]; nets = []
    for W in family:
        x, tr = account(W, R, bill); nets.append(x - COST * tr)
    nets = np.array(nets); out = np.full_like(R, np.nan)
    for t in range(R.shape[1]):
        past = nets[:, t - 35:t + 1] if t >= 35 else np.full((4, 36), np.nan)
        if np.isfinite(past).all():
            out[:, t] = family[int(np.argmax(V1.sharpe(past)))][:, t]
    return out


def ranks(x):
    """Average ranks down each column, scaled to [-0.5, 0.5]; ties share a rank."""
    out = np.full_like(x, np.nan)
    for t in range(x.shape[1]):
        c = x[:, t]
        if np.isfinite(c).all():
            out[:, t] = ((c[:, None] > c).sum(1) + .5 * (c[:, None] == c).sum(1) - .5) / (c.size - 1) - .5
    return out


def panel(R):
    n, T = R.shape; f = []
    for k in (1, 3, 6, 12):
        f.append(xs_scores(R, k, 0))
    vol = np.full_like(R, np.nan)
    for t in range(35, T):
        vol[:, t] = R[:, t - 35:t + 1].std(axis=1, ddof=1)
    X = np.stack([ranks(a) for a in f + [vol]], axis=2)       # industry, month, feature
    y = np.full_like(R, np.nan); y[:, :-1] = R[:, 1:] - R[:, 1:].mean(0)   # known one month later
    return X, y


def ridge_fit(X, y, penalty):
    return np.linalg.solve(X.T @ X + penalty * len(y) / 1000 * np.eye(X.shape[1]), X.T @ y)


def ridge(X, y):
    """X, y ordered by month; 49 rows per month."""
    cut = -60 * 49; best = None
    for p in (1e-3, 1e-2, 1e-1, 1., 10., 100.):
        e = float(np.mean((y[cut:] - X[cut:] @ ridge_fit(X[:cut], y[:cut], p)) ** 2))
        if best is None or e < best[0]:
            best = (e, p)
    b = ridge_fit(X, y, best[1])
    return lambda Z: Z @ b


def boosting(X, y):
    return GradientBoosting(n_trees=100, learning_rate=.05, max_depth=3, min_samples_leaf=250, seed=SEED).fit(X, y).predict


def forecasts(R, dates, learner):
    X, y = panel(R); out = np.full_like(R, np.nan); model = None; first = 35
    for t in range(first + 120, R.shape[1]):
        if model is None or dates[t] % 100 == 12:
            s = slice(first, t)                                # targets through month t
            model = learner(X[:, s].transpose(1, 0, 2).reshape(-1, X.shape[2]), y[:, s].T.reshape(-1))
        out[:, t] = model(X[:, t])
    return out


def sorted_book(scores):
    W = quantile_weights(scores, 5); W[:, ~np.isfinite(scores).all(0)] = np.nan
    return W


# --- tests ----------------------------------------------------------------------------------
def inputs(data):
    fd, f = data["factors"]; idates, ind = data["industry"]
    if len(ind) != 49:
        raise ValueError("49 industries required")
    d, cols = V1.align(*[(idates, v) for v in ind.values()], (fd, f["RF"]))
    md, (m, b) = V1.align((fd, f["Mkt-RF"]), (fd, f["RF"]))
    return dict(d=d, R=np.array(cols[:-1]), bill=cols[-1], md=md, mkt=m, mbill=b)


def build(name, z):
    """dates, returns, bills, strategy weights, benchmark weights or None."""
    R, d, bill = z["R"], z["d"], z["bill"]; equal = np.full_like(R, 1 / len(R)); bench = None
    if name == "C31-MKT-02": W, bench = rolling(R, 60, lambda x: erc_weights(cov_shrink(x))), equal
    elif name == "C32-MKT-02": W, bench = rolling(R, 60, mean_variance(True)), rolling(R, 60, mean_variance(False))
    elif name == "C33-MKT-02": W, bench = rolling(R, 60, lambda x: hrp_weights(cov_shrink(x), "average")), equal
    elif name == "C35-MKT-02":
        d, bill = z["md"], z["mbill"]; W = regime(z["mkt"], d); R = (z["mkt"] + bill)[None]; bench = np.ones_like(R)
    elif name == "C36-MKT-02": bench = momentum(R); W = banded(bench, R, bill)
    elif name == "C48-MKT-02": W, bench = selected(R, bill), momentum(R)
    elif name == "C50-MKT-02": W = sorted_book(forecasts(R, d, ridge))
    elif name == "C51-MKT-02": W = sorted_book(forecasts(R, d, boosting))
    elif name == "C54-MKT-02":
        W = sorted_book(np.mean([ranks(s) for s in (xs_scores(R, 12, 1), forecasts(R, d, ridge), forecasts(R, d, boosting))], axis=0))
    else: raise KeyError(name)
    return d, R, bill, W, bench


def one(job):
    name, z = job; d, R, bill, W, bench = build(name, z)
    warm = int(np.flatnonzero(np.isfinite(W).all(0))[0]) + 1
    if bench is not None:
        bench = blank(bench, warm - 1); B = account(bench, R, bill)
    A = account(W, R, bill); main = int(np.searchsorted(d, START[name]))
    if main >= d.size or d[main] != START[name] or main < warm or not np.isfinite(W[:, warm - 1:]).all():
        raise ValueError(f"{name}: main window unavailable")
    row = {}
    for label, i, stop in (("main", main, d.size), ("before", warm, main), ("all", warm, d.size)):
        if stop - i < 24:
            row[label] = None; continue
        x, tr = window(W, A, i, stop); net = x - COST * tr
        part = {"from": int(d[i]), "to": int(d[stop - 1]), "months": int(x.size), "traded_per_year": float(tr.mean() * 12)}
        for bps in (0, 10, 25):
            part[f"net{bps}"] = V1.stats(x - bps / 1e4 * tr)
        if bench is None:
            part["t"], part["p"] = V1.nw_mean(net); part["primary"] = part["net10"]["mean"]
        else:
            bx, bt = window(bench, B, i, stop)
            for bps in (0, 10, 25):
                part[f"benchmark{bps}"] = V1.stats(bx - bps / 1e4 * bt)
            part["benchmark_traded_per_year"] = float(bt.mean() * 12)
            part["primary"], part["p"] = V1.sharpe_test(net, bx - COST * bt)
        row[label] = part
    if name == "C35-MKT-02":
        row["mean_market_share_main"] = float(W[0, main - 1:-1].mean())
    return name, row


def evaluate(data, names=tuple(START), workers=4):
    z = inputs(data); order = ("C33-MKT-02", "C32-MKT-02", "C54-MKT-02", "C51-MKT-02")   # slowest first
    jobs = [(n, z) for n in sorted(names, key=lambda n: order.index(n) if n in order else 9)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = dict(pool.map(one, jobs))
    else:
        done = dict(map(one, jobs))
    rows = {n: done[n] for n in names}
    for row, p in zip(rows.values(), V1.holm([r["main"]["p"] for r in rows.values()])):
        row["holm_p"] = float(p); v = row["main"]["primary"]
        row["verdict"] = "Not supported" if v <= 0 else "Supported" if p < .05 else "Positive, inconclusive"
    return rows
