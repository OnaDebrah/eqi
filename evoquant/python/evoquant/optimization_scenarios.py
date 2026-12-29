"""Allocation problems with a scenario, entropy or holding-count structure."""
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from .errors import SolverError


def tail_loss_weights(returns, level):
    """Long-only budget weights minimising mean loss beyond a quantile.

    Rows are equally likely scenarios. Returns weights and the tail loss.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2 or not r.size or not np.isfinite(r).all() or not 0 <= level < 1:
        raise ValueError("expected finite scenario rows and a level in [0,1)")
    n, d = r.shape
    # Variables: weights, threshold a, one excess per scenario.
    cost = np.r_[np.zeros(d), 1., np.full(n, 1/(n*(1-level)))]
    excess = np.hstack([-r, -np.ones((n, 1)), -np.eye(n)])
    budget = np.r_[np.ones(d), np.zeros(n+1)][None, :]
    bounds = [(0, None)]*d + [(None, None)] + [(0, None)]*n
    result = linprog(cost, A_ub=excess, b_ub=np.zeros(n), A_eq=budget,
                     b_eq=[1.], bounds=bounds, method="highs")
    if not result.success:
        raise SolverError(result.message)
    return result.x[:d], float(result.fun)


def entropy_tilt(reward, reference, price):
    """Best weights when each nat of divergence from reference costs price."""
    b, p = np.asarray(reward, dtype=float), np.asarray(reference, dtype=float)
    if (b.ndim != 1 or b.shape != p.shape or not b.size or not np.isfinite(b).all()
            or np.any(p <= 0) or abs(p.sum()-1) > 1e-12 or not price > 0):
        raise ValueError("expected rewards, positive reference weights and price")
    tilt = p*np.exp((b-b.max())/price)
    return tilt/tilt.sum()


def best_holdings(reward, capacity, holdings):
    """Exact best budget allocation with few names, by enumeration."""
    b, u = np.asarray(reward, dtype=float), np.asarray(capacity, dtype=float)
    if b.ndim != 1 or b.shape != u.shape or np.any(u < 0) or not 1 <= holdings <= b.size:
        raise ValueError("invalid rewards, capacities or holding count")
    best, value = None, -np.inf
    for names in combinations(range(b.size), holdings):
        w, left = np.zeros(b.size), 1.
        for i in sorted(names, key=lambda i: -b[i]):
            w[i] = min(u[i], left)
            left -= w[i]
        if left < 1e-12 and b @ w > value:
            best, value = w, float(b @ w)
    if best is None:
        raise ValueError("no feasible allocation")
    return best, value
