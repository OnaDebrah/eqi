"""Log-growth sizing for long-only, cash-funded scenario portfolios."""
import math
import numpy as np


def binary_stake(probability, net_odds, cap=0.95):
    if not (0 <= probability <= 1 and math.isfinite(net_odds) and net_odds > 0
            and 0 <= cap < 1):
        raise ValueError("require a probability, positive finite odds and cap in [0,1)")
    return min(cap, max(0., probability - (1 - probability) / net_odds))


def scenario_stakes(returns, probabilities, cap=0.95, tolerance=1e-8, budget=2000):
    """Return risky weights, certified growth gap and completed updates."""
    r = np.asarray(returns, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if (r.ndim != 2 or not all(r.shape) or p.shape != (r.shape[0],)
            or not np.isfinite(r).all() or np.any(r < -1)
            or not np.isfinite(p).all() or np.any(p < 0)
            or abs(p.sum() - 1) > 1e-12):
        raise ValueError("invalid scenario law")
    if not (0 <= cap < 1 and math.isfinite(tolerance) and tolerance > 0
            and isinstance(budget, int) and budget >= 0):
        raise ValueError("invalid exposure cap, tolerance or budget")
    w = np.zeros(r.shape[1])
    for step in range(budget + 1):
        multiplier = 1 + r @ w
        gradient = (p / multiplier) @ r
        best = gradient.max()
        direction = -w.copy()
        if best > 0:
            tied = best - gradient <= 8 * np.finfo(float).eps * abs(best)
            direction[tied] += cap / tied.sum()
        gap = max(0., float(cap * max(0., best) - gradient @ w))
        if gap <= tolerance or step == budget:
            return w, gap, step
        change = r @ direction
        lo, hi = 0., 1.
        for _ in range(48):
            mid = (lo + hi) / 2
            if (p / (multiplier + mid * change)) @ change > 0:
                lo = mid
            else:
                hi = mid
        w += ((lo + hi) / 2) * direction
