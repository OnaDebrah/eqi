"""Mean-reversion analytics: OU simulation, AR(1) calibration, z-score rules,
structural-break detection and a cross-sectional reversal score.

Conventions: time in years, ``dt`` the observation step, prices in the same
units as the spread being traded. A z-score rule is a state machine: it opens a
position when the absolute z-score exceeds ``entry`` and closes it when the
absolute z-score falls below ``exit`` or the holding limit is reached.
"""
import numpy as np

__all__ = [
    "simulate_ou", "ar1_fit", "half_life", "rolling_z", "zscore_positions",
    "backtest_spread", "cusum_detect", "reversal_scores",
]


def simulate_ou(n_steps, theta, mu, sigma, x0=0.0, dt=1.0 / 252.0, seed=0):
    """Exact-transition Ornstein--Uhlenbeck path ``dX = theta (mu - X) dt + sigma dW``."""
    if n_steps < 1 or theta <= 0 or sigma < 0 or dt <= 0:
        raise ValueError("positive steps, theta, dt and nonnegative sigma required")
    rng = np.random.default_rng(seed)
    decay = np.exp(-theta * dt)
    sd = sigma * np.sqrt((1.0 - decay ** 2) / (2.0 * theta))
    x = np.empty(n_steps + 1)
    x[0] = x0
    z = rng.standard_normal(n_steps)
    for t in range(n_steps):
        x[t + 1] = mu + (x[t] - mu) * decay + sd * z[t]
    return x


def ar1_fit(x, dt=1.0 / 252.0):
    """Discrete AR(1) calibration of an OU path.

    Returns ``theta``, ``mu``, ``sigma``, ``half_life`` and the AR slope. The
    estimators are the standard OLS ones; the long-run mean divides by
    ``1 - b`` and is therefore the most sensitive to estimation error.
    """
    y = np.asarray(x, dtype=float)
    if y.ndim != 1 or y.size < 10 or not np.all(np.isfinite(y)) or dt <= 0:
        raise ValueError("finite path of length at least ten and dt > 0 required")
    a0, a1 = y[:-1], y[1:]
    xm, ym = a0.mean(), a1.mean()
    sxx = float(np.sum((a0 - xm) ** 2))
    if sxx <= 0:
        raise ValueError("degenerate path")
    b = float(np.sum((a0 - xm) * (a1 - ym)) / sxx)
    a = float(ym - b * xm)
    if not 0.0 < b < 1.0:
        raise ValueError("AR slope outside (0, 1); path not stationary")
    resid = a1 - (a + b * a0)
    s2 = float(np.sum(resid ** 2) / (a1.size - 2))
    theta = -np.log(b) / dt
    mu = a / (1.0 - b)
    sigma = np.sqrt(max(s2 * 2.0 * theta / (1.0 - b ** 2), 0.0))
    return {"theta": float(theta), "mu": float(mu), "sigma": float(sigma),
            "half_life": float(np.log(2.0) / theta), "b": b}


def half_life(theta):
    """Time to halve a deviation under ``dX = theta (mu - X) dt``."""
    if theta <= 0:
        raise ValueError("positive theta required")
    return float(np.log(2.0) / theta)


def rolling_z(x, window):
    """Z-score of the spread against its own trailing mean and standard deviation.

    Computed with cumulative sums in O(T) time; the standard deviation uses the
    sample convention (``ddof=1``). Values before the first full window are NaN.
    """
    s = np.asarray(x, dtype=float)
    if s.ndim != 1 or not np.all(np.isfinite(s)):
        raise ValueError("finite one-dimensional series required")
    if not isinstance(window, int) or window < 10:
        raise ValueError("window of at least ten observations required")
    out = np.full(s.size, np.nan)
    if s.size < window:
        return out
    cs = np.concatenate(([0.0], np.cumsum(s)))
    cs2 = np.concatenate(([0.0], np.cumsum(s * s)))
    t = np.arange(window - 1, s.size)
    total = cs[t + 1] - cs[t - window + 1]
    total2 = cs2[t + 1] - cs2[t - window + 1]
    mean = total / window
    var = (total2 - window * mean * mean) / (window - 1)
    sd = np.sqrt(np.maximum(var, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        out[t] = np.where(sd > 0, (s[t] - mean) / sd, np.nan)
    return out


def zscore_positions(z, entry=2.0, exit=0.5, max_hold=126):
    """State-machine positions for a z-score rule, applied to the next step.

    Short when ``z > entry``, long when ``z < -entry``; flat once ``|z| <= exit``
    or the holding limit is reached. A NaN z-score forces flat.
    """
    z = np.asarray(z, dtype=float)
    if z.ndim != 1:
        raise ValueError("one-dimensional z-scores required")
    if entry <= exit or exit < 0 or max_hold < 1:
        raise ValueError("require entry > exit >= 0 and max_hold >= 1")
    n = z.size
    pos = np.zeros(n)
    held = 0
    state = 0
    for t in range(n):
        if not np.isfinite(z[t]):
            state, held = 0, 0
            pos[t] = 0
            continue
        if state == 0:
            if z[t] >= entry:
                state, held = -1, 0
            elif z[t] <= -entry:
                state, held = 1, 0
        else:
            held += 1
            if abs(z[t]) <= exit or held > max_hold:
                state, held = 0, 0
        pos[t] = state
    return pos


def backtest_spread(x, positions, cost=0.0):
    """Profit and loss of spread positions: ``pos_t * (x_{t+1} - x_t)`` minus cost."""
    s = np.asarray(x, dtype=float)
    p = np.asarray(positions, dtype=float)
    if s.ndim != 1 or p.shape != s.shape:
        raise ValueError("matching one-dimensional series required")
    if cost < 0 or not np.isfinite(cost):
        raise ValueError("nonnegative finite cost required")
    previous = 0.0
    pnl = np.empty(s.size - 1)
    turnover = np.empty(s.size - 1)
    for t in range(s.size - 1):
        pnl[t] = p[t] * (s[t + 1] - s[t])
        turnover[t] = abs(p[t] - previous)
        previous = p[t]
    net = pnl - cost * turnover
    if p.size >= 2:
        # The final observation has no return interval: charge both any trade
        # at that date and the liquidation of any position still open.
        net[-1] -= cost * (abs(p[-1] - p[-2]) + abs(p[-1]))
    return {"net": net, "gross": pnl, "turnover": turnover}


def cusum_detect(x, window=120, threshold=4.0, drift=0.5):
    """Two-sided CUSUM on standardised deviations from a trailing mean.

    The detector is causal: at date ``t`` it uses the mean and standard
    deviation of ``x[t-window:t]`` and the deviations of the most recent
    observations. It returns a boolean alarm series; the alarm is a signal to
    re-estimate, not a proof of a break.
    """
    s = np.asarray(x, dtype=float)
    if s.ndim != 1 or not np.all(np.isfinite(s)):
        raise ValueError("finite one-dimensional series required")
    if window < 10 or threshold <= 0 or drift < 0:
        raise ValueError("window >= 10, positive threshold, nonnegative drift")
    alarm = np.zeros(s.size, dtype=bool)
    pos = neg = 0.0
    for t in range(window, s.size):
        block = s[t - window:t]
        sd = float(np.std(block, ddof=1))
        if sd <= 0:
            continue
        z = (s[t] - block.mean()) / sd
        pos = max(0.0, pos + z - drift)
        neg = min(0.0, neg + z + drift)
        if pos > threshold or neg < -threshold:
            alarm[t] = True
            pos = neg = 0.0
    return alarm


def reversal_scores(R, lookback=1):
    """Cross-sectional reversal score: negative of the past ``lookback`` return.

    A high score means the asset has fallen recently and is a candidate for the
    long leg of a contrarian portfolio; feeding it to a quantile builder gives
    the long-losers/short-winners book.
    """
    r = np.asarray(R, dtype=float)
    if r.ndim != 2 or lookback < 1:
        raise ValueError("assets x months matrix and positive lookback required")
    n, m = r.shape
    out = np.full((n, m), np.nan)
    for t in range(lookback, m):
        window = r[:, t - lookback + 1:t + 1]
        out[:, t] = -(np.prod(1.0 + window, axis=1) - 1.0)
    return out
