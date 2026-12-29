"""One-factor exposures with a free intercept; all returns use matching units."""
import numpy as np


def market_fit(market, excess):
    """Fit one or several asset columns and return intercept and slope."""
    x = np.asarray(market, dtype=float)
    y = np.asarray(excess, dtype=float)
    if (x.ndim != 1 or len(x) < 2 or y.ndim not in (1, 2)
            or len(y) != len(x) or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("use finite aligned observations")
    centered = x - x.mean()
    mass = centered @ centered
    if mass == 0:
        raise ValueError("constant regressor cannot identify a slope")
    beta = centered @ (y - y.mean(axis=0)) / mass
    return y.mean(axis=0) - beta*x.mean(), beta


def rolling_betas(market, excess, window):
    """One row per target, fitted on exactly the preceding window."""
    x = np.asarray(market, dtype=float)
    y = np.asarray(excess, dtype=float)
    if not isinstance(window, int) or not 2 <= window < len(x) or len(y) != len(x):
        raise ValueError("require an aligned series longer than the window")
    return np.array([market_fit(x[t-window:t], y[t-window:t])[1]
                     for t in range(window, len(x))])
