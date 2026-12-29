"""Risk decomposition, risk budgeting and risk-parity portfolios.

Conventions: ``w`` is a vector of weights, ``S`` a covariance matrix of asset
returns per period. Risk is measured in the same units as the returns (e.g.
monthly), and the risk contributions sum to the portfolio volatility.
"""
import numpy as np

__all__ = ["cov_sample", "cov_ewma", "cov_shrink", "marginal_risk",
           "component_risk", "risk_contributions", "erc_weights",
           "inverse_vol", "min_variance", "max_sharpe", "scale_to_vol",
           "effective_n", "turnover"]


def cov_sample(returns):
    """Sample covariance with the ``ddof=1`` convention."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2 or r.shape[1] < 2:
        raise ValueError("periods x assets matrix with at least two periods required")
    return np.cov(r, rowvar=False, ddof=1)


def cov_ewma(returns, halflife=24):
    """Exponentially weighted covariance with a half-life in periods."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2 or halflife <= 0:
        raise ValueError("periods x assets matrix and positive half-life required")
    lam = 0.5 ** (1.0 / halflife)
    weights = lam ** np.arange(r.shape[0] - 1, -1, -1)
    weights /= weights.sum()
    mean = weights @ r
    centred = r - mean
    return (centred * weights[:, None]).T @ centred


def cov_shrink(returns, intensity=None):
    """Linear shrinkage of the sample covariance toward its diagonal."""
    s = cov_sample(returns)
    if intensity is None:
        n = s.shape[0]
        intensity = min(0.5, n / max(10.0, 5.0 * n))
    if not 0 <= intensity <= 1:
        raise ValueError("shrinkage intensity in [0, 1] required")
    target = np.diag(np.diag(s))
    return (1.0 - intensity) * s + intensity * target


def _as_weights(w):
    v = np.asarray(w, dtype=float)
    if v.ndim != 1 or v.size < 2 or not np.all(np.isfinite(v)) or np.any(v < 0):
        raise ValueError("nonnegative one-dimensional weights of length >= 2 required")
    return v


def marginal_risk(w, cov):
    """Marginal contribution to volatility: ``(S w)_i / sigma_p``."""
    w = _as_weights(w)
    s = np.asarray(cov, dtype=float)
    if s.shape != (w.size, w.size):
        raise ValueError("covariance shape must match weights")
    var = float(w @ s @ w)
    if var <= 0:
        raise ValueError("portfolio variance must be positive")
    return s @ w / np.sqrt(var)


def component_risk(w, cov):
    """Component risk ``w_i (S w)_i / sigma_p``; entries sum to ``sigma_p``."""
    return _as_weights(w) * marginal_risk(w, cov)


def risk_contributions(w, cov):
    """Fractional risk contributions; entries sum to one."""
    w = _as_weights(w)
    total = float(np.sqrt(w @ np.asarray(cov) @ w))
    return component_risk(w, cov) / total


def erc_weights(cov, budgets=None, tol=1e-12, max_iter=10000):
    """Risk-budgeting weights by cyclical coordinate descent.

    Minimises ``0.5 w' S w - sum b_i log w_i``; at the optimum the fractional
    risk contributions equal ``b``. Equal risk contribution is ``b = 1/n``.
    """
    s = np.asarray(cov, dtype=float)
    n = s.shape[0]
    if s.shape != (n, n) or n < 2:
        raise ValueError("square covariance of dimension >= 2 required")
    if np.any(np.diag(s) <= 0):
        raise ValueError("positive variances required")
    b = np.full(n, 1.0 / n) if budgets is None else np.asarray(budgets, dtype=float)
    if b.shape != (n,) or np.any(b <= 0) or not np.all(np.isfinite(b)):
        raise ValueError("positive budgets of length n required")
    b = b / b.sum()
    w = 1.0 / np.sqrt(np.diag(s))
    w /= w.sum()
    for _ in range(max_iter):
        w_old = w.copy()
        for i in range(n):
            a = s[i, i]
            c = float(w @ s[:, i] - w[i] * s[i, i])
            # Solve a x^2 + c x - b_i = 0 for the positive root.
            w[i] = (-c + np.sqrt(c * c + 4.0 * a * b[i])) / (2.0 * a)
        if np.max(np.abs(w - w_old)) < tol:
            break
    return w / w.sum()


def inverse_vol(cov):
    """Inverse-volatility weights (equal risk only when correlations are zero)."""
    s = np.asarray(cov, dtype=float)
    vol = np.sqrt(np.diag(s))
    if np.any(vol <= 0):
        raise ValueError("positive variances required")
    w = 1.0 / vol
    return w / w.sum()


def min_variance(cov):
    """Global minimum-variance weights (long-only)."""
    s = np.asarray(cov, dtype=float)
    inv = np.linalg.pinv(s)
    w = inv @ np.ones(s.shape[0])
    if np.any(w <= 0):
        w = np.maximum(w, 1e-12)
    return w / w.sum()


def max_sharpe(cov, mu, long_only=True):
    """Tangency weights for expected excess returns ``mu`` (no cash)."""
    s = np.asarray(cov, dtype=float)
    m = np.asarray(mu, dtype=float)
    if s.shape != (m.size, m.size):
        raise ValueError("covariance shape must match mu")
    w = np.linalg.pinv(s) @ m
    if long_only:
        w = np.maximum(w, 0.0)
    if w.sum() <= 0:
        raise ValueError("no positive allocation")
    return w / w.sum()


def scale_to_vol(w, cov, target):
    """Leverage applied to ``w`` so that ex-ante volatility equals ``target``."""
    w = _as_weights(w)
    vol = float(np.sqrt(w @ np.asarray(cov) @ w))
    if vol <= 0 or target <= 0:
        raise ValueError("positive volatility and target required")
    return w * (target / vol), target / vol


def effective_n(w):
    """Effective number of positions ``1 / sum w_i^2`` (equal weights give n)."""
    w = _as_weights(w)
    return float(1.0 / np.sum(w * w))


def turnover(weights):
    """Mean sum of absolute weight changes, first period flat."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or w.shape[1] < 2:
        return 0.0
    return float(np.mean(np.sum(np.abs(np.diff(w, axis=0)), axis=1)))
