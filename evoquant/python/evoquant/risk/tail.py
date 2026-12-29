"""Tail-risk measures: historical, parametric, Cornish--Fisher, Monte Carlo and
peaks-over-threshold expected shortfall, with Kupiec and Christoffersen tests.

Losses are positive numbers: ``loss = -return``. A VaR at level ``alpha`` is the
``alpha`` quantile of the loss distribution; ES is the mean loss beyond it.
"""
import numpy as np
from scipy import stats

__all__ = ["historical_var", "historical_es", "normal_var", "normal_es",
           "t_var", "t_es", "cornish_fisher_var", "pot_fit", "evt_var_es",
           "kupiec_pof", "christoffersen_independence", "component_es"]


def _validate(losses, level):
    x = np.asarray(losses, dtype=float)
    if x.ndim != 1 or x.size < 10 or not np.all(np.isfinite(x)):
        raise ValueError("finite loss vector of length >= 10 required")
    if not 0.5 < level < 1.0:
        raise ValueError("level in (0.5, 1) required")
    return np.sort(x)


def historical_var(losses, level=0.99):
    x = _validate(losses, level)
    return float(np.quantile(x, level, method="higher"))


def historical_es(losses, level=0.99):
    x = _validate(losses, level)
    var = np.quantile(x, level, method="higher")
    tail = x[x >= var]
    return float(tail.mean()) if tail.size else float(var)


def normal_var(mu, sigma, level=0.99):
    if sigma <= 0 or not 0.5 < level < 1:
        raise ValueError("positive sigma and level in (0.5, 1) required")
    return float(mu + sigma * stats.norm.ppf(level))


def normal_es(mu, sigma, level=0.99):
    if sigma <= 0 or not 0.5 < level < 1:
        raise ValueError("positive sigma and level in (0.5, 1) required")
    return float(mu + sigma * stats.norm.pdf(stats.norm.ppf(level)) / (1 - level))


def t_var(mu, sigma, df, level=0.99):
    if sigma <= 0 or df <= 2 or not 0.5 < level < 1:
        raise ValueError("sigma > 0, df > 2, level in (0.5, 1)")
    scale = sigma * np.sqrt((df - 2) / df)
    return float(mu + scale * stats.t.ppf(level, df))


def t_es(mu, sigma, df, level=0.99):
    if sigma <= 0 or df <= 2 or not 0.5 < level < 1:
        raise ValueError("sigma > 0, df > 2, level in (0.5, 1)")
    scale = sigma * np.sqrt((df - 2) / df)
    q = stats.t.ppf(level, df)
    # ES of a standard t: f(q) (df + q^2) / ((df - 1)(1 - level))
    es_std = stats.t.pdf(q, df) * (df + q * q) / ((df - 1) * (1 - level))
    return float(mu + scale * es_std)


def cornish_fisher_var(mu, sigma, skew, exkurt, level=0.99):
    if sigma <= 0 or not 0.5 < level < 1:
        raise ValueError("positive sigma and level in (0.5, 1) required")
    z = stats.norm.ppf(level)
    z_cf = (z + (z * z - 1) * skew / 6
            + (z ** 3 - 3 * z) * exkurt / 24
            - (2 * z ** 3 - 5 * z) * skew ** 2 / 36)
    return float(mu + sigma * z_cf)


def pot_fit(losses, threshold_quantile=0.90):
    """Peaks-over-threshold GPD fit; returns threshold, xi, beta, n_exceed."""
    x = np.asarray(losses, dtype=float)
    if x.ndim != 1 or x.size < 50:
        raise ValueError("loss vector of length >= 50 required")
    u = float(np.quantile(x, threshold_quantile))
    excess = x[x > u] - u
    if excess.size < 10:
        raise ValueError("too few exceedances for a GPD fit")
    xi, loc, beta = stats.genpareto.fit(excess, floc=0.0)
    return {"threshold": u, "xi": float(xi), "beta": float(beta),
            "n_exceed": int(excess.size), "n": int(x.size)}


def evt_var_es(losses, level=0.99, threshold_quantile=0.90):
    """POT VaR and ES via the GPD tail approximation."""
    fit = pot_fit(losses, threshold_quantile)
    n, nu = fit["n"], fit["n_exceed"]
    xi, beta, u = fit["xi"], fit["beta"], fit["threshold"]
    p = 1.0 - level
    ratio = (nu / n) / p
    if abs(xi) < 1e-8:
        var = u - beta * np.log(ratio)
    else:
        var = u + beta / xi * (ratio ** xi - 1.0)
    es = (var + beta - xi * u) / (1.0 - xi) if xi < 1 else float("inf")
    return float(var), float(es)


def kupiec_pof(exceedances, n, level=0.99):
    """Kupiec proportion-of-failures likelihood-ratio test."""
    x = int(np.sum(exceedances))
    p = 1.0 - level
    if n <= 0 or x < 0 or x > n or not 0 < p < 1:
        raise ValueError("valid counts and level required")
    if x == 0:
        lr = -2.0 * n * np.log(1.0 - p)
    elif x == n:
        lr = -2.0 * n * np.log(p)
    else:
        ph = x / n
        lr = -2.0 * ((n - x) * np.log(1.0 - p) + x * np.log(p)
                     - (n - x) * np.log(1.0 - ph) - x * np.log(ph))
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen_independence(exceedances, level=0.99):
    """Christoffersen first-order Markov independence test."""
    h = np.asarray(exceedances).astype(int)
    if h.ndim != 1 or h.size < 20 or not 0 < 1 - level < 1:
        raise ValueError("binary hit vector of length >= 20 required")
    h0, h1 = h[:-1], h[1:]
    n00 = int(np.sum((h0 == 0) & (h1 == 0)))
    n01 = int(np.sum((h0 == 0) & (h1 == 1)))
    n10 = int(np.sum((h0 == 1) & (h1 == 0)))
    n11 = int(np.sum((h0 == 1) & (h1 == 1)))
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(hits, misses, prob):
        """Bernoulli log likelihood with the convention 0 log 0 = 0."""
        value = 0.0 if hits == 0 else hits * np.log(prob)
        return value + (0.0 if misses == 0 else misses * np.log1p(-prob))

    ll_ind = ll(n01, n00, p01) + ll(n11, n10, p11)
    ll_hom = ll(n01 + n11, n00 + n10, pi)
    lr = -2.0 * (ll_hom - ll_ind) if ll_ind > ll_hom else 0.0
    return float(lr), float(stats.chi2.sf(lr, 1))


def component_es(weights, returns, level=0.99):
    """Euler component expected shortfall for a portfolio of assets.

    ``returns`` is ``periods x assets``. Returns the component ES in currency
    units; the entries sum to the portfolio ES.
    """
    w = np.asarray(weights, dtype=float)
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2 or w.shape != (r.shape[1],):
        raise ValueError("weights must match the asset dimension")
    port = r @ w
    losses = -port
    var = historical_var(losses, level)
    tail = losses >= var
    if not tail.any():
        raise ValueError("empty tail; level too high for the sample")
    return -(r[tail] * w).mean(axis=0), float(-port[tail].mean())
