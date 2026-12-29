"""Error-controlled simulation: multilevel, control-variate and shifted estimators."""
import numpy as np


def coupled_call(level, paths, spot, strike, rate, sigma,
                 maturity, rng):
    """Discounted Euler call on 2**level steps, less its coarse pair."""
    steps = 2**level
    h = maturity/steps
    dw = np.sqrt(h)*rng.standard_normal((paths, steps))

    def payoff(shocks, step):
        terminal = spot*np.prod(1 + rate*step + sigma*shocks, axis=1)
        gain = np.maximum(terminal-strike, 0)
        return np.exp(-rate*maturity)*gain

    fine = payoff(dw, h)
    if level == 0:
        return fine
    return fine - payoff(dw[:, ::2] + dw[:, 1::2], 2*h)


def level_sizes(variances, costs, error):
    """Paths per level that spend error**2/2 on sampling variance."""
    v, c = np.asarray(variances, dtype=float), np.asarray(costs, dtype=float)
    if (v.ndim != 1 or v.shape != c.shape or not v.size or np.any(v < 0)
            or np.any(c <= 0) or not np.isfinite([*v, *c, error]).all() or error <= 0):
        raise ValueError("expected matching variances, positive costs and error")
    total = np.sqrt(v*c).sum()
    return np.maximum(2, np.ceil(2/error**2*np.sqrt(v/c)*total)).astype(int)


def multilevel_call(spot, strike, rate, sigma, maturity, error, rng,
                    levels=5, pilot=4000):
    """Return the estimate, its standard error and the paths per level."""
    if min(spot, strike, sigma, maturity) <= 0 or levels < 0 or pilot < 2:
        raise ValueError("invalid contract or simulation settings")
    contract = (spot, strike, rate, sigma, maturity)
    variances = [coupled_call(j, pilot, *contract, rng).var(ddof=1)
                 for j in range(levels+1)]
    sizes = level_sizes(variances, 2.**np.arange(levels+1), error)
    draws = [coupled_call(j, n, *contract, rng) for j, n in enumerate(sizes)]
    variance = sum(d.var(ddof=1)/d.size for d in draws)
    return float(sum(d.mean() for d in draws)), float(np.sqrt(variance)), sizes


def control_variate(values, control, control_mean, beta):
    """Mean and standard error for a coefficient chosen on other draws."""
    y, c = np.asarray(values, dtype=float), np.asarray(control, dtype=float)
    if y.ndim != 1 or y.shape != c.shape or y.size < 2:
        raise ValueError("expected paired observations")
    adjusted = y - beta*(c-control_mean)
    return float(adjusted.mean()), float(adjusted.std(ddof=1)/np.sqrt(y.size))


def shifted_tail(threshold, shift, normals):
    """P(Z > threshold) and its standard error from draws centred at shift."""
    u = np.asarray(normals, dtype=float)
    if u.ndim != 1 or u.size < 2:
        raise ValueError("expected a vector of standard normal draws")
    z = shift + u
    y = np.where(z > threshold, np.exp(-shift*z + shift**2/2), 0.)
    return float(y.mean()), float(y.std(ddof=1)/np.sqrt(y.size))
