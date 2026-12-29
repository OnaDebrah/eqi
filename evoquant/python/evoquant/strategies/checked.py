"""Portfolio solvers that refuse bad input and unfinished answers.

The functions of the same name in ``risk_parity`` and ``robust`` are kept exactly as they
were for the recorded market tests. They can return weights when a value is missing or the
solver stopped early. The versions here call them, then check the answer:

* missing or unusable input raises ``InputError``;
* an answer outside its tolerance raises ``ConvergenceError``.

For the two concave problems the check is an upper bound on how far the objective can be
from its best value, so it does not depend on what the solver reports about itself.
"""
import logging

import numpy as np
from scipy.optimize import linprog, minimize

from . import risk_parity, robust
from ..errors import ConvergenceError, InputError, SolverError

__all__ = ["erc_weights", "inverse_vol", "robust_weights", "scenario_weights"]

log = logging.getLogger(__name__)


def _array(name, value, ndim):
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise InputError(f"{name} must be numeric") from error
    if a.ndim != ndim or not a.size:
        raise InputError(f"{name} must be a nonempty array with {ndim} dimension(s)")
    bad = int(np.sum(~np.isfinite(a)))
    if bad:
        raise InputError(f"{name} has {bad} missing or infinite value(s)")
    return a


def _covariance(cov, size=None):
    s = _array("cov", cov, 2)
    if s.shape[0] != s.shape[1] or (size is not None and len(s) != size):
        raise InputError("cov must be square and match the number of assets")
    scale = np.max(np.abs(s))
    if np.max(np.abs(s - s.T)) > 1e-8 * scale:
        raise InputError("cov must be symmetric")
    if np.any(np.diag(s) <= 0):
        raise InputError("cov must have positive variances")
    if np.linalg.eigvalsh(s)[0] < -1e-8 * scale:
        raise InputError("cov has a negative eigenvalue, so it is not a covariance matrix")
    return s


def _settings(positive=(), nonnegative=()):
    for name, value in (*positive, *nonnegative):
        if not np.isscalar(value) or not np.isfinite(value) or value < 0:
            raise InputError(f"{name} must be a finite number that is not negative")
    for name, value in positive:
        if value == 0:
            raise InputError(f"{name} must be positive")


def _accept(name, w, gap, limit):
    if not np.all(np.isfinite(w)) or abs(w.sum() - 1.0) > 1e-8 or w.min() < -1e-12:
        raise SolverError(f"{name}: the solver returned weights that are not a portfolio")
    if not gap <= limit:
        raise ConvergenceError(f"{name}: gap {gap:.1e} is above the tolerance {limit:.1e}")
    log.debug("%s: %d assets, gap %.1e", name, w.size, gap)
    return w


def inverse_vol(cov):
    """Inverse-volatility weights."""
    return risk_parity.inverse_vol(_covariance(cov))


def erc_weights(cov, budgets=None, tol=1e-12, max_iter=10000, gap_tol=1e-8):
    """Risk-budgeting weights whose risk shares are within ``gap_tol`` of the budgets."""
    s = _covariance(cov)
    n = len(s)
    _settings(positive=(("tol", tol), ("max_iter", max_iter), ("gap_tol", gap_tol)))
    if n < 2:
        raise InputError("at least two assets are required")
    b = np.full(n, 1.0 / n) if budgets is None else _array("budgets", budgets, 1)
    if b.shape != (n,) or np.any(b <= 0):
        raise InputError("budgets must be positive, one for each asset")
    w = risk_parity.erc_weights(s, b, tol, max_iter)
    risk = w * (s @ w)
    return _accept("erc_weights", w, float(np.max(np.abs(risk / risk.sum() - b / b.sum()))), gap_tol)


def robust_weights(mu, cov, kappa=0.0, rho=0.0, gamma=0.0, lam=2.0,
                   tol=1e-12, max_iter=20000, gap_tol=5e-6):
    """Robust weights whose objective is within ``gap_tol`` of the best value.

    The objective is in units of return per period, as ``mu`` is.
    """
    m = _array("mu", mu, 1)
    s = _covariance(cov, m.size)
    _settings(positive=(("lam", lam), ("tol", tol), ("max_iter", max_iter), ("gap_tol", gap_tol)),
              nonnegative=(("kappa", kappa), ("rho", rho), ("gamma", gamma)))
    w = robust.robust_weights(m, s, kappa, rho, gamma, lam, tol, max_iter)
    # For a concave objective on the simplex, best - f(w) <= max_i g_i - g'w.
    g = m - lam * (s @ w + rho * w) - gamma * w - kappa * w / np.linalg.norm(w)
    return _accept("robust_weights", w, float(g.max() - g @ w), gap_tol)


def scenario_weights(scenarios, cov, lam=2.0, gap_tol=1e-6):
    """Worst-scenario weights whose objective is within ``gap_tol`` of the best value.

    The subgradient method in ``robust`` keeps moving near the optimum, so its answer is
    used as a start and then refined. Weights can differ slightly from that function's.
    """
    m = _array("scenarios", scenarios, 2)
    count, n = m.shape
    s = _covariance(cov, n)
    _settings(positive=(("lam", lam), ("gap_tol", gap_tol)))
    start = robust.scenario_weights(m, s, lam)
    fit = minimize(lambda z: 0.5 * lam * z[:n] @ s @ z[:n] - z[n], np.r_[start, (m @ start).min()],
                   jac=lambda z: np.r_[lam * s @ z[:n], -1.0], method="SLSQP",
                   bounds=[(0.0, 1.0)] * n + [(None, None)],
                   constraints=[{"type": "eq", "fun": lambda z: z[:n].sum() - 1.0,
                                 "jac": lambda z: np.r_[np.ones(n), 0.0]},
                                {"type": "ineq", "fun": lambda z: m @ z[:n] - z[n],
                                 "jac": lambda z: np.c_[m, -np.ones(count)]}],
                   options={"ftol": 1e-14, "maxiter": 1000})
    value = lambda w: float((m @ w).min() - 0.5 * lam * w @ s @ w)
    w = start
    if np.all(np.isfinite(fit.x)) and fit.x[:n].max() > 0:
        refined = np.maximum(fit.x[:n], 0.0)
        refined /= refined.sum()
        w = max(start, refined, key=value)
    # Any mixture p of the scenarios bounds the best value; a linear program finds the
    # tightest bound: min over p of max_i (M'p - lam S w)_i + lam w'Sw - min_s (M w)_s.
    risk = lam * s @ w
    bound = linprog(np.r_[np.zeros(count), 1.0], A_ub=np.c_[m.T, -np.ones(n)], b_ub=risk,
                    A_eq=np.r_[np.ones(count), 0.0][None, :], b_eq=[1.0],
                    bounds=[(0.0, None)] * count + [(None, None)], method="highs")
    if not bound.success:
        raise SolverError(f"scenario_weights: the answer could not be checked: {bound.message}")
    return _accept("scenario_weights", w, float(bound.fun + w @ risk - (m @ w).min()), gap_tol)
