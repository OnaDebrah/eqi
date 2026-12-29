"""Gaussian mean updating and an exhaustive small-universe allocation oracle."""
from itertools import combinations
import numpy as np
from numpy.typing import ArrayLike, NDArray


def _spd(value: ArrayLike, n: int, name: str) -> NDArray[np.float64]:
    a = np.asarray(value, dtype=float)
    if a.shape != (n, n) or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite square matrix")
    if not np.allclose(a, a.T, rtol=1e-10, atol=1e-14):
        raise ValueError(f"{name}: expected symmetric matrix")
    try:
        np.linalg.cholesky(a)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name}: expected positive definite matrix") from error
    return (a+a.T)/2


def posterior(prior: ArrayLike, prior_covariance: ArrayLike,
              views: ArrayLike, targets: ArrayLike,
              view_covariance: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Posterior mean and covariance of the unknown mean, not realized returns.

    prior is N, prior_covariance N by N, views K by N, targets K,
    view_covariance K by K. Covariances must be SPD. Errors are independent
    of the prior mean uncertainty. Zero views return copies of the prior.
    Exact views are outside this finite-SPD interface.
    """
    pi, p, q = (np.asarray(x, dtype=float) for x in (prior, views, targets))
    if pi.ndim != 1 or not pi.size or not np.isfinite(pi).all():
        raise ValueError("expected finite nonempty prior vector")
    v = _spd(prior_covariance, pi.size, "prior covariance")
    if (p.ndim != 2 or p.shape[1] != pi.size or q.shape != (p.shape[0],)
            or not np.isfinite(p).all() or not np.isfinite(q).all()):
        raise ValueError("incompatible finite views and targets")
    omega = _spd(view_covariance, len(q), "view covariance")
    if not len(q):
        return pi.copy(), v.copy()
    cross = v @ p.T
    innovation_cov = p @ cross + omega
    gain = np.linalg.solve(innovation_cov, cross.T).T
    mean = pi + gain @ (q-p@pi)
    # Joseph form preserves the two positive-semidefinite contributions.
    residual_map = np.eye(pi.size)-gain@p
    covariance = residual_map@v@residual_map.T + gain@omega@gain.T
    return mean, (covariance+covariance.T)/2


def simplex_utility(mean: ArrayLike, covariance: ArrayLike,
                    risk_aversion: float = 3.) -> NDArray[np.float64]:
    """Maximize w'mean - risk_aversion/2 w'covariance w on the unit simplex.

    Exhaustive active-set reference for 1 <= N <= 12, O(2**N * N**3).
    All feasible supports are evaluated; no iterative tolerance or warm start.
    Returns nonnegative weights summing to one, with rounding tolerance 1e-12.
    """
    mu = np.asarray(mean, dtype=float)
    if mu.ndim != 1 or not 1 <= mu.size <= 12 or not np.isfinite(mu).all():
        raise ValueError("expected 1 to 12 finite asset means")
    if not np.isfinite(risk_aversion) or risk_aversion <= 0:
        raise ValueError("risk aversion must be positive")
    cov = _spd(covariance, len(mu), "return covariance")
    best_value, best = -np.inf, None
    for size in range(1,len(mu)+1):
        for support in combinations(range(len(mu)),size):
            idx = np.array(support)
            sub = cov[np.ix_(idx,idx)]
            x = np.linalg.solve(sub, mu[idx])
            z = np.linalg.solve(sub, np.ones(size))
            multiplier = (x.sum()-risk_aversion)/z.sum()
            active = (x-multiplier*z)/risk_aversion
            if active.min() < -1e-12:
                continue
            w = np.zeros(len(mu))
            w[idx] = np.maximum(active,0)
            w /= w.sum()
            value = float(w@mu-risk_aversion/2*w@cov@w)
            if value > best_value:
                best_value,best=value,w
    return best
