"""Robust and distributionally robust portfolio choice.

Objective (long-only, fully invested): maximise over the simplex

    mu' w - kappa * ||w||_2 - lambda * (w' S w + rho * ||w||_2^2) - gamma * ||w||_2^2

The ``kappa`` term is the worst case of an ellipsoidal mean uncertainty set
(equivalently a Wasserstein ball with a 2-norm ground metric), ``rho`` is a
spectral covariance-uncertainty penalty, and ``gamma`` is a ridge penalty.
With ``kappa=rho=gamma=0`` the problem is the nominal mean--variance problem.
"""
import numpy as np

__all__ = ["project_simplex", "estimate", "nominal_weights", "robust_weights",
           "worst_case_return", "scenario_weights", "certainty_equivalent",
           "turnover"]


def project_simplex(v):
    """Euclidean projection of ``v`` onto the probability simplex."""
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or v.size == 0:
        raise ValueError("one-dimensional vector required")
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, v.size + 1) > (css - 1.0))[0][-1]
    theta = (css[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def estimate(returns, shrink=0.0):
    """Sample mean and covariance with optional diagonal shrinkage."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2 or r.shape[1] < 2:
        raise ValueError("periods x assets matrix required")
    mu = r.mean(axis=0)
    s = np.cov(r, rowvar=False, ddof=1)
    if shrink:
        if not 0 <= shrink <= 1:
            raise ValueError("shrinkage in [0, 1] required")
        s = (1.0 - shrink) * s + shrink * np.diag(np.diag(s))
    return mu, s


def _objective(w, mu, cov, kappa, rho, gamma, lam=2.0):
    return (float(w @ mu) - kappa * float(np.linalg.norm(w))
            - 0.5 * lam * (float(w @ cov @ w) + rho * float(w @ w))
            - 0.5 * gamma * float(w @ w))


def nominal_weights(mu, cov, lam=2.0):
    """Mean--variance weights on the simplex (the constrained optimum).

    The unconstrained solution ``inv(cov) mu / lam`` is projected only when it
    is feasible; in general the constrained optimum is found by the same solver
    used for the robust problem with all penalties set to zero.
    """
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if cov.shape != (mu.size, mu.size) or lam <= 0:
        raise ValueError("covariance shape must match mu and lam > 0")
    return robust_weights(mu, cov, 0.0, 0.0, 0.0, lam)


def robust_weights(mu, cov, kappa=0.0, rho=0.0, gamma=0.0, lam=2.0,
                   tol=1e-12, max_iter=20000):
    """Maximise the robust objective on the simplex.

    Solved with a sequential least-squares program when SciPy is available and
    with projected gradient ascent otherwise. The two paths return the same
    point to solver tolerance.
    """
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = mu.size
    if cov.shape != (n, n) or lam <= 0 or min(kappa, rho, gamma) < 0:
        raise ValueError("shapes and nonnegative penalties required")
    try:
        from scipy.optimize import minimize
    except ImportError:  # pragma: no cover - SciPy is a project dependency
        minimize = None
    if minimize is not None:
        def neg(w):
            return -_objective(w, mu, cov, kappa, rho, gamma, lam)

        def grad(w):
            g = mu - lam * (cov @ w + rho * w) - gamma * w
            if kappa > 0:
                norm = float(np.linalg.norm(w))
                if norm > 0:
                    g = g - kappa * w / norm
            return -g
        result = minimize(neg, np.full(n, 1.0 / n), jac=grad, method="SLSQP",
                          bounds=[(0.0, 1.0)] * n,
                          constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                        "jac": lambda w: np.ones_like(w)}],
                          options={"ftol": tol, "maxiter": 1000})
        w = np.maximum(result.x, 0.0)
        return w / w.sum()
    w = np.full(n, 1.0 / n)
    step = 1.0 / (lam * (np.linalg.eigvalsh(cov).max() + rho + gamma) + 1e-12)
    for _ in range(max_iter):
        g = mu - lam * (cov @ w + rho * w) - gamma * w
        if kappa > 0:
            norm = float(np.linalg.norm(w))
            if norm > 0:
                g = g - kappa * w / norm
        new = project_simplex(w + step * g / (1.0 + step))
        if np.max(np.abs(new - w)) < tol:
            w = new
            break
        w = new
    return w


def worst_case_return(w, mu, kappa=0.0):
    """Worst-case return over ``{mu + d : ||d||_2 <= kappa}``."""
    w = np.asarray(w, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if w.shape != mu.shape or kappa < 0:
        raise ValueError("matching shapes and nonnegative kappa required")
    return float(w @ mu) - kappa * float(np.linalg.norm(w))


def scenario_weights(scenarios, cov, lam=2.0, tol=1e-10, max_iter=5000):
    """Maximise the worst scenario mean net of variance on the simplex.

    ``scenarios`` is ``S x n``; the problem is
    ``max_w min_s (mu_s' w) - 0.5 lam w' S w``, solved by projected subgradient
    ascent, which assigns the subgradient of the active worst scenario.
    """
    m = np.asarray(scenarios, dtype=float)
    s = np.asarray(cov, dtype=float)
    if m.ndim != 2 or s.shape != (m.shape[1], m.shape[1]):
        raise ValueError("scenarios S x n and covariance n x n required")
    if lam <= 0:
        raise ValueError("positive lam required")
    n = m.shape[1]
    w = np.full(n, 1.0 / n)
    step = 1.0 / (lam * np.linalg.eigvalsh(s).max() + 1.0)
    for _ in range(max_iter):
        values = m @ w
        worst = int(np.argmin(values))
        grad = m[worst] - lam * s @ w
        new = project_simplex(w + step * grad)
        if np.max(np.abs(new - w)) < tol:
            w = new
            break
        w = new
    return w


def certainty_equivalent(w, mu, cov, lam=2.0):
    """Mean--variance certainty equivalent ``mu'w - 0.5 lam w'Sw``."""
    w = np.asarray(w, dtype=float)
    return float(w @ mu) - 0.5 * lam * float(w @ np.asarray(cov) @ w)


def turnover(weights):
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or w.shape[1] < 2:
        return 0.0
    return float(np.mean(np.sum(np.abs(np.diff(w, axis=0)), axis=1)))
