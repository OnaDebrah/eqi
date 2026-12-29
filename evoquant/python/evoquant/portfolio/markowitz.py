"""Reference mean-variance optimization; returns and covariance use matching periods."""
import numpy as np
from ..errors import SolverError


def _inputs(mu, cov):
    m, s = np.asarray(mu, dtype=float), np.asarray(cov, dtype=float)
    if m.ndim != 1 or not m.size or s.shape != (m.size, m.size) or not np.isfinite(m).all() or not np.isfinite(s).all():
        raise ValueError('invalid dimensions or nonfinite inputs')
    if not np.allclose(s, s.T, rtol=1e-10, atol=1e-12):
        raise ValueError('covariance must be symmetric')
    np.linalg.cholesky(s)
    return m, s


def minimum_variance(cov):
    s = np.asarray(cov, dtype=float)
    m, s = _inputs(np.zeros(len(s)), s)
    x = np.linalg.solve(s, np.ones(len(m)))
    return x / x.sum()


def target_return(mu, cov, target):
    m, s = _inputs(mu, cov)
    if not np.isfinite(target):
        raise ValueError('nonfinite target')
    a = np.column_stack((np.ones(len(m)), m))
    if np.linalg.matrix_rank(a) < 2:
        raise ValueError('return constraint is redundant or infeasible')
    x = np.linalg.solve(s, a)
    return x @ np.linalg.solve(a.T @ x, [1., target])


def tangency(mu, cov, rf=0.):
    m, s = _inputs(mu, cov)
    if not np.isfinite(rf):
        raise ValueError('nonfinite risk-free rate')
    x = np.linalg.solve(s, m-rf)
    if x.sum() <= 1e-12:
        raise ValueError('positive normalization required for tangency')
    return x / x.sum()


def long_only_minimum_variance(cov):
    from scipy.optimize import minimize
    s = np.asarray(cov, dtype=float)
    _, s = _inputs(np.zeros(len(s)), s)
    n = len(s)
    scale = np.max(np.diag(s))
    q = s / scale
    res = minimize(lambda w: w @ q @ w, np.ones(n)/n, jac=lambda w: 2*q@w,
                   bounds=[(0.,1.)]*n, constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)}],
                   method='SLSQP', options={'ftol':1e-12,'maxiter':1000})
    if not res.success or abs(res.x.sum()-1)>1e-8 or min(res.x)<-1e-8:
        raise SolverError(res.message)
    return res.x
