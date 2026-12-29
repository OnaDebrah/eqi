"""Linear factor fitting and portfolio risk under explicit covariance inputs."""
import numpy as np


def factor_fit(factors, returns):
    f = np.asarray(factors, dtype=float)
    y = np.asarray(returns, dtype=float)
    if (f.ndim != 2 or y.ndim != 2 or len(f) != len(y) or len(f) <= f.shape[1]+1
            or not f.size or not y.size or not np.isfinite(f).all() or not np.isfinite(y).all()):
        raise ValueError("use finite aligned factor and return matrices")
    design = np.column_stack((np.ones(len(f)), f))
    coefficient, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("factor design is rank deficient")
    residual = y-design@coefficient
    return coefficient[0], coefficient[1:].T, residual


def factor_risk(weights, loadings, factor_covariance, residual_covariance):
    w = np.asarray(weights, dtype=float)
    b = np.asarray(loadings, dtype=float)
    c = np.asarray(factor_covariance, dtype=float)
    d = np.asarray(residual_covariance, dtype=float)
    if (b.ndim != 2 or w.shape != (b.shape[0],) or c.shape != (b.shape[1],b.shape[1])
            or d.shape != (len(w),len(w))):
        raise ValueError("incompatible dimensions")
    for covariance in (c,d):
        if (not np.isfinite(covariance).all() or not np.allclose(covariance,covariance.T)
                or np.linalg.eigvalsh(covariance).min() < -1e-10):
            raise ValueError("covariance must be finite symmetric positive semidefinite")
    if not np.isfinite(w).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite positions or loadings")
    exposure = b.T@w
    common = float(exposure@c@exposure)
    residual = float(w@d@w)
    return common, residual
