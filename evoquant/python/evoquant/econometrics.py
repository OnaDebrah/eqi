"""Small reference kernels for complete, equally indexed observation sequences."""
import numpy as np
from scipy.linalg import solve_toeplitz


def yule_walker(series, order):
    """Fit centered AR coefficients using biased sample autocovariances."""
    x = np.asarray(series, dtype=float)
    if x.ndim != 1 or not 1 <= order < len(x) or not np.isfinite(x).all():
        raise ValueError("expected finite scalar observations and a feasible order")
    x = x - x.mean()
    cov = np.array([x[k:] @ x[:len(x)-k] / len(x) for k in range(order+1)])
    if cov[0] == 0:
        raise ValueError("constant series has unidentified AR coefficients")
    return solve_toeplitz(cov[:-1], cov[1:])


def autoregressive_forecast(history):
    """Conditional Gaussian AR(1) or VAR(1) mean with unrestricted intercept."""
    y = np.asarray(history, dtype=float)
    if y.ndim != 2 or len(y) <= y.shape[1]+1 or not np.isfinite(y).all():
        raise ValueError("expected a finite observations-by-variables matrix")
    design = np.column_stack((np.ones(len(y)-1), y[:-1]))
    coefficients, _, rank, _ = np.linalg.lstsq(design, y[1:], rcond=None)
    if rank != design.shape[1]:
        raise ValueError("lag design is rank deficient")
    return np.r_[1, y[-1]] @ coefficients


def filter_step(mean, variance, observation, *, phi, intercept, q, r):
    """Scalar Gaussian prediction and update. q and r are variances."""
    if not np.isfinite([mean, variance, observation, phi, intercept, q, r]).all():
        raise ValueError("expected finite inputs")
    if min(variance, q) < 0 or r <= 0:
        raise ValueError("invalid variance")
    prior = intercept + phi*mean
    prior_var = phi**2*variance + q
    gain = prior_var / (prior_var+r)
    return prior + gain*(observation-prior), gain*r


def johansen_trace_pair(levels):
    """Two-variable trace statistics, unrestricted constant and one lagged change."""
    y = np.asarray(levels, dtype=float)
    if y.ndim != 2 or y.shape[1] != 2 or len(y) < 10 or not np.isfinite(y).all():
        raise ValueError("expected at least ten paired finite observations")
    delta = np.diff(y, axis=0)
    design = np.column_stack((np.ones(len(delta)-1), delta[:-1]))
    bases = []
    for block in (delta[1:], y[1:-1]):
        coef, _, rank, _ = np.linalg.lstsq(design, block, rcond=None)
        residual = block - design @ coef
        if rank != 3 or np.linalg.matrix_rank(residual) != 2:
            raise ValueError("rank deficient Johansen design")
        bases.append(np.linalg.qr(residual, mode="reduced")[0])
    correlations = np.linalg.svd(bases[0].T @ bases[1], compute_uv=False)
    if np.any(correlations >= 1):
        raise ValueError("perfect canonical correlation")
    terms = -len(design)*np.log1p(-correlations**2)
    return np.cumsum(terms[::-1])[::-1]
