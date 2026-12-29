"""Gaussian sampling that gives the same draws on every machine.

``Generator.multivariate_normal`` factorises the covariance with a singular value
decomposition. The sign of each singular vector is arbitrary and differs between
linear-algebra libraries, so one seed can give different samples on different
computers. Two samplers avoid this:

* ``cholesky_multivariate_normal`` uses the Cholesky factor, which is unique for a
  positive-definite covariance. Prefer it for new work.
* ``reproducible_multivariate_normal`` keeps the eigenvector form but orients each vector
  so that its first nonzero entry is negative. It reproduces the samples first used in
  Chapter 1 and in the main Chapter 13 experiment.
"""

from __future__ import annotations

import numpy as np


def _checked(mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, cov = np.asarray(mean, dtype=float), np.asarray(cov, dtype=float)
    if mean.ndim != 1 or cov.shape != (mean.size, mean.size):
        raise ValueError("cov must be square and match the length of mean")
    if not np.isfinite(mean).all() or not np.isfinite(cov).all():
        raise ValueError("mean and cov must be finite")
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-14 * np.abs(cov).max()):
        raise ValueError("cov must be symmetric")
    return mean, cov


def cholesky_multivariate_normal(
    rng: np.random.Generator, mean: np.ndarray, cov: np.ndarray, size: int | None = None
) -> np.ndarray:
    """Draw ``size`` Gaussian vectors, or one vector when ``size`` is None."""
    mean, cov = _checked(mean, cov)
    try:
        factor = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as error:
        raise ValueError("cov must be positive definite") from error
    shape = (mean.size,) if size is None else (size, mean.size)
    return mean + rng.standard_normal(shape) @ factor.T


def reproducible_multivariate_normal(
    rng: np.random.Generator, mean: np.ndarray, cov: np.ndarray, size: int | None = None
) -> np.ndarray:
    """Draw ``size`` Gaussian vectors, or one vector when ``size`` is None.

    The eigenvalues of ``cov`` must be distinct: repeated eigenvalues leave the
    vectors themselves undetermined, which no sign rule can repair.
    """
    mean, cov = _checked(mean, cov)
    values, vectors = np.linalg.eigh(cov)
    values, vectors = values[::-1], vectors[:, ::-1].T
    if values[-1] <= 0:
        raise ValueError("cov must be positive definite")
    if np.any(-np.diff(values) < 1e-8 * values[0]):
        raise ValueError("cov has repeated eigenvalues; its factor is not unique")
    first = np.argmax(np.abs(vectors) > 1e-10, axis=1)
    signs = np.where(vectors[np.arange(mean.size), first] > 0, -1.0, 1.0)
    shape = (mean.size,) if size is None else (size, mean.size)
    draws = rng.standard_normal(shape)
    return mean + (draws * np.sqrt(values)) @ (signs[:, None] * vectors)
