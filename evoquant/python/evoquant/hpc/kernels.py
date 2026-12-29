"""Numerical kernels and accuracy primitives for the high-performance chapter.

Everything here is reference code: it is written to be readable and to be the
oracle against which the compiled and vectorised variants are checked. The
benchmarks in ``research/experiments/ch42`` compare these implementations with
each other, never with an unnamed library.

Conventions
-----------
* ``W`` is ``(B, N)`` weights, ``S`` is ``(N, N)`` symmetric, ``X`` is ``(T, N)``
  returns with rows as observations.
* Times are seconds, measured by the caller; this module never times itself.
* Summation helpers are deliberately written as loops so that the compiler or
  the interpreter cannot replace them with a pairwise sum: the point of
  :func:`sum_naive` is that it is naive.
"""
from __future__ import annotations

import numpy as np

__all__ = ["quadratic_form_loops", "quadratic_form_lists",
           "quadratic_form_rows", "quadratic_form_blas",
           "covariance_loops", "covariance_numpy", "sum_naive", "sum_kahan",
           "variance_two_pass", "variance_naive", "variance_welford",
           "mc_terminal_loop", "mc_terminal_vectorised", "mc_antithetic",
           "black_scholes_call", "relative_error"]


# --------------------------------------------------------------------------- #
# Quadratic forms: the risk kernel of a portfolio
# --------------------------------------------------------------------------- #
def quadratic_form_loops(W: np.ndarray, S: np.ndarray) -> np.ndarray:
    """``w' S w`` for every row of ``W``, written as three explicit loops."""
    W = np.asarray(W, dtype=float)
    S = np.asarray(S, dtype=float)
    if W.ndim != 2 or S.ndim != 2 or S.shape[0] != S.shape[1] \
            or S.shape[0] != W.shape[1]:
        raise ValueError("W is (B, N) and S is (N, N)")
    B, N = W.shape
    out = np.empty(B)
    for b in range(B):
        total = 0.0
        for i in range(N):
            w_i = W[b, i]
            if w_i == 0.0:
                continue
            row_sum = 0.0
            for j in range(N):
                row_sum += S[i, j] * W[b, j]
            total += w_i * row_sum
        out[b] = total
    return out


def quadratic_form_lists(W: np.ndarray, S: np.ndarray) -> np.ndarray:
    """The same quantity with the data copied into Python lists first.

    Scalar indexing of a NumPy array costs about a microsecond; indexing a list
    costs about fifty nanoseconds. The variant exists to separate the cost of
    the language from the cost of the container.
    """
    Wl = np.asarray(W, dtype=float).tolist()
    Sl = np.asarray(S, dtype=float).tolist()
    n = len(Sl)
    out = []
    for w in Wl:
        total = 0.0
        for i in range(n):
            w_i = w[i]
            if w_i == 0.0:
                continue
            row = Sl[i]
            row_sum = 0.0
            for j in range(n):
                row_sum += row[j] * w[j]
            total += w_i * row_sum
        out.append(total)
    return np.asarray(out)


def quadratic_form_rows(W: np.ndarray, S: np.ndarray) -> np.ndarray:
    """The same quantity with one NumPy call per portfolio."""
    W = np.asarray(W, dtype=float)
    S = np.asarray(S, dtype=float)
    if W.ndim != 2 or S.ndim != 2 or S.shape[0] != S.shape[1] \
            or S.shape[0] != W.shape[1]:
        raise ValueError("W is (B, N) and S is (N, N)")
    out = np.empty(W.shape[0])
    for b in range(W.shape[0]):
        w = W[b]
        out[b] = float(w @ (S @ w))
    return out


def quadratic_form_blas(W: np.ndarray, S: np.ndarray) -> np.ndarray:
    """The same quantity as one matrix product, ``diag(W S W')``."""
    W = np.asarray(W, dtype=float)
    S = np.asarray(S, dtype=float)
    if W.ndim != 2 or S.ndim != 2 or S.shape[0] != S.shape[1] \
            or S.shape[0] != W.shape[1]:
        raise ValueError("W is (B, N) and S is (N, N)")
    WS = W @ S
    return np.einsum("ij,ij->i", WS, W)


# --------------------------------------------------------------------------- #
# Covariance: the O(T N^2) kernel
# --------------------------------------------------------------------------- #
def covariance_loops(X: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Sample covariance by the textbook triple loop over pairs of assets."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] <= ddof:
        raise ValueError("X is (T, N) with T > ddof")
    T, N = X.shape
    mean = X.mean(axis=0)
    Xc = X - mean
    out = np.empty((N, N))
    for i in range(N):
        for j in range(i, N):
            s = 0.0
            for t in range(T):
                s += Xc[t, i] * Xc[t, j]
            s /= (T - ddof)
            out[i, j] = s
            out[j, i] = s
    return out


def covariance_numpy(X: np.ndarray, ddof: int = 1) -> np.ndarray:
    """The same quantity as one BLAS product of the centred panel."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] <= ddof:
        raise ValueError("X is (T, N) with T > ddof")
    Xc = X - X.mean(axis=0)
    return (Xc.T @ Xc) / (X.shape[0] - ddof)


# --------------------------------------------------------------------------- #
# Summation and variance: accuracy primitives
# --------------------------------------------------------------------------- #
def sum_naive(x: np.ndarray) -> float:
    """Left-to-right accumulation in float64."""
    total = 0.0
    for v in x:
        total += float(v)
    return total


def sum_kahan(x: np.ndarray) -> float:
    """Compensated (Kahan--Babuška) accumulation in float64."""
    total = 0.0
    comp = 0.0
    for v in x:
        y = float(v) - comp
        t = total + y
        comp = (t - total) - y
        total = t
    return total


def variance_naive(x: np.ndarray) -> float:
    """One-pass ``E[x^2] - E[x]^2``; catastrophic cancellation for a large mean."""
    arr = np.asarray(x, dtype=float)
    if arr.size < 2:
        raise ValueError("at least two observations required")
    n = float(arr.size)
    mean = sum_naive(arr) / n
    mean_sq = sum_naive(arr * arr) / n
    return float(mean_sq - mean * mean)


def variance_two_pass(x: np.ndarray) -> float:
    """Two passes: the mean first, then the centred sum of squares."""
    arr = np.asarray(x, dtype=float)
    if arr.size < 2:
        raise ValueError("at least two observations required")
    mean = arr.mean()
    centred = arr - mean
    return float((centred @ centred) / (arr.size - 1))


def variance_welford(x: np.ndarray) -> float:
    """Welford's single-pass recurrence, which cannot cancel."""
    arr = np.asarray(x, dtype=float)
    if arr.size < 2:
        raise ValueError("at least two observations required")
    mean = 0.0
    m2 = 0.0
    count = 0
    for v in arr:
        count += 1
        delta = float(v) - mean
        mean += delta / count
        m2 += delta * (float(v) - mean)
    return float(m2 / (arr.size - 1))


def relative_error(estimate: float, truth: float) -> float:
    """``|estimate - truth| / |truth|`` with a guard for a zero truth."""
    if truth == 0.0:
        raise ValueError("relative error is undefined for a zero truth")
    return float(abs(estimate - truth) / abs(truth))


# --------------------------------------------------------------------------- #
# Monte Carlo: the embarrassingly parallel kernel
# --------------------------------------------------------------------------- #
def black_scholes_call(S0: float, K: float, r: float, sigma: float,
                       T: float) -> float:
    """Closed-form call price, the oracle for the simulation."""
    from math import erf, exp, log, sqrt
    if S0 <= 0 or K <= 0 or sigma <= 0 or T <= 0:
        raise ValueError("S0, K, sigma and T must be positive")
    d1 = (log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    cdf = lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0)))
    return S0 * cdf(d1) - K * exp(-r * T) * cdf(d2)


def mc_terminal_loop(z: np.ndarray, S0: float, K: float, r: float,
                     sigma: float, T: float) -> float:
    """Discounted call payoff accumulated path by path in Python."""
    total = 0.0
    for v in z:
        s = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * float(v))
        total += max(s - K, 0.0)
    return float(np.exp(-r * T) * total / z.size)


def mc_terminal_vectorised(z: np.ndarray, S0: float, K: float, r: float,
                           sigma: float, T: float) -> float:
    """The same estimator with every path evaluated at once."""
    s = S0 * np.exp((r - 0.5 * sigma ** 2) * T
                    + sigma * np.sqrt(T) * np.asarray(z, dtype=float))
    return float(np.exp(-r * T) * np.maximum(s - K, 0.0).mean())


def mc_antithetic(z: np.ndarray, S0: float, K: float, r: float, sigma: float,
                  T: float) -> float:
    """Antithetic sampling: each draw is paired with its mirror image."""
    z = np.asarray(z, dtype=float)
    return 0.5 * (mc_terminal_vectorised(z, S0, K, r, sigma, T)
                  + mc_terminal_vectorised(-z, S0, K, r, sigma, T))
