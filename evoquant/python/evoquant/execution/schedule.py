"""Optimal trade execution: Almgren--Chriss schedules, TWAP, VWAP and moments.

Model
-----
Liquidate ``X`` shares over ``T`` days in ``N`` equal intervals of ``tau =
T/N``. Holdings ``x_k`` (``x_0 = X``, ``x_N = 0``) trade ``n_k = x_{k-1} -
x_k`` shares in interval ``k``. Prices are in currency per share, time in days.

The mid price follows an arithmetic random walk with dollar volatility
``sigma`` per square-root day, a permanent impact ``gamma`` per unit of trading
rate, and a temporary impact ``eta`` plus a fixed cost ``epsilon`` per share::

    S_k   = S_{k-1} + sigma*sqrt(tau)*xi_k - tau*gamma*(n_k/tau)
    S_hat = S_{k-1} - eta*(n_k/tau) - epsilon*sign(n_k)

so that the implementation shortfall of a sell is::

    IS = 0.5*gamma*X^2 + sum_k (eta_eff/tau) * n_k^2 + epsilon*X
         - sigma*sqrt(tau) * sum_j xi_j * x_j
    eta_eff = eta - 0.5*gamma*tau

and therefore ``E[IS] = 0.5*gamma*X^2 + sum_k (eta_eff/tau) n_k^2 +
epsilon*X`` and ``Var[IS] = sigma^2*tau*sum_{j=1}^{N-1} x_j^2``. The chapter
derives these identities; this module evaluates them and solves the
mean-variance problem

    min_x  E[IS] + lam*Var[IS] + alpha*sum_k n_k*t_{k-1/2}

with ``alpha`` the expected adverse drift per day (the cost of urgency) and
``lam`` the risk aversion. All functions raise ``ValueError`` on inputs that
would make the problem ill-posed rather than returning a silent NaN.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Sequence

import numpy as np

__all__ = ["ExecutionProblem", "frontier", "participation_rates",
           "solve_tridiagonal", "trade_list"]


def solve_tridiagonal(lower: Sequence[float], diag: Sequence[float],
                      upper: Sequence[float], rhs: Sequence[float]) -> np.ndarray:
    """Thomas algorithm for a tridiagonal system; O(n) time and memory."""
    a = np.asarray(lower, dtype=float)
    b = np.asarray(diag, dtype=float)
    c = np.asarray(upper, dtype=float)
    d = np.asarray(rhs, dtype=float)
    n = b.size
    if not (a.size == c.size == d.size == n):
        raise ValueError("coefficient arrays must have equal length")
    if n == 0:
        raise ValueError("empty system")
    if np.any(np.abs(b) == 0.0):
        raise ValueError("zero diagonal element")
    cp = np.empty(n)
    dp = np.empty(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        if m == 0.0:
            raise ValueError("singular tridiagonal system")
        cp[i] = c[i] / m
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


@dataclass(frozen=True)
class ExecutionProblem:
    """A liquidation problem with linear temporary and permanent impact.

    Parameters
    ----------
    quantity : float
        Shares to sell, ``X > 0``.
    horizon : float
        Days over which to trade, ``T > 0``.
    intervals : int
        Number of equal trading intervals, ``N >= 1``.
    volatility : float
        Dollar volatility per square-root day, ``sigma >= 0``.
    temporary : float
        Temporary impact ``eta`` in currency per (share/day), ``> 0``.
    permanent : float
        Permanent impact ``gamma`` in currency per (share/day), ``>= 0``.
    risk_aversion : float
        ``lam >= 0`` in inverse currency; ``0`` is risk-neutral.
    fixed_cost : float
        ``epsilon >= 0`` currency per share (fees, half-spread).
    """

    quantity: float
    horizon: float
    intervals: int
    volatility: float
    temporary: float
    permanent: float = 0.0
    risk_aversion: float = 0.0
    fixed_cost: float = 0.0

    def __post_init__(self):
        if self.quantity <= 0:
            raise ValueError("quantity must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.intervals < 1:
            raise ValueError("intervals must be at least 1")
        if self.volatility < 0:
            raise ValueError("volatility must be non-negative")
        if self.temporary <= 0:
            raise ValueError("temporary impact must be positive")
        if self.permanent < 0:
            raise ValueError("permanent impact must be non-negative")
        if self.risk_aversion < 0:
            raise ValueError("risk aversion must be non-negative")
        if self.fixed_cost < 0:
            raise ValueError("fixed cost must be non-negative")
        if self.eta_effective <= 0:
            raise ValueError(
                "eta - gamma*tau/2 must be positive; the model is ill-posed")

    # -- grid and coefficients ------------------------------------------- #
    @property
    def tau(self) -> float:
        return self.horizon / self.intervals

    @property
    def eta_effective(self) -> float:
        return self.temporary - 0.5 * self.permanent * self.tau

    def times(self) -> np.ndarray:
        """Trade times ``t_{k-1/2}`` for ``k = 1..N``."""
        return (np.arange(self.intervals) + 0.5) * self.tau

    def liquidity_weights(self, eta_path: Sequence[float] | None) -> np.ndarray:
        """Per-interval effective impact ``a_k = eta_eff_k / tau``."""
        if eta_path is None:
            eta = np.full(self.intervals, self.temporary)
        else:
            eta = np.asarray(eta_path, dtype=float)
            if eta.shape != (self.intervals,):
                raise ValueError("eta_path must have one value per interval")
            if np.any(eta <= 0):
                raise ValueError("eta_path entries must be positive")
        a = (eta - 0.5 * self.permanent * self.tau) / self.tau
        if np.any(a <= 0):
            raise ValueError("eta_path too small relative to permanent impact")
        return a

    # -- schedules -------------------------------------------------------- #
    def twap(self) -> np.ndarray:
        """Linear (time-weighted) inventory path."""
        k = np.arange(self.intervals + 1)
        return self.quantity * (1.0 - k / self.intervals)

    def volume_schedule(self, profile: Sequence[float]) -> np.ndarray:
        """Risk-neutral schedule with trades proportional to interval volume."""
        v = np.asarray(profile, dtype=float)
        if v.shape != (self.intervals,):
            raise ValueError("profile must have one value per interval")
        if np.any(v <= 0):
            raise ValueError("profile entries must be positive")
        n = self.quantity * v / v.sum()
        return np.concatenate(([self.quantity], self.quantity - np.cumsum(n)))

    def optimal(self, alpha: float = 0.0,
                eta_path: Sequence[float] | None = None) -> np.ndarray:
        """Mean-variance optimal inventory path.

        Solves the first-order conditions of ``E[IS] + lam*Var[IS] +
        alpha*delay_cost`` exactly as a tridiagonal system.
        """
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        n_int = self.intervals
        if n_int == 1:
            return np.array([self.quantity, 0.0])
        a = self.liquidity_weights(eta_path)
        m = n_int - 1
        lower = np.empty(m)
        diag = np.empty(m)
        upper = np.empty(m)
        rhs = np.full(m, -0.5 * alpha * self.tau)
        for k in range(1, n_int):
            diag[k - 1] = a[k - 1] + a[k] + self.risk_aversion * self.volatility ** 2 * self.tau
            lower[k - 1] = -a[k - 1]
            upper[k - 1] = -a[k]
            if k == 1:
                rhs[k - 1] += a[0] * self.quantity
        lower[0] = 0.0     # no x_0 unknown: the boundary is in the right-hand side
        upper[-1] = 0.0    # no x_N unknown
        inner = solve_tridiagonal(lower, diag, upper, rhs)
        return np.concatenate(([self.quantity], inner, [0.0]))

    def analytic(self) -> np.ndarray:
        """Closed-form Almgren--Chriss path for constant ``eta`` and no alpha.

        ``x_k = X sinh(kappa (N-k)) / sinh(kappa N)`` with
        ``cosh(kappa) = 1 + lam*sigma^2*tau^2 / (2*eta_eff)``.
        """
        n_int = self.intervals
        k = np.arange(n_int + 1)
        if self.risk_aversion == 0.0 or self.volatility == 0.0:
            return self.quantity * (1.0 - k / n_int)
        cosh_kappa = 1.0 + (self.risk_aversion * self.volatility ** 2
                            * self.tau ** 2 / (2.0 * self.eta_effective))
        if cosh_kappa <= 1.0:
            return self.quantity * (1.0 - k / n_int)
        kappa = float(np.arccosh(cosh_kappa))
        if kappa > 350.0:            # underflow guard: immediate liquidation
            out = np.zeros(n_int + 1)
            out[0] = self.quantity
            return out
        return self.quantity * np.sinh(kappa * (n_int - k)) / np.sinh(kappa * n_int)

    # -- moments ---------------------------------------------------------- #
    def trade_list(self, x: Sequence[float]) -> np.ndarray:
        path = np.asarray(x, dtype=float)
        if path.shape != (self.intervals + 1,):
            raise ValueError("inventory path must have N+1 points")
        return -np.diff(path)

    def moments(self, x: Sequence[float], alpha: float = 0.0,
                eta_path: Sequence[float] | None = None) -> tuple[float, float]:
        """Exact mean and variance of the implementation shortfall."""
        n = self.trade_list(x)
        # The unconstrained optimum can leave the last inventory points slightly
        # below zero when the path has already reached the horizon, and an
        # urgency term makes that worse because the model then wants to finish
        # early. Deviations below one basis point of the order are treated as
        # numerical; a materially negative inventory, which would be a short
        # position, is rejected.
        if np.any(n < -1e-4 * self.quantity):
            raise ValueError("inventory path must be non-increasing")
        if eta_path is None:
            eta = np.full(self.intervals, self.temporary)
        else:
            eta = np.asarray(eta_path, dtype=float)
            if eta.shape != (self.intervals,):
                raise ValueError("eta_path must have one value per interval")
        mean = (0.5 * self.permanent * self.quantity ** 2
                + float(np.sum((eta / self.tau - 0.5 * self.permanent) * n ** 2))
                + self.fixed_cost * self.quantity
                + alpha * float(np.sum(n * self.times())))
        variance = (self.volatility ** 2 * self.tau
                    * float(np.sum(np.asarray(x, dtype=float)[1:-1] ** 2)))
        return mean, variance

    def objective(self, x: Sequence[float], alpha: float = 0.0,
                  eta_path: Sequence[float] | None = None) -> float:
        mean, var = self.moments(x, alpha=alpha, eta_path=eta_path)
        return mean + self.risk_aversion * var

    def simulate(self, x: Sequence[float], paths: int = 20_000, seed: int = 0,
                 alpha: float = 0.0,
                 eta_path: Sequence[float] | None = None) -> np.ndarray:
        """Monte Carlo implementation shortfall for a fixed schedule."""
        if paths < 1:
            raise ValueError("paths must be positive")
        n = self.trade_list(x)
        mean, _ = self.moments(x, alpha=alpha, eta_path=eta_path)
        rng = np.random.default_rng(seed)
        xi = rng.standard_normal((paths, self.intervals))
        inventory = np.asarray(x, dtype=float)[1:-1]
        noise = -self.volatility * np.sqrt(self.tau) * (xi[:, :-1] @ inventory)
        return mean + noise

    # -- derived quantities ---------------------------------------------- #
    def kappa(self) -> float:
        """Risk-aversion scale of the closed-form schedule, per square-root day."""
        if self.risk_aversion == 0.0 or self.volatility == 0.0:
            return 0.0
        cosh_kappa = 1.0 + (self.risk_aversion * self.volatility ** 2
                            * self.tau ** 2 / (2.0 * self.eta_effective))
        return float(np.arccosh(max(cosh_kappa, 1.0))) / self.tau

    def participation(self, x: Sequence[float],
                      profile: Sequence[float]) -> np.ndarray:
        """Traded quantity as a fraction of interval volume."""
        v = np.asarray(profile, dtype=float)
        if v.shape != (self.intervals,):
            raise ValueError("profile must have one value per interval")
        if np.any(v <= 0):
            raise ValueError("profile entries must be positive")
        return self.trade_list(x) / (self.tau * v)


def trade_list(problem: ExecutionProblem, x: Sequence[float]) -> np.ndarray:
    """Convenience wrapper for ``problem.trade_list``."""
    return problem.trade_list(x)


def participation_rates(problem: ExecutionProblem, x: Sequence[float],
                        profile: Sequence[float]) -> np.ndarray:
    """Convenience wrapper for ``problem.participation``."""
    return problem.participation(x, profile)


def frontier(problem: ExecutionProblem, lambdas: Iterable[float]) -> list[dict]:
    """Efficient frontier over a grid of risk aversions."""
    out = []
    for lam in lambdas:
        if lam < 0:
            raise ValueError("risk aversion must be non-negative")
        sub = replace(problem, risk_aversion=float(lam))
        x = sub.optimal()
        mean, var = sub.moments(x)
        out.append({"lambda": float(lam), "kappa": sub.kappa(),
                    "mean": mean, "variance": var, "sd": float(np.sqrt(var)),
                    "inventory": x})
    return out
