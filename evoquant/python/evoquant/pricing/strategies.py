"""Option-strategy payoffs, hedge accounting, variance swaps and correlation.

Conventions (also restated in the chapter):

* Prices are currency per unit of underlying, rates are continuously
  compounded decimals, times are years. No day-count or settlement layer.
* A *leg* is ``(strike, kind, quantity)`` with ``kind in {"call","put"}`` and
  quantity positive for a long position. A strategy's net premium is positive
  when the holder pays it.
* Delta hedging is accounted in a money-market numeraire: a share position
  ``h`` held over ``[t_k, t_{k+1}]`` earns ``h (S_{k+1} - S_k e^{r dt})``, which
  is the discounted gains identity used by the Black--Scholes replication
  argument. Proportional costs are charged on traded notional and carried to
  the horizon.
* The variance-swap strike is the model-free replication value of the log
  contract with a strike strip; it is an approximation to the continuous
  integral whenever the strip is finite.
"""
from typing import Iterable, NamedTuple, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares
from scipy.special import ndtr

from .black_scholes import greeks, price

__all__ = [
    "vanilla_payoff", "strategy_payoff", "strategy_pnl", "breakevens",
    "strategy_summary", "svi_total_variance", "svi_implied_vol", "fit_svi",
    "butterfly_density", "butterfly_violations", "calendar_violations",
    "variance_swap_fair_strike", "realized_variance", "implied_correlation",
    "delta_hedge_pnl",
]

Leg = tuple[float, str, float]


def vanilla_payoff(terminal: ArrayLike, strike: float, kind: str = "call"
                   ) -> NDArray[np.float64]:
    """Terminal intrinsic value of a European option, per unit underlying."""
    s = np.asarray(terminal, dtype=float)
    if not np.all(np.isfinite(s)) or np.any(s < 0):
        raise ValueError("terminal prices must be finite and nonnegative")
    if not np.isfinite(strike) or strike <= 0:
        raise ValueError("strike must be finite and positive")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if kind == "call":
        return np.maximum(s - strike, 0.0)
    return np.maximum(strike - s, 0.0)


def strategy_payoff(terminal: ArrayLike, legs: Sequence[Leg]
                    ) -> NDArray[np.float64]:
    """Sum of leg payoffs at the stated quantities (positive = long)."""
    s = np.asarray(terminal, dtype=float)
    total = np.zeros_like(s)
    for strike, kind, quantity in legs:
        if not np.isfinite(quantity):
            raise ValueError("leg quantities must be finite")
        if quantity == 0:
            continue
        total = total + quantity * vanilla_payoff(s, float(strike), kind)
    return total


def strategy_pnl(terminal: ArrayLike, legs: Sequence[Leg],
                 net_premium: float) -> NDArray[np.float64]:
    """Terminal profit and loss: payoff minus the net premium paid."""
    if not np.isfinite(net_premium):
        raise ValueError("net premium must be finite")
    return strategy_payoff(terminal, legs) - net_premium


def breakevens(terminal: ArrayLike, pnl: ArrayLike) -> list[float]:
    """Linear interpolation of sign changes of the terminal profit function.

    A breakeven is reported only where the profit actually crosses zero; a
    tangency is not a crossing and is not returned.
    """
    x = np.asarray(terminal, dtype=float)
    y = np.asarray(pnl, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or x.size < 2:
        raise ValueError("one-dimensional matching terminal and pnl required")
    if np.any(np.diff(x) <= 0):
        raise ValueError("terminal grid must be strictly increasing")
    out = []
    sign = np.sign(y)
    for i in range(1, x.size):
        if sign[i] == 0.0:
            out.append(float(x[i]))
        elif sign[i - 1] * sign[i] < 0:
            t = y[i - 1] / (y[i - 1] - y[i])
            out.append(float(x[i - 1] + t * (x[i] - x[i - 1])))
    return out


class StrategySummary(NamedTuple):
    max_loss: float
    max_gain: float
    breakevens: list
    net_premium: float


def strategy_summary(terminal: ArrayLike, legs: Sequence[Leg],
                     net_premium: float) -> StrategySummary:
    """Extremes, breakevens and cost of a strategy on the supplied grid.

    ``max_gain`` is ``inf`` when the payoff is unbounded above on the grid's
    right edge, and ``max_loss`` is ``-inf`` when it is unbounded below.
    """
    x = np.asarray(terminal, dtype=float)
    pnl = strategy_pnl(x, legs, net_premium)
    rising_right = bool(pnl[-1] > pnl[-2] + 1e-12)
    falling_right = bool(pnl[-1] < pnl[-2] - 1e-12)
    return StrategySummary(
        max_loss=-np.inf if falling_right else float(pnl.min()),
        max_gain=np.inf if rising_right else float(pnl.max()),
        breakevens=breakevens(x, pnl),
        net_premium=float(net_premium),
    )


def svi_total_variance(k: ArrayLike, a: float, b: float, rho: float, m: float,
                       sigma: float) -> NDArray[np.float64]:
    """Gatheral's raw SVI total implied variance ``w(k)``.

    ``k = ln(K/F)`` is log-moneyness and ``w = sigma_imp^2 T``. The parameters
    must satisfy ``b >= 0``, ``|rho| < 1``, ``sigma > 0`` and
    ``a + b sigma sqrt(1 - rho^2) >= 0`` for the slice to admit nonnegative
    densities; the last condition is checked by :func:`fit_svi`, not here.
    """
    kk = np.asarray(k, dtype=float)
    if not np.all(np.isfinite(kk)):
        raise ValueError("log-moneyness must be finite")
    if b < 0 or abs(rho) >= 1 or sigma <= 0 or not np.isfinite(a + m):
        raise ValueError("invalid SVI parameters")
    return a + b * (rho * (kk - m) + np.sqrt((kk - m) ** 2 + sigma ** 2))


def svi_implied_vol(k: ArrayLike, maturity: float, a: float, b: float,
                    rho: float, m: float, sigma: float) -> NDArray[np.float64]:
    """Implied volatility implied by an SVI total-variance slice."""
    if maturity <= 0:
        raise ValueError("positive maturity required")
    w = svi_total_variance(k, a, b, rho, m, sigma)
    return np.sqrt(np.maximum(w, 0.0) / maturity)


def fit_svi(k: ArrayLike, implied_vols: ArrayLike, maturity: float
            ) -> dict[str, float]:
    """Least-squares SVI fit in total-variance space.

    The objective is a sum of squared total-variance residuals, which is the
    natural metric for SVI and not the same as a sum of squared volatility
    residuals. The fit is unconstrained in shape beyond parameter bounds, so
    the caller must check the resulting slice for butterfly arbitrage;
    :func:`butterfly_violations` does that on prices.
    """
    kk = np.asarray(k, dtype=float)
    iv = np.asarray(implied_vols, dtype=float)
    if kk.ndim != 1 or iv.shape != kk.shape or kk.size < 4:
        raise ValueError("matching one-dimensional arrays of length >= 4")
    if not np.all(np.isfinite(kk)) or not np.all(np.isfinite(iv)) or np.any(iv <= 0):
        raise ValueError("finite log-moneyness and positive volatility required")
    if maturity <= 0:
        raise ValueError("positive maturity required")
    target = iv ** 2 * maturity
    scale = max(1e-3, float(np.std(target)) or 1.0)

    def resid(p: NDArray[np.float64]) -> NDArray[np.float64]:
        return (svi_total_variance(kk, *p) - target) / scale

    fit = least_squares(
        resid, x0=np.array([float(np.mean(target)) * 0.5, 0.1, -0.3, 0.0, 0.1]),
        bounds=([-1.0, 0.0, -0.999, -2.0, 0.01], [1.0, 5.0, 0.999, 2.0, 5.0]),
        method="trf", xtol=1e-12, ftol=1e-12, max_nfev=5000)
    a, b, rho, m, sigma = (float(v) for v in fit.x)
    model = svi_total_variance(kk, a, b, rho, m, sigma)
    rmse = float(np.sqrt(np.mean((model - target) ** 2)))
    admissible = bool(a + b * sigma * np.sqrt(1.0 - rho ** 2) >= 0.0)
    return {"a": a, "b": b, "rho": rho, "m": m, "sigma": sigma,
            "rmse_total_variance": rmse, "admissible": admissible}


def butterfly_density(strikes: ArrayLike, call_prices: ArrayLike, rate: float,
                      maturity: float) -> NDArray[np.float64]:
    """Risk-neutral density from the Breeden--Litzenberger relation.

    ``q(K) = e^{rT} d^2C/dK^2`` on the interior of a nonuniform strike grid,
    using three-point divided differences. Negative values are arbitrage
    signals in the quoted prices (or noise), not numerical errors to clip.
    """
    k = np.asarray(strikes, dtype=float)
    c = np.asarray(call_prices, dtype=float)
    if k.ndim != 1 or c.shape != k.shape or k.size < 3:
        raise ValueError("matching arrays of at least three strikes required")
    if np.any(np.diff(k) <= 0) or not np.all(np.isfinite(c)):
        raise ValueError("strictly increasing finite strikes required")
    if maturity <= 0:
        raise ValueError("positive maturity required")
    slope = np.diff(c) / np.diff(k)                      # n-1 slopes
    second = 2.0 * (slope[1:] - slope[:-1]) / (k[2:] - k[:-2])
    return np.exp(rate * maturity) * second


def butterfly_violations(strikes: ArrayLike, call_prices: ArrayLike,
                         rate: float, maturity: float,
                         tolerance: float = 1e-10) -> dict[str, float]:
    """Count and size negative implied densities on a quoted call strip."""
    q = butterfly_density(strikes, call_prices, rate, maturity)
    scale = float(np.max(np.abs(q))) if q.size else 1.0
    bad = q < -tolerance * max(scale, 1e-30)
    return {"count": float(bad.sum()), "worst": float(q.min()),
            "relative_worst": float(q.min() / scale) if scale else 0.0}


def calendar_violations(maturities: ArrayLike, strikes: ArrayLike,
                        prices: ArrayLike, tolerance: float = 1e-10
                        ) -> dict[str, float]:
    """Count call prices that fall with maturity at a fixed strike.

    For nonnegative rates and no dividends a European call is nondecreasing in
    maturity at fixed strike and moneyness. The check is applied column by
    column on a ``maturities x strikes`` price matrix.
    """
    t = np.asarray(maturities, dtype=float)
    k = np.asarray(strikes, dtype=float)
    p = np.asarray(prices, dtype=float)
    if p.shape != (t.size, k.size) or np.any(np.diff(t) <= 0):
        raise ValueError("prices must be maturities x strikes with increasing maturities")
    diffs = np.diff(p, axis=0)
    bad = diffs < -tolerance
    return {"count": float(bad.sum()), "worst": float(diffs.min()) if diffs.size else 0.0}


def variance_swap_fair_strike(strikes: ArrayLike, call_prices: ArrayLike,
                              put_prices: ArrayLike, forward: float, rate: float,
                              maturity: float) -> float:
    """Model-free fair variance strike from a call/put strip.

    Uses ``K_var = (2 e^{rT}/T) [int_0^F P(K)/K^2 dK + int_F^inf C(K)/K^2 dK]``
    with the trapezoidal rule on the supplied strikes. The strip must include
    the forward: prices at strikes below the forward are puts and above are
    calls. A finite strip truncates the wings and biases the result; the
    experiment reports that bias rather than hiding it.
    """
    k = np.asarray(strikes, dtype=float)
    calls = np.asarray(call_prices, dtype=float)
    puts = np.asarray(put_prices, dtype=float)
    if k.ndim != 1 or calls.shape != k.shape or puts.shape != k.shape or k.size < 3:
        raise ValueError("matching strike strip required")
    if np.any(np.diff(k) <= 0) or not (k[0] < forward < k[-1]):
        raise ValueError("strikes must increase and bracket the forward")
    if maturity <= 0:
        raise ValueError("positive maturity required")
    low = k <= forward
    high = k >= forward
    kl, pl = k[low], puts[low]
    kh, ch = k[high], calls[high]
    integral = 0.0
    if kl.size >= 2:
        integral += float(np.sum(0.5 * (pl[1:] / kl[1:] ** 2 + pl[:-1] / kl[:-1] ** 2)
                                 * np.diff(kl)))
    if kh.size >= 2:
        integral += float(np.sum(0.5 * (ch[1:] / kh[1:] ** 2 + ch[:-1] / kh[:-1] ** 2)
                                 * np.diff(kh)))
    return float(2.0 * np.exp(rate * maturity) / maturity * integral)


def realized_variance(log_returns: ArrayLike, dt: float) -> float:
    """Annualised realised variance: ``sum r_i^2 / (N dt)``.

    No mean adjustment is applied. The estimator is biased upward by a
    non-zero mean and is sensitive to the sampling frequency when the price
    has jumps; both facts belong in a comparison with an implied variance.
    """
    r = np.asarray(log_returns, dtype=float)
    if r.ndim != 1 or r.size < 2 or not np.all(np.isfinite(r)):
        raise ValueError("finite one-dimensional return series required")
    if dt <= 0:
        raise ValueError("positive dt required")
    return float(np.sum(r * r) / (r.size * dt))


def implied_correlation(index_vol: float, weights: ArrayLike,
                        single_vols: ArrayLike) -> float:
    """Implied correlation from an index variance and its constituents.

    Solves ``sigma_I^2 = sum w_i^2 sigma_i^2 + rho sum_{i != j} w_i w_j sigma_i sigma_j``.
    The result can lie outside ``[-1, 1]`` when the inputs are inconsistent;
    that is reported, not clipped.
    """
    w = np.asarray(weights, dtype=float)
    s = np.asarray(single_vols, dtype=float)
    if w.shape != s.shape or w.ndim != 1 or np.any(w < 0) or np.any(s <= 0):
        raise ValueError("matching weights and positive volatilities required")
    if index_vol <= 0:
        raise ValueError("positive index volatility required")
    total = float(np.sum(w))
    if abs(total - 1.0) > 1e-8:
        raise ValueError("weights must sum to one")
    own = float(np.sum(w * w * s * s))
    cross = float(np.sum(w[:, None] * w[None, :] * s[:, None] * s[None, :])) - own
    if cross <= 0:
        raise ValueError("degenerate cross-variance")
    return float((index_vol ** 2 - own) / cross)


def delta_hedge_pnl(paths: ArrayLike, times: ArrayLike, strike: float,
                    kind: str, implied_volatility: float, quantity: float,
                    rate: float = 0.0, hedge_volatility: float | None = None,
                    cost_rate: float = 0.0) -> dict[str, NDArray[np.float64]]:
    """Terminal profit and loss of a delta-hedged option position.

    ``quantity > 0`` is long the option. The position is marked and hedged at
    the dates in ``times`` with the Black--Scholes delta computed at
    ``hedge_volatility`` (default: the implied volatility used for marking),
    and the hedge is liquidated at the final date. Costs are proportional to
    traded notional. The returned ``gross`` excludes costs and ``net``
    includes them.
    """
    s = np.asarray(paths, dtype=float)
    t = np.asarray(times, dtype=float)
    if s.ndim != 2 or t.ndim != 1 or t.size < 2 or s.shape[1] != t.size:
        raise ValueError("paths must be M x n+1 and times length n+1")
    if t[0] != 0.0 or np.any(np.diff(t) <= 0) or np.any(s <= 0):
        raise ValueError("times start at zero and increase; prices positive")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if not (implied_volatility > 0) or quantity == 0:
        raise ValueError("positive implied volatility and nonzero quantity required")
    if cost_rate < 0 or not np.isfinite(cost_rate):
        raise ValueError("nonnegative finite cost rate required")
    hv = implied_volatility if hedge_volatility is None else hedge_volatility
    if hv <= 0:
        raise ValueError("positive hedge volatility required")
    n = t.size - 1
    horizon = t[-1]
    put = kind == "put"
    spot0 = float(s[0, 0])
    premium = quantity * float(price(spot0, strike, implied_volatility,
                                     horizon, rate, 0.0, put))
    hedge = np.zeros_like(s)
    for k in range(n):
        delta = greeks(s[:, k], strike, hv, horizon - t[k], rate, 0.0, put)["delta"]
        hedge[:, k] = -quantity * np.asarray(delta, dtype=float)
    # Holdings over the n intervals, and trades at the n+1 dates.
    held = hedge[:, :n]
    zeros = np.zeros(s.shape[0])
    trades = np.diff(np.column_stack((zeros, held, zeros)), axis=1)
    traded = np.abs(trades) * s
    notional = np.sum(traded * np.exp(rate * (horizon - t)), axis=1)
    cost = cost_rate * notional
    gains = held * (s[:, 1:] - s[:, :-1] * np.exp(rate * np.diff(t)))
    gains = np.sum(gains * np.exp(rate * (horizon - t[1:])), axis=1)
    payoff = vanilla_payoff(s[:, -1], strike, kind)
    gross = quantity * payoff - premium * np.exp(rate * horizon) + gains
    net = gross - cost
    return {"gross": gross, "net": net, "cost": cost, "notional": notional,
            "premium": premium, "payoff": payoff}
