"""Structural and reduced-form credit reference routines.

Two families are implemented side by side because they answer different
questions with different information:

* The Merton (1974) structural model writes equity as a call on firm value and
  derives a credit spread from an unobservable firm-value process. It prices a
  *single name* conditional on firm value, firm volatility and the default
  boundary.
* Reduced-form intensity models condition directly on a hazard rate and a
  recovery assumption. They can match market spreads by construction and say
  nothing about why default occurs.

Neither module calibrates to data on import. Every function is deterministic
and every approximation is named. Conventional units apply: rates are
continuously compounded decimals, maturities are years, recovery is a fraction
of face or of pre-default value as stated, and spreads are decimals.
"""
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import ndtr

__all__ = [
    "MertonCredit",
    "merton_credit",
    "merton_spread_curve",
    "survival_probability",
    "risky_zero_price",
    "cds_protection_leg",
    "cds_annuity",
    "cds_par_spread",
    "implied_hazard_rate",
]


class MertonCredit(NamedTuple):
    """Merton outputs for one firm and one debt maturity."""

    equity: float
    risky_debt: float
    risk_neutral_pd: float
    spread: float
    distance_to_default: float


def _finite_positive(**kwargs: float) -> None:
    for name, value in kwargs.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def merton_credit(firm_value: float, debt_face: float, firm_volatility: float,
                  rate: float, maturity: float) -> MertonCredit:
    """Merton (1974) equity, risky debt, default probability and spread.

    With firm value ``V`` following geometric Brownian motion, debt of face
    ``D`` maturing at ``T`` and no coupons or bankruptcy costs, equity is a
    European call on ``V`` with strike ``D``:

        ``E = V N(d1) - D e^{-rT} N(d2)``,
        ``d1 = (ln(V/D) + (r + sigma^2/2) T)/(sigma sqrt(T))``, ``d2 = d1 - sigma sqrt(T)``.

    Debt value is ``V - E`` by the accounting identity, the risk-neutral default
    probability is ``N(-d2)`` under the stated measure, and the spread is
    ``-(1/T) ln((V - E)/(D e^{-rT}))``. The probability is not a physical
    default frequency, the model has no early default, and absolute priority is
    assumed. ``distance_to_default`` is reported as ``(ln(V/D) + (r - sigma^2/2) T)/(sigma sqrt(T))``,
    which equals ``-d2`` plus the drift adjustment; the definition is stated
    rather than named, because conventions differ across vendors.
    """
    _finite_positive(firm_value=firm_value, debt_face=debt_face,
                     firm_volatility=firm_volatility, maturity=maturity)
    if not np.isfinite(rate):
        raise ValueError("rate must be finite")
    vol_t = firm_volatility * np.sqrt(maturity)
    d1 = (np.log(firm_value / debt_face) + (rate + 0.5 * firm_volatility ** 2)
          * maturity) / vol_t
    d2 = d1 - vol_t
    equity = float(firm_value * ndtr(d1) - debt_face * np.exp(-rate * maturity)
                   * ndtr(d2))
    risky_debt = float(firm_value - equity)
    risk_free_debt = debt_face * np.exp(-rate * maturity)
    if risky_debt <= 0:
        spread = float("inf")
    else:
        spread = float(-np.log(risky_debt / risk_free_debt) / maturity)
    distance = float((np.log(firm_value / debt_face)
                      + (rate - 0.5 * firm_volatility ** 2) * maturity) / vol_t)
    return MertonCredit(equity=equity, risky_debt=risky_debt,
                        risk_neutral_pd=float(ndtr(-d2)), spread=spread,
                        distance_to_default=distance)


def merton_spread_curve(firm_value: float, debt_face: float,
                        firm_volatility: float, rate: float,
                        maturities: ArrayLike) -> NDArray[np.float64]:
    """Credit spreads at several maturities with the same debt face.

    Holding the debt face fixed while maturity changes is a deliberate
    comparison: it isolates the shape coming from the diffusion, not from a
    maturity-dependent capital structure. A term structure of debt would change
    the experiment.
    """
    tau = np.asarray(maturities, dtype=float)
    if tau.ndim != 1 or not np.all(np.isfinite(tau)) or np.any(tau <= 0):
        raise ValueError("maturities must be positive and finite")
    return np.array([merton_credit(firm_value, debt_face, firm_volatility, rate,
                                   float(t)).spread for t in tau])


def survival_probability(hazard: ArrayLike, t: float) -> float:
    """Piecewise-constant-hazard survival probability ``exp(-integral lambda)``.

    ``hazard`` lists the hazard for each interval between consecutive times;
    the last value is carried forward. With a single value the result is
    ``exp(-lambda t)``. Hazard rates, not default probabilities, are the primary
    objects: a one-year hazard of 0.02 is not a two percent cumulative default
    probability unless the rate is small.
    """
    lam = np.asarray(hazard, dtype=float)
    if lam.ndim != 1 or lam.size == 0 or not np.all(np.isfinite(lam)) \
            or np.any(lam < 0):
        raise ValueError("hazard must be a non-empty nonnegative array")
    if t < 0:
        raise ValueError("t must be nonnegative")
    if t == 0:
        return 1.0
    if lam.size == 1:
        return float(np.exp(-lam[0] * t))
    k = min(int(np.floor(t)), lam.size - 1)
    total = float(np.sum(lam[:k])) + float(lam[k]) * (t - k)
    return float(np.exp(-total))


def risky_zero_price(rate: float, hazard: float, recovery: float,
                     maturity: float, recovery_of: str = "face") -> float:
    """Defaultable zero-coupon bond price.

    * ``recovery_of="face"`` uses ``exp(-(r + lambda (1 - R)) T)``, the
      fractional-recovery-of-face convention: default arrives as a fractional
      haircut at the first jump (Duffie-Singleton "recovery of market value"
      with fraction ``R`` of the default-free value).
    * ``recovery_of="value"`` is identical numerically here and is retained as
      an explicit label so a caller cannot silently assume a different
      convention; with a zero recovery rate the two coincide.

    The formula treats default as a doubly stochastic hazard and is exact for a
    constant independent hazard. It is an approximation when recovery is paid
    at default rather than continuously.
    """
    if maturity < 0 or not np.isfinite(rate) or not np.isfinite(hazard) \
            or hazard < 0 or not 0 <= recovery <= 1:
        raise ValueError("finite rate, nonnegative hazard, recovery in [0,1]")
    if recovery_of not in ("face", "value"):
        raise ValueError("recovery_of must be 'face' or 'value'")
    return float(np.exp(-(rate + hazard * (1.0 - recovery)) * maturity))


def cds_annuity(rate: float, hazard: float, maturities: ArrayLike) -> float:
    """Present value of one unit of running spread, survival-weighted.

    Premium dates are ``maturities`` (years from valuation); a period accrues
    its actual length, so the first period is the time from valuation to the
    first date. No accrual-on-default term is included.
    """
    tau = np.asarray(maturities, dtype=float)
    if tau.ndim != 1 or not np.all(np.isfinite(tau)) or np.any(tau <= 0):
        raise ValueError("maturities must be positive and finite")
    if np.any(np.diff(tau) <= 0):
        raise ValueError("maturities must be strictly increasing")
    period = np.diff(np.concatenate(([0.0], tau)))
    return float(np.sum(period * np.exp(-(rate + hazard) * tau)))


def cds_protection_leg(rate: float, hazard: float, recovery: float,
                       maturity: float) -> float:
    """Present value of protection for a unit notional, continuous-time limit.

    ``(1 - R) * lambda * integral_0^T exp(-(r + lambda) t) dt``. Default timing
    inside a period is continuous rather than at period end, so this is the
    analytic limit of an accrual-adjusted discrete leg. It is used for a stated
    comparison, not as a swap-market settlement convention.
    """
    if maturity <= 0 or hazard < 0 or not 0 <= recovery <= 1:
        raise ValueError("positive maturity, nonnegative hazard, recovery in [0,1]")
    decay = rate + hazard
    if decay == 0:
        return float((1.0 - recovery) * hazard * maturity)
    return float((1.0 - recovery) * hazard * (1.0 - np.exp(-decay * maturity))
                 / decay)


def cds_par_spread(rate: float, hazard: float, recovery: float,
                   maturities: ArrayLike) -> float:
    """Running par spread that equates protection and premium legs.

    Protection is evaluated in continuous time with the analytic integral;
    premia are survival-discounted, paid at the stated dates. The result is
    therefore an internally consistent illustrative par spread, not a quote
    convention: day count, accrual on default, and the settlement calendar are
    all ignored and must be added by any implementation used for valuation.
    """
    tau = np.asarray(maturities, dtype=float)
    protection = cds_protection_leg(rate, hazard, recovery, float(tau[-1]))
    annuity = cds_annuity(rate, hazard, tau)
    if annuity <= 0:
        raise ValueError("annuity must be positive")
    return float(protection / annuity)


def implied_hazard_rate(rate: float, spread: float, recovery: float,
                        maturities: ArrayLike) -> float:
    """Flat hazard rate that reproduces a quoted spread under this convention.

    Solves ``spread = cds_par_spread(rate, lambda, R, maturities)`` for
    ``lambda``. The premium schedule must be supplied because a par spread is
    defined relative to that schedule: the same maturity produces different
    spreads for annual and quarterly premia. The spread is not a default
    intensity and the mapping is convention-dependent; with ``R = 0`` and a
    short single period it is approximately ``spread``. ``recovery == 1``
    leaves the spread unidentifiable.
    """
    if not 0 <= recovery < 1:
        raise ValueError("recovery must satisfy 0 <= recovery < 1")
    tau = np.atleast_1d(np.asarray(maturities, dtype=float))
    if not np.all(np.isfinite(tau)) or np.any(tau <= 0) \
            or np.any(np.diff(tau) <= 0):
        raise ValueError("maturities must be positive, finite and increasing")
    if spread < 0 or not np.isfinite(spread):
        raise ValueError("nonnegative finite spread required")

    def gap(lam: float) -> float:
        return cds_par_spread(rate, lam, recovery, tau) - spread

    return float(brentq(gap, 0.0, 10.0, xtol=1e-14, rtol=1e-14, maxiter=200))
