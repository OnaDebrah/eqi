"""Term-structure, bond-analytics and short-rate reference routines.

Conventions used throughout this module (all must be restated by callers):

* Time is measured in years as a float; ``tau`` and ``maturity`` are times to a
  payment date, not calendar dates.
* Continuously compounded rates are decimal fractions (0.03 is 3 percent). A
  discount factor is ``exp(-rate * tau)``.
* Prices and cash flows are per unit of face value unless the caller scales
  them. A coupon bond therefore has ``cashflow[-1] = 1 + coupon``.
* Frequency ``f`` is the number of coupon payments per year. A yield quoted
  with frequency ``f`` discounts at ``(1 + ytm / f) ** (-f * tau)``.
* Day-count, business-day and settlement conventions are *not* implemented
  here. The module consumes year fractions and leaves calendar arithmetic,
  accrued interest and clean/dirty price conventions to the data layer.

No function in this module reads data, chooses a model, or claims that a
calibrated parameter is an estimate of a stable economic quantity. Numerical
values returned by the fitting helpers are conditional on the supplied quotes
and on the stated objective.
"""
import logging
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, least_squares, minimize
from scipy.special import ndtr

log = logging.getLogger(__name__)

__all__ = [
    "BondRisk",
    "zero_coupon_price",
    "bond_price",
    "bond_price_from_yield",
    "bond_risk",
    "par_coupon",
    "bootstrap_zero_curve",
    "nelson_siegel",
    "svensson",
    "fit_nelson_siegel",
    "fit_svensson",
    "vasicek_zero_price",
    "vasicek_yield",
    "cir_zero_price",
    "cir_yield",
    "cir_feller_condition",
    "vasicek_simulate",
    "cir_simulate",
    "vasicek_ols",
    "cir_moment_fit",
    "hull_white_zero_price",
    "hull_white_theta",
    "hjm_drift",
]


class BondRisk(NamedTuple):
    """Price and interest-rate risk measures for one deterministic cash-flow set."""

    price: float
    macaulay: float
    modified: float
    convexity: float
    dv01: float


def _positive_times(times: ArrayLike, name: str = "times") -> NDArray[np.float64]:
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(t)) or np.any(t <= 0):
        raise ValueError(f"{name} must be finite and strictly positive")
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    return t


def _cashflows(cashflows: ArrayLike, size: int) -> NDArray[np.float64]:
    c = np.asarray(cashflows, dtype=float)
    if c.ndim != 1 or c.size != size:
        raise ValueError("cashflows must be one-dimensional and match times")
    if not np.all(np.isfinite(c)) or np.any(c < 0):
        raise ValueError("cashflows must be finite and nonnegative")
    return c


def zero_coupon_price(zero_rate: float, maturity: ArrayLike) -> NDArray[np.float64]:
    """Price of a unit zero-coupon bond under continuous compounding.

    ``maturity`` may be negative-rate; ``maturity == 0`` returns one.
    """
    tau = np.asarray(maturity, dtype=float)
    if not np.all(np.isfinite(tau)) or np.any(tau < 0) or not np.isfinite(zero_rate):
        raise ValueError("finite nonnegative maturity and finite rate required")
    return np.exp(-zero_rate * tau)


def bond_price(times: ArrayLike, cashflows: ArrayLike,
               zero_rates: ArrayLike) -> float:
    """Present value of dated cash flows discounted on a zero curve.

    ``zero_rates[i]`` is the continuously compounded rate to ``times[i]``.
    Each cash flow is discounted with its own maturity, so this is a
    date-by-date discount and not a yield-to-maturity calculation.
    """
    t = _positive_times(times)
    c = _cashflows(cashflows, t.size)
    z = np.asarray(zero_rates, dtype=float)
    if z.shape != t.shape or not np.all(np.isfinite(z)):
        raise ValueError("zero_rates must match times and be finite")
    return float(np.sum(c * np.exp(-z * t)))


def bond_price_from_yield(times: ArrayLike, cashflows: ArrayLike, ytm: float,
                          frequency: int) -> float:
    """Price from a yield-to-maturity with ``frequency`` compounding per year.

    ``ytm == -frequency`` is rejected because the discount base would be zero;
    ``ytm < -frequency`` is rejected because the base would be negative.
    """
    t = _positive_times(times)
    c = _cashflows(cashflows, t.size)
    if not np.isfinite(ytm) or ytm <= -float(frequency):
        raise ValueError("ytm must be finite and greater than -frequency")
    if frequency <= 0 or not float(frequency).is_integer():
        raise ValueError("frequency must be a positive integer")
    base = 1.0 + ytm / frequency
    return float(np.sum(c * base ** (-frequency * t)))


def bond_risk(times: ArrayLike, cashflows: ArrayLike, ytm: float,
              frequency: int) -> BondRisk:
    """Price, Macaulay/modified duration, convexity and DV01 at a flat yield.

    Macaulay duration weights each payment time by its share of present value.
    Modified duration divides by ``1 + ytm / frequency``. Convexity is the
    second derivative of price with respect to the quoted yield divided by
    price, i.e. ``sum t(t + 1/f) w / (1 + y/f)^2``. DV01 is the price change
    for a one-basis-point rise under modified duration only; it is a linear
    approximation, not a repriced difference.
    """
    t = _positive_times(times)
    c = _cashflows(cashflows, t.size)
    if frequency <= 0 or not float(frequency).is_integer():
        raise ValueError("frequency must be a positive integer")
    if not np.isfinite(ytm) or ytm <= -float(frequency):
        raise ValueError("ytm must be finite and greater than -frequency")
    base = 1.0 + ytm / frequency
    pv = c * base ** (-frequency * t)
    price = float(np.sum(pv))
    if price <= 0:
        raise ValueError("price must be positive")
    w = pv / price
    mac = float(np.sum(t * w))
    mod = mac / base
    convexity = float(np.sum(t * (t + 1.0 / frequency) * w) / base ** 2)
    return BondRisk(price=price, macaulay=mac, modified=mod,
                    convexity=convexity, dv01=price * mod * 1e-4)


def par_coupon(times: ArrayLike, zero_rates: ArrayLike) -> float:
    """Per-period coupon that prices a unit-face bond at par.

    Coupon dates are ``times`` and the coupon is the same amount at every
    date. The returned value is the coupon per period, not an annualised rate
    when the payment frequency differs from one. On a flat continuously
    compounded curve the result is ``(1 - e^{-zT}) / sum_i e^{-z t_i}``; for
    equally spaced dates with spacing ``h`` this collapses to ``e^{zh} - 1``,
    which exceeds ``z h`` for finite ``h`` and tends to ``z h`` only as the
    coupon frequency grows. The par coupon and the zero rate are therefore
    different objects even on a flat curve.
    """
    t = _positive_times(times)
    z = np.asarray(zero_rates, dtype=float)
    if z.shape != t.shape or not np.all(np.isfinite(z)):
        raise ValueError("zero_rates must match times and be finite")
    disc = np.exp(-z * t)
    annuity = float(np.sum(disc))
    if annuity <= 0:
        raise ValueError("annuity factor must be positive")
    return float((1.0 - disc[-1]) / annuity)


def bootstrap_zero_curve(maturities: ArrayLike,
                         par_coupons: ArrayLike) -> NDArray[np.float64]:
    """Sequentially recover zero rates from par-coupon quotes.

    Assumptions are explicit because a bootstrap is only defined relative to a
    set of instruments and an interpolation rule:

    * maturities are strictly increasing years and are also the coupon dates;
    * every bond pays the annual coupon ``par_coupons[i]`` on each coupon date
      up to and including its own maturity, plus one unit of principal;
    * no interpolation is required, because each coupon date is a pillar.

    The coupon is a per-period amount. Solving each pillar in order and
    repricing the par bonds reproduces par exactly up to the solver tolerance;
    that round trip is the appropriate validation, not agreement with a curve
    that was not used to build the quotes.
    """
    t = _positive_times(maturities, "maturities")
    c = np.asarray(par_coupons, dtype=float)
    if c.shape != t.shape or not np.all(np.isfinite(c)) or np.any(c <= 0):
        raise ValueError("par_coupons must match maturities and be positive")
    zeros = np.empty_like(t)
    for i in range(t.size):
        known = zeros[:i]

        def residual(z: float) -> float:
            prefix = float(np.sum(c[i] * np.exp(-known * t[:i])))
            return prefix + (c[i] + 1.0) * np.exp(-z * t[i]) - 1.0

        zeros[i] = brentq(residual, -0.99, 2.0, xtol=1e-14, rtol=1e-14,
                          maxiter=200)
    return zeros


def _loading(tau: NDArray[np.float64], lam: float) -> tuple[NDArray[np.float64],
                                                            NDArray[np.float64]]:
    """Return the Nelson-Siegel level and curvature loadings with limits."""
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("lambda must be finite and positive")
    x = tau / lam
    small = np.abs(x) < 1e-8
    safe_x = np.where(small, 1.0, x)
    slope = np.where(small, 1.0 - 0.5 * x, (1.0 - np.exp(-safe_x)) / safe_x)
    curvature = slope - np.where(small, 1.0 - x, np.exp(-safe_x))
    return slope, curvature


def nelson_siegel(maturity: ArrayLike, beta0: float, beta1: float, beta2: float,
                  lam: float) -> NDArray[np.float64]:
    """Nelson-Siegel zero (or par) rate as a function of maturity.

    ``beta0 + beta1`` is the instantaneous limit and ``beta0`` the long-run
    level; ``lam`` controls where the hump decays. Whether the output is a zero
    rate, a par rate or a forward rate is the caller's decision; the formula is
    the same but the interpretation is not.
    """
    tau = np.asarray(maturity, dtype=float)
    if not np.all(np.isfinite(tau)) or np.any(tau < 0):
        raise ValueError("maturity must be finite and nonnegative")
    slope, curvature = _loading(tau, lam)
    return beta0 + beta1 * slope + beta2 * curvature


def svensson(maturity: ArrayLike, beta0: float, beta1: float, beta2: float,
             beta3: float, lam1: float, lam2: float) -> NDArray[np.float64]:
    """Svensson (Nelson-Siegel with a second curvature term)."""
    tau = np.asarray(maturity, dtype=float)
    if not np.all(np.isfinite(tau)) or np.any(tau < 0):
        raise ValueError("maturity must be finite and nonnegative")
    s1, c1 = _loading(tau, lam1)
    s2, c2 = _loading(tau, lam2)
    return beta0 + beta1 * s1 + beta2 * c1 + beta3 * c2


def _ns_design(t: NDArray[np.float64], lam: float) -> NDArray[np.float64]:
    slope, curvature = _loading(t, lam)
    return np.column_stack((np.ones_like(t), slope, curvature))


def _linear_fit(design: NDArray[np.float64], y: NDArray[np.float64],
                w: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    root_w = np.sqrt(w)
    xw = design * root_w[:, None]
    yw = y * root_w
    # Normal equations for a four-column design; cheap inside a profiled search.
    # A least-squares fallback covers the singular case.
    gram = xw.T @ xw
    try:
        beta = np.linalg.solve(gram, xw.T @ yw)
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(xw, yw, rcond=None)
    resid = design @ beta - y
    return beta, float(np.sum(w * resid ** 2))


def fit_nelson_siegel(maturities: ArrayLike, rates: ArrayLike, lam0: float = 1.5,
                      weights: ArrayLike | None = None) -> dict[str, float]:
    """Profiled least-squares Nelson-Siegel fit.

    For fixed ``lambda`` the model is linear in ``(beta0, beta1, beta2)``, so the
    fit profiles out the betas with an ordinary least-squares solve and searches
    only over ``lambda``. A deterministic log-spaced grid supplies a global
    start; a bounded scalar refinement follows. The objective is a sum of
    squared rate residuals in decimal units, not price residuals and not a
    likelihood. Reported parameters are conditional on this objective, the
    quoted maturities and the weights; they are not structural estimates.
    """
    t = _positive_times(maturities, "maturities")
    y = np.asarray(rates, dtype=float)
    if y.shape != t.shape or not np.all(np.isfinite(y)):
        raise ValueError("rates must match maturities and be finite")
    w = np.ones_like(t) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != t.shape or np.any(w <= 0):
        raise ValueError("weights must match maturities and be positive")

    def objective(lam: float) -> tuple[float, NDArray[np.float64]]:
        beta, ssr = _linear_fit(_ns_design(t, lam), y, w)
        return ssr, beta

    grid = np.geomspace(0.05, 30.0, 80)
    ssrs = []
    for lam in grid:
        ssr, beta = objective(float(lam))
        ssrs.append(ssr)
    best = int(np.argmin(ssrs))
    lam_best = float(grid[best])
    lo = float(grid[max(best - 1, 0)])
    hi = float(grid[min(best + 1, grid.size - 1)])
    if hi > lo:
        for _ in range(60):  # golden-section refinement in log space
            left = lo + 0.382 * (hi - lo)
            right = lo + 0.618 * (hi - lo)
            if objective(left)[0] < objective(right)[0]:
                hi = right
            else:
                lo = left
        lam_best = 0.5 * (lo + hi)
    ssr, beta = objective(lam_best)
    rmse = float(np.sqrt(ssr / t.size))
    return {"beta0": float(beta[0]), "beta1": float(beta[1]),
            "beta2": float(beta[2]), "lambda": lam_best, "rmse": rmse,
            "grid_size": float(grid.size)}


def fit_svensson(maturities: ArrayLike, rates: ArrayLike) -> dict[str, float]:
    """Profiled least-squares Svensson fit.

    As in :func:`fit_nelson_siegel`, the four betas solve a linear problem once
    ``(lambda1, lambda2)`` is fixed. The two decay parameters are located on a
    deterministic two-dimensional grid and refined by a bounded Nelder-Mead
    search. The model has two more parameters than Nelson-Siegel and its
    in-sample fit is therefore never worse; that is a statement about the
    objective, not evidence of a better curve.
    """
    t = _positive_times(maturities, "maturities")
    y = np.asarray(rates, dtype=float)
    if y.shape != t.shape or not np.all(np.isfinite(y)):
        raise ValueError("rates must match maturities and be finite")

    def design(l1: float, l2: float) -> NDArray[np.float64]:
        s1, c1 = _loading(t, l1)
        _, c2 = _loading(t, l2)
        return np.column_stack((np.ones_like(t), s1, c1, c2))

    # The two curvature terms are interchangeable and become numerically
    # collinear in the limit lambda1 -> lambda2, where the design matrix loses
    # rank and the betas are unidentified. A separation of at least 10% and a
    # decay range related to the quoted maturities keep the fit identified; the
    # constraint is part of the estimator and is reported with it.
    def admissible(l1: float, l2: float) -> bool:
        return (0.2 <= l1 <= 20.0 and 0.2 <= l2 <= 20.0
                and l2 >= 1.1 * l1)

    def objective(log_params: NDArray[np.float64]) -> float:
        l1, l2 = np.exp(log_params)
        if not admissible(float(l1), float(l2)):
            return 1e9
        beta, ssr = _linear_fit(design(float(l1), float(l2)), y,
                               np.ones_like(t))
        return ssr

    lams = np.geomspace(0.2, 20.0, 22)
    scored = []
    for l1 in lams:
        for l2 in lams:
            if not admissible(float(l1), float(l2)):
                continue
            scored.append((objective(np.log([l1, l2])), float(l1), float(l2)))
    scored.sort(key=lambda row: row[0])

    def penalised(z: NDArray[np.float64]) -> float:
        if np.any(z < np.log(0.2)) or np.any(z > np.log(20.0)):
            return 1e9
        return objective(z)

    # The lambda surface is flat and can drift to a boundary; a single local
    # search from the best grid point can therefore terminate at a boundary
    # pseudo-minimum even when an interior zero-residual solution exists. Each
    # of the best few grid points is refined and the best final objective wins.
    best_ssr, best_pair = np.inf, (1.0, 6.0)
    seen: set[tuple[float, float]] = set()
    for _, l1, l2 in scored:
        key = (round(l1, 3), round(l2, 3))
        if key in seen:
            continue
        seen.add(key)
        fit = minimize(penalised, np.log([l1, l2]), method="Nelder-Mead",
                       options={"xatol": 1e-10, "fatol": 1e-20, "maxiter": 120})
        l1_f, l2_f = np.exp(fit.x)
        value = objective(np.log([l1_f, l2_f]))
        if value < best_ssr:
            best_ssr, best_pair = value, (float(l1_f), float(l2_f))
        if best_ssr < 1e-30 or len(seen) >= 3:
            break
    l1, l2 = best_pair
    beta, ssr = _linear_fit(design(float(l1), float(l2)), y, np.ones_like(t))
    return {"beta0": float(beta[0]), "beta1": float(beta[1]),
            "beta2": float(beta[2]), "beta3": float(beta[3]),
            "lambda1": float(l1), "lambda2": float(l2),
            "rmse": float(np.sqrt(ssr / t.size)), "grid_size": float(lams.size)}


def _vasicek_ab(kappa: float, theta: float, sigma: float,
                tau: NDArray[np.float64]) -> tuple[NDArray[np.float64],
                                                   NDArray[np.float64]]:
    if not np.isfinite(kappa) or kappa <= 0:
        raise ValueError("kappa must be finite and positive")
    if not np.isfinite(theta) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("theta must be finite and sigma nonnegative")
    b = (1.0 - np.exp(-kappa * tau)) / kappa
    ln_a = (theta - sigma ** 2 / (2.0 * kappa ** 2)) * (b - tau) \
        - sigma ** 2 * b ** 2 / (4.0 * kappa)
    return ln_a, b


def vasicek_zero_price(r0: float, kappa: float, theta: float, sigma: float,
                       maturity: ArrayLike) -> NDArray[np.float64]:
    """Vasicek affine zero-coupon bond price ``A exp(-B r0)``.

    The model admits negative rates, so neither ``r0`` nor the resulting yield
    is constrained to be nonnegative. The closed form is an expectation under
    the risk-neutral measure of the specified diffusion; it is not a no-
    arbitrage statement about an observed curve. ``sigma == 0`` is the
    deterministic limit and is handled by the same expression.
    """
    tau = np.asarray(maturity, dtype=float)
    if not np.all(np.isfinite(tau)) or np.any(tau < 0):
        raise ValueError("maturity must be finite and nonnegative")
    if not np.isfinite(r0):
        raise ValueError("r0 must be finite")
    ln_a, b = _vasicek_ab(kappa, theta, sigma, tau)
    return np.exp(ln_a - b * r0)


def vasicek_yield(r0: float, kappa: float, theta: float, sigma: float,
                  maturity: ArrayLike) -> NDArray[np.float64]:
    """Continuously compounded zero yield implied by the Vasicek price."""
    tau = np.asarray(maturity, dtype=float)
    price = vasicek_zero_price(r0, kappa, theta, sigma, tau)
    out = np.full_like(price, np.nan)
    ok = tau > 0
    out[ok] = -np.log(price[ok]) / tau[ok]
    return out


def _cir_ab(kappa: float, theta: float, sigma: float,
            tau: NDArray[np.float64]) -> tuple[NDArray[np.float64],
                                               NDArray[np.float64]]:
    if not np.isfinite(kappa) or kappa <= 0:
        raise ValueError("kappa must be finite and positive")
    if not np.isfinite(theta) or theta < 0 or not np.isfinite(sigma):
        raise ValueError("theta must be finite and nonnegative")
    if sigma <= 1e-12:
        # Deterministic limit: P = exp(-theta*tau - (r0-theta)(1-e^{-kappa*tau})/kappa),
        # written affinely as A exp(-B r0) with ln A = theta (B - tau).
        b = (1.0 - np.exp(-kappa * tau)) / kappa
        return theta * (b - tau), b
    gamma = np.sqrt(kappa ** 2 + 2.0 * sigma ** 2)
    e = np.exp(gamma * tau)
    denom = (gamma + kappa) * (e - 1.0) + 2.0 * gamma
    b = 2.0 * (e - 1.0) / denom
    ln_a = (2.0 * kappa * theta / sigma ** 2) * (
        np.log(2.0 * gamma) + (kappa + gamma) * tau / 2.0 - np.log(denom))
    return ln_a, b


def cir_zero_price(r0: float, kappa: float, theta: float, sigma: float,
                   maturity: ArrayLike) -> NDArray[np.float64]:
    """Cox-Ingersoll-Ross affine zero-coupon bond price.

    The diffusion is ``dr = kappa (theta - r) dt + sigma sqrt(r) dW`` and the
    state space is nonnegative. When ``2 kappa theta < sigma^2`` the origin is
    attainable: the closed-form price remains the solution of the pricing PDE,
    but the transition density and the simulated paths require boundary care.
    Check :func:`cir_feller_condition` before interpreting simulations.
    """
    tau = np.asarray(maturity, dtype=float)
    if not np.all(np.isfinite(tau)) or np.any(tau < 0):
        raise ValueError("maturity must be finite and nonnegative")
    if not np.isfinite(r0) or r0 < 0:
        raise ValueError("r0 must be finite and nonnegative")
    ln_a, b = _cir_ab(kappa, theta, sigma, tau)
    return np.exp(ln_a - b * r0)


def cir_yield(r0: float, kappa: float, theta: float, sigma: float,
              maturity: ArrayLike) -> NDArray[np.float64]:
    """Continuously compounded zero yield implied by the CIR price."""
    tau = np.asarray(maturity, dtype=float)
    price = cir_zero_price(r0, kappa, theta, sigma, tau)
    out = np.full_like(price, np.nan)
    ok = tau > 0
    out[ok] = -np.log(price[ok]) / tau[ok]
    return out


def cir_feller_condition(kappa: float, theta: float, sigma: float) -> bool:
    """Whether ``2 kappa theta >= sigma^2`` (origin unattainable)."""
    if kappa <= 0 or theta < 0 or sigma < 0:
        raise ValueError("kappa>0, theta>=0 and sigma>=0 required")
    return 2.0 * kappa * theta >= sigma ** 2


def vasicek_simulate(n_paths: int, n_steps: int, horizon: float, r0: float,
                     kappa: float, theta: float, sigma: float, seed: int
                     ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact-transition Vasicek paths and trapezoidal integrated rates.

    The transition law is exact for the AR(1) representation, so discretisation
    error enters only through the integral used for discounting. The integral is
    accumulated with the trapezoidal rule and therefore carries an O(h^2) bias;
    it is returned explicitly so a pricing study can measure that bias rather
    than confuse it with Monte Carlo noise.
    """
    if n_paths <= 0 or n_steps <= 0 or horizon <= 0:
        raise ValueError("positive paths, steps and horizon required")
    _, _ = _vasicek_ab(kappa, theta, sigma, np.array([horizon]))
    h = horizon / n_steps
    decay = np.exp(-kappa * h)
    sd = sigma * np.sqrt((1.0 - decay ** 2) / (2.0 * kappa))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_steps))
    r = np.empty((n_paths, n_steps + 1))
    r[:, 0] = r0
    for k in range(n_steps):
        r[:, k + 1] = theta + (r[:, k] - theta) * decay + sd * z[:, k]
    integral = 0.5 * (r[:, 0] + r[:, -1])
    integral += np.sum(r[:, 1:-1], axis=1)
    return r, integral * h


def cir_simulate(n_paths: int, n_steps: int, horizon: float, r0: float,
                 kappa: float, theta: float, sigma: float, seed: int
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Full-truncation Euler CIR paths and trapezoidal integrated rates.

    Full truncation clips the state at zero but keeps the diffusion driver, so
    the scheme is biased, particularly near the boundary. It is used here as a
    documented numerical choice, not as an exact transition sampler; a study
    that reports prices from these paths must also report the bias relative to
    the closed form.
    """
    if n_paths <= 0 or n_steps <= 0 or horizon <= 0:
        raise ValueError("positive paths, steps and horizon required")
    if r0 < 0 or kappa <= 0 or theta < 0 or sigma < 0:
        raise ValueError("r0>=0, kappa>0, theta>=0, sigma>=0 required")
    h = horizon / n_steps
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_steps))
    r = np.empty((n_paths, n_steps + 1))
    r[:, 0] = r0
    for k in range(n_steps):
        positive = np.maximum(r[:, k], 0.0)
        r[:, k + 1] = np.maximum(
            positive + kappa * (theta - positive) * h
            + sigma * np.sqrt(positive * h) * z[:, k], 0.0)
    integral = 0.5 * (r[:, 0] + r[:, -1])
    integral += np.sum(r[:, 1:-1], axis=1)
    return r, integral * h


def vasicek_ols(paths: NDArray[np.float64], dt: float) -> dict[str, float]:
    """Consistent OLS estimator of Vasicek parameters from one sampled path.

    Regressing ``r[t+1]`` on ``r[t]`` gives the discrete AR(1) coefficients
    ``b = exp(-kappa dt)`` and ``a = theta (1 - b)``; the innovation variance
    gives ``sigma^2 = s^2 * 2 kappa / (1 - b^2)``. These are method-of-moments
    estimates, not the exact discrete-time maximum-likelihood estimators, and
    their sampling distribution is approximate for a single path.
    """
    r = np.asarray(paths, dtype=float)
    if r.ndim != 1 or r.size < 3 or not np.all(np.isfinite(r)):
        raise ValueError("a finite path of length at least three is required")
    if dt <= 0:
        raise ValueError("dt must be positive")
    x, y = r[:-1], r[1:]
    xm, ym = x.mean(), y.mean()
    sxx = np.sum((x - xm) ** 2)
    if sxx <= 0:
        raise ValueError("degenerate path")
    b = float(np.sum((x - xm) * (y - ym)) / sxx)
    a = float(ym - b * xm)
    if not 0.0 < b < 1.0:
        raise ValueError("estimated AR coefficient outside (0, 1)")
    resid = y - (a + b * x)
    s2 = float(np.sum(resid ** 2) / (y.size - 2))
    kappa = -np.log(b) / dt
    theta = a / (1.0 - b)
    sigma = np.sqrt(max(s2 * 2.0 * kappa / (1.0 - b ** 2), 0.0))
    return {"kappa": float(kappa), "theta": float(theta),
            "sigma": float(sigma), "b": b}


def cir_quasi_mle(paths: NDArray[np.float64], dt: float,
                  max_iter: int = 300) -> dict[str, float]:
    """Gaussian quasi-maximum-likelihood CIR fit from one sampled path.

    Conditions on the exact CIR moments,
    ``E[r_{t+h} | r_t] = r_t e^{-kappa h} + theta (1 - e^{-kappa h})`` and
    ``Var = r_t sigma^2 (e^{-kappa h} - e^{-2 kappa h}) / kappa
    + theta sigma^2 (1 - e^{-kappa h})^2 / (2 kappa)``, and maximises
    the Gaussian log-likelihood built from them. This is a quasi-likelihood: the
    true transition law is non-central chi-square, so the estimator is
    consistent only up to the usual misspecification caveats and its reported
    dispersion reflects one path, not the information in the cross-section. A
    first-pass OLS start is refined with L-BFGS-B on log parameters; the
    likelihood includes the log-variance term, which prevents the degenerate
    solution in which inflating ``sigma`` shrinks standardised residuals.
    """
    r = np.asarray(paths, dtype=float)
    if r.ndim != 1 or r.size < 3 or not np.all(np.isfinite(r)):
        raise ValueError("a finite path of length at least three is required")
    if dt <= 0:
        raise ValueError("dt must be positive")
    x = np.maximum(r[:-1], 1e-12)
    y = r[1:]
    xm, ym = x.mean(), y.mean()
    sxx = np.sum((x - xm) ** 2)
    if sxx <= 0:
        raise ValueError("degenerate path")
    b = float(np.clip(np.sum((x - xm) * (y - ym)) / sxx, 1e-6, 1.0 - 1e-12))
    k0 = -np.log(b) / dt
    t0 = float(max((ym - b * xm) / (1.0 - b), 1e-8))
    resid = y - (b * x + (ym - b * xm))
    s0 = float(max(np.sqrt(np.mean(resid ** 2) * 2.0 * k0 / (1.0 - b ** 2)),
                   1e-8))

    def nll(p: NDArray[np.float64]) -> float:
        kappa, theta, sigma = np.exp(p[0]), np.exp(p[1]), np.exp(p[2])
        decay = np.exp(-kappa * dt)
        mean = x * decay + theta * (1.0 - decay)
        var = np.maximum(
            sigma ** 2 / kappa * (x * (decay - decay ** 2)
                                  + 0.5 * theta * (1.0 - decay) ** 2), 1e-16)
        return float(0.5 * np.mean(np.log(var) + (y - mean) ** 2 / var))

    fit = minimize(nll, np.log([k0, t0, s0]), method="L-BFGS-B",
                   bounds=[(np.log(1e-3), np.log(20.0)),
                           (np.log(1e-5), np.log(2.0)),
                           (np.log(1e-5), np.log(2.0))],
                   options={"maxiter": max_iter, "ftol": 1e-14, "gtol": 1e-10})
    if not fit.success:
        log.warning("maximum-likelihood fit did not converge: %s", fit.message)
    kappa, theta, sigma = np.exp(fit.x)
    return {"kappa": float(kappa), "theta": float(theta),
            "sigma": float(sigma), "success": bool(fit.success)}


def hull_white_zero_price(r0: float, a: float, sigma: float, t: float, T: float,
                          p0_t: float, p0_T: float, f0_t: float) -> float:
    """Hull-White (1990) bond price fitted to an exogenous initial curve.

    ``P(t,T) = A(t,T) exp(-B(t,T) r_t)`` with
    ``B = (1 - e^{-a(T-t)})/a`` and
    ``ln A = ln(P(0,T)/P(0,t)) + B f(0,t) - (sigma^2/4a)(1 - e^{-2 a t}) B^2``.
    At ``t = 0`` with ``f(0,0) = r_0`` the formula returns the input ``P(0,T)``
    exactly, which is the reproducibility identity used in tests.
    """
    if not np.isfinite(a) or a <= 0:
        raise ValueError("a must be finite and positive")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    if not (0.0 <= t < T):
        raise ValueError("require 0 <= t < T")
    if p0_t <= 0 or p0_T <= 0:
        raise ValueError("observed discount factors must be positive")
    b = (1.0 - np.exp(-a * (T - t))) / a
    ln_a = np.log(p0_T / p0_t) + b * f0_t \
        - (sigma ** 2 / (4.0 * a)) * (1.0 - np.exp(-2.0 * a * t)) * b ** 2
    return float(np.exp(ln_a - b * r0))


def hull_white_theta(a: float, sigma: float, t: float, f0_t: float,
                     f0_slope: float) -> float:
    """Drift term ``theta(t) = f_t(0,t) + a f(0,t) + sigma^2/(2a)(1 - e^{-2at})``.

    ``f0_slope`` is the partial derivative of the initial instantaneous forward
    curve with respect to maturity at ``t``. The expression follows from
    matching the model-implied forward curve to the input curve; it is stated
    here so the drift is not treated as a free parameter.
    """
    if a <= 0 or sigma < 0:
        raise ValueError("a > 0 and sigma >= 0 required")
    return float(f0_slope + a * f0_t
                 + sigma ** 2 / (2.0 * a) * (1.0 - np.exp(-2.0 * a * t)))


def hjm_drift(t: float, T: float, sigma: float) -> float:
    """Heath-Jarrow-Morton drift restriction for constant forward volatility.

    With ``df(t,T) = alpha(t,T) dt + sigma dW_t``, absence of arbitrage forces
    ``alpha(t,T) = sigma * integral_t^T sigma ds = sigma^2 (T - t)``. For a
    volatility that depends on ``(t,T)`` the drift is the analogous integral;
    only the constant case is implemented here.
    """
    if T < t or sigma < 0:
        raise ValueError("require T >= t and sigma >= 0")
    return float(sigma ** 2 * (T - t))
