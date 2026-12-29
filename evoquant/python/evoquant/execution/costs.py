"""Transaction-cost accounting for quantitative strategies.

Conventions
-----------
* Prices are in currency units per share, sizes in shares, notionals in the
  home currency. A *basis point* is ``1e-4``: ``bp = 1e-4``.
* A **cost is positive** for the investor. A buy that executes above the
  decision price and a sell that executes below it both produce positive cost.
  ``side`` is ``+1`` for a buy and ``-1`` for a sell.
* Implementation shortfall is measured against the *decision price*, the price
  observed when the strategy formed the order, and is normalised by the
  decision notional ``target_quantity * decision_price``.
* Market impact is modelled as ``C(q) = c*|q| + eta*|q|**(1+delta)`` in
  currency, and in basis points of traded notional as
  ``c_bp + eta*sigma_bp*participation**delta``. The square-root law is
  ``delta = 0.5``; ``eta`` is dimensionless once ``sigma_bp`` is a return
  volatility and participation is a fraction of average daily volume (ADV).
* Every estimator raises ``ValueError`` on inputs that would otherwise produce
  a silent NaN or a meaningless sign.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

__all__ = ["ImplementationShortfall", "PowerLawCostModel", "LinearCostModel",
           "COST_MODELS", "register_cost_model", "get_cost_model",
           "power_law_cost", "calibrate_impact", "net_alpha_bp",
           "participation_for_aum", "capacity_aum"]


# --------------------------------------------------------------------------- #
# Cost models: the pluggable library
# --------------------------------------------------------------------------- #
class PowerLawCostModel:
    """``cost_bp = c_bp + eta * sigma_bp * participation**delta``.

    Parameters
    ----------
    c_bp : float
        Size-independent cost per trade in basis points: half the quoted
        spread plus fees, commissions and taxes. Non-negative.
    eta : float
        Impact coefficient. Non-negative; zero switches impact off.
    delta : float
        Impact exponent in ``[0, 1]``. ``0.5`` is the square-root law, ``1``
        is linear impact, ``0`` is a constant concession independent of size.
    """

    name = "power_law"

    def __init__(self, c_bp: float, eta: float, delta: float = 0.5):
        if c_bp < 0:
            raise ValueError("c_bp must be non-negative")
        if eta < 0:
            raise ValueError("eta must be non-negative")
        if not 0.0 <= delta <= 1.0:
            raise ValueError("delta must lie in [0, 1]")
        self.c_bp = float(c_bp)
        self.eta = float(eta)
        self.delta = float(delta)

    def cost_bp(self, participation: float, sigma_bp: float) -> float:
        """Cost in basis points of traded notional for one order."""
        if participation < 0 or sigma_bp < 0:
            raise ValueError("participation and sigma_bp must be non-negative")
        if self.eta == 0.0 or participation == 0.0:
            return self.c_bp
        return self.c_bp + self.eta * sigma_bp * participation ** self.delta

    def cost_currency(self, quantity: float, price: float, adv_shares: float,
                      sigma_bp: float) -> float:
        """Cost in currency for ``quantity`` shares at ``price``."""
        if quantity < 0 or price <= 0 or adv_shares <= 0:
            raise ValueError("quantity >= 0, price > 0 and adv_shares > 0")
        participation = quantity / adv_shares
        return (self.cost_bp(participation, sigma_bp) * 1e-4
                * quantity * price)

    def annual_cost_bp(self, capital: float, turnover: float,
                       rebalances: float, days_per_trade: float,
                       adv_currency: float, sigma_bp: float) -> float:
        """Annual cost in bp of capital for a rebalancing strategy.

        ``capital * turnover`` of notional is traded each year in
        ``rebalances`` equal orders, each worked over ``days_per_trade`` days.
        Each order's participation is therefore
        ``capital*turnover / (rebalances*days_per_trade*adv_currency)``.
        """
        participation = participation_for_aum(
            capital, turnover, rebalances, days_per_trade, adv_currency)
        return turnover * self.cost_bp(participation, sigma_bp)


class LinearCostModel(PowerLawCostModel):
    """``delta = 1``: impact proportional to size. The naive alternative."""

    name = "linear"

    def __init__(self, c_bp: float, eta: float):
        super().__init__(c_bp=c_bp, eta=eta, delta=1.0)


COST_MODELS: dict[str, type[PowerLawCostModel]] = {
    PowerLawCostModel.name: PowerLawCostModel,
    LinearCostModel.name: LinearCostModel,
}


def register_cost_model(cls: type[PowerLawCostModel]) -> type[PowerLawCostModel]:
    """Register a cost model class under its ``name`` attribute."""
    if not getattr(cls, "name", None):
        raise ValueError("a cost model must define a non-empty name")
    COST_MODELS[cls.name] = cls
    return cls


def get_cost_model(name: str, **params) -> PowerLawCostModel:
    """Instantiate a registered model by name with validated parameters."""
    if name not in COST_MODELS:
        raise KeyError(f"unknown cost model {name!r}; known: "
                       f"{sorted(COST_MODELS)}")
    return COST_MODELS[name](**params)


def power_law_cost(quantity, c: float, eta: float, delta: float = 0.5):
    """``C(q) = c*|q| + eta*|q|**(1+delta)`` in currency.

    Vectorised; returns an array of the same shape (or a float for scalars).
    """
    q = np.abs(np.asarray(quantity, dtype=float))
    if np.any(~np.isfinite(q)):
        raise ValueError("quantity must be finite")
    if c < 0 or eta < 0 or not 0.0 <= delta <= 1.0:
        raise ValueError("c, eta >= 0 and delta in [0, 1] required")
    out = c * q + eta * np.power(q, 1.0 + delta)
    return float(out) if np.isscalar(quantity) else out


# --------------------------------------------------------------------------- #
# Implementation shortfall
# --------------------------------------------------------------------------- #
@dataclass
class ImplementationShortfall:
    """Perold's implementation shortfall for a single parent order.

    Parameters
    ----------
    side : {"buy", "sell"}
    decision_price, arrival_price, final_price : float
        Price when the decision was taken, when the order reached the market
        (end of the delay), and at the end of the measurement horizon.
    target_quantity : float
        Quantity the strategy intended to trade.
    fills : sequence of (price, quantity)
        Executed child fills, in chronological order.
    fees : float
        Fixed and variable fees in currency, positive for a charge. Rebates
        are negative.
    currency : str
        ISO 4217 code, recorded for reporting only.
    """

    side: str
    decision_price: float
    arrival_price: float
    final_price: float
    target_quantity: float
    fills: Sequence[tuple[float, float]] = field(default_factory=tuple)
    fees: float = 0.0
    currency: str = "USD"

    def __post_init__(self):
        if self.side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        for name in ("decision_price", "arrival_price", "final_price"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.target_quantity <= 0:
            raise ValueError("target_quantity must be positive")
        for price, qty in self.fills:
            if price <= 0 or qty <= 0:
                raise ValueError("fill price and quantity must be positive")
        self.fills = tuple((float(p), float(q)) for p, q in self.fills)

    # -- quantities ------------------------------------------------------- #
    @property
    def sign(self) -> int:
        return 1 if self.side == "buy" else -1

    @property
    def executed_quantity(self) -> float:
        return float(sum(q for _, q in self.fills))

    @property
    def unfilled_quantity(self) -> float:
        return float(self.target_quantity - self.executed_quantity)

    @property
    def average_price(self) -> float:
        if not self.fills:
            raise ValueError("no fills: average price is undefined")
        notional = sum(p * q for p, q in self.fills)
        return float(notional / self.executed_quantity)

    @property
    def decision_notional(self) -> float:
        return float(self.target_quantity * self.decision_price)

    # -- components (currency, positive = cost) --------------------------- #
    def delay_cost(self) -> float:
        """Drift between the decision and the arrival at the market."""
        return self.sign * self.target_quantity * (
            self.arrival_price - self.decision_price)

    def execution_cost(self) -> float:
        """Trading concession against the arrival price, on filled shares."""
        return self.sign * sum(q * (p - self.arrival_price)
                               for p, q in self.fills)

    def opportunity_cost(self) -> float:
        """Mark-to-horizon cost of the quantity that never traded."""
        return self.sign * self.unfilled_quantity * (
            self.final_price - self.arrival_price)

    def fixed_cost(self) -> float:
        return float(self.fees)

    def total(self) -> float:
        """Implementation shortfall against the decision price, plus fees.

        Computed directly from the definition rather than as the sum of the
        parts, so that :meth:`reconcile` is a genuine check.
        """
        return float(self.sign * (sum(q * (p - self.decision_price)
                                       for p, q in self.fills)
                                  + self.unfilled_quantity
                                  * (self.final_price - self.decision_price))
                     + self.fees)

    def parts(self) -> dict[str, float]:
        return {"delay": self.delay_cost(),
                "execution": self.execution_cost(),
                "opportunity": self.opportunity_cost(),
                "fixed": self.fixed_cost()}

    def reconcile(self) -> float:
        """``total - sum(parts)``; zero to floating-point precision."""
        return float(self.total() - sum(self.parts().values()))

    def parts_bp(self) -> dict[str, float]:
        scale = 1e-4 * self.decision_notional
        return {k: v / scale for k, v in self.parts().items()}

    def total_bp(self) -> float:
        return self.total() / (1e-4 * self.decision_notional)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def calibrate_impact(participation, sigma_bp, impact_bp, delta: float | None = None):
    """Fit ``impact_bp = eta * sigma_bp * participation**delta``.

    With ``delta=None`` both coefficients are estimated by ordinary least
    squares on logs, ``log(impact_bp/sigma_bp) = log(eta) + delta*log(p)``.
    With ``delta`` fixed, only ``eta`` is estimated, by the ratio of means.

    Returns a dict with ``eta``, ``delta``, ``r2``, ``n``, ``resid_sd`` (in log
    units) and ``fixed_delta``.
    """
    p = np.asarray(participation, dtype=float)
    s = np.asarray(sigma_bp, dtype=float)
    y = np.asarray(impact_bp, dtype=float)
    if p.shape != s.shape or p.shape != y.shape:
        raise ValueError("participation, sigma_bp and impact_bp must align")
    if p.ndim != 1 or p.size < 3:
        raise ValueError("one-dimensional arrays of length >= 3 required")
    if np.any(p <= 0) or np.any(s <= 0) or np.any(y <= 0):
        raise ValueError("all inputs must be strictly positive for a log fit")
    x = np.log(p)
    z = np.log(y / s)
    if delta is None:
        slope = float(np.cov(z, x, ddof=1)[0, 1] / np.var(x, ddof=1))
        intercept = float(z.mean() - slope * x.mean())
        fitted = intercept + slope * x
        ss_res = float(np.sum((z - fitted) ** 2))
        ss_tot = float(np.sum((z - z.mean()) ** 2))
        resid_sd = float(np.sqrt(ss_res / max(p.size - 2, 1)))
        return {"eta": float(np.exp(intercept)), "delta": slope,
                "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
                "n": int(p.size), "resid_sd": resid_sd,
                "fixed_delta": False}
    if not 0.0 <= delta <= 1.0:
        raise ValueError("fixed delta must lie in [0, 1]")
    eta = float(np.mean(y / (s * p ** delta)))
    fitted = np.log(eta * s * p ** delta)
    resid_sd = float(np.sqrt(np.mean((np.log(y) - fitted) ** 2)))
    return {"eta": eta, "delta": float(delta), "r2": float("nan"),
            "n": int(p.size), "resid_sd": resid_sd, "fixed_delta": True}


# --------------------------------------------------------------------------- #
# Capacity
# --------------------------------------------------------------------------- #
def participation_for_aum(capital: float, turnover: float, rebalances: float,
                          days_per_trade: float, adv_currency: float) -> float:
    """Participation rate implied by trading ``capital*turnover`` per year."""
    if capital < 0 or turnover < 0:
        raise ValueError("capital and turnover must be non-negative")
    if rebalances <= 0 or days_per_trade <= 0 or adv_currency <= 0:
        raise ValueError("rebalances, days_per_trade and adv_currency must be > 0")
    return float(capital * turnover
                 / (rebalances * days_per_trade * adv_currency))


def net_alpha_bp(alpha_gross_bp: float, model: PowerLawCostModel, capital: float,
                 turnover: float, rebalances: float, days_per_trade: float,
                 adv_currency: float, sigma_bp: float) -> float:
    """Annual net alpha in basis points of capital."""
    if not np.isfinite(alpha_gross_bp):
        raise ValueError("alpha_gross_bp must be finite")
    cost = model.annual_cost_bp(capital, turnover, rebalances, days_per_trade,
                                adv_currency, sigma_bp)
    return float(alpha_gross_bp - cost)


def capacity_aum(alpha_gross_bp: float, model: PowerLawCostModel,
                 turnover: float, rebalances: float, days_per_trade: float,
                 adv_currency: float, sigma_bp: float,
                 participation_cap: float = 1.0) -> dict[str, float]:
    """Capital at which net alpha reaches zero, and the associated participation.

    With ``delta > 0`` and a binding impact term the break-even participation is

        p* = ((alpha/turnover - c_bp) / (eta*sigma_bp)) ** (1/delta)

    and ``A* = p* * rebalances*days_per_trade*adv_currency / turnover``.
    Returns ``{"capacity": A*, "participation": p*, "binding": reason}`` where
    ``reason`` is ``"alpha"``, ``"participation_cap"`` or ``"none"``.
    """
    if turnover <= 0:
        raise ValueError("turnover must be positive")
    if not 0.0 < participation_cap <= 1.0:
        raise ValueError("participation_cap must lie in (0, 1]")
    scale = rebalances * days_per_trade * adv_currency / turnover
    cost_at_cap = turnover * model.cost_bp(participation_cap, sigma_bp)
    if alpha_gross_bp <= turnover * model.c_bp:
        return {"capacity": 0.0, "participation": 0.0, "binding": "alpha"}
    if model.eta == 0.0 or model.delta == 0.0:
        if cost_at_cap < alpha_gross_bp:
            return {"capacity": float(participation_cap * scale),
                    "participation": float(participation_cap),
                    "binding": "participation_cap"}
        return {"capacity": 0.0, "participation": 0.0, "binding": "alpha"}
    excess = alpha_gross_bp / turnover - model.c_bp
    p_star = (excess / (model.eta * sigma_bp)) ** (1.0 / model.delta)
    if p_star >= participation_cap:
        return {"capacity": float(participation_cap * scale),
                "participation": float(participation_cap),
                "binding": "participation_cap"}
    return {"capacity": float(p_star * scale), "participation": float(p_star),
            "binding": "alpha"}
