"""Broker-neutral execution gateway, fault-injecting broker simulator, feed
monitor and reconciler for chapter 70.

The module exists to make operational risk measurable: every control in the
chapter (idempotency, pretrade limits, circuit breaker, kill switch, staleness
monitor, reconciliation) is implemented here and can be switched off, so the
experiments can attribute an outcome to a control rather than to a narrative.

Design rules
------------
* Deterministic given a seed; no wall-clock time, no threads, no network.
* The gateway never trusts the broker: fills are deduplicated by identifier and
  positions are reconciled rather than assumed.
* Failures are first-class: the simulator injects rejects, duplicate messages,
  disconnects, late acknowledgements and stale quotes on request.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

__all__ = ["Side", "OrderState", "Order", "OrderEvent", "ExecutionGateway",
           "BrokerSimulator", "FeedMonitor", "Reconciler", "FaultConfig",
           "availability", "series_availability", "detection_delay_expected"]


class Side(Enum):
    BUY = 1
    SELL = -1


class OrderState(Enum):
    NEW = "new"
    ACKED = "acked"
    PARTIAL = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


@dataclass
class Order:
    client_id: str
    symbol: str
    side: Side
    quantity: float
    limit_price: float | None
    state: OrderState = OrderState.NEW
    filled: float = 0.0
    avg_price: float = 0.0
    created_ns: int = 0
    broker_id: str | None = None

    @property
    def open_quantity(self) -> float:
        return max(self.quantity - self.filled, 0.0)


@dataclass
class OrderEvent:
    ts_ns: int
    kind: str                 # "ack", "fill", "reject", "cancel", "duplicate"
    client_id: str
    fill_id: str | None = None
    quantity: float = 0.0
    price: float = 0.0
    reason: str = ""


@dataclass
class FaultConfig:
    reject_prob: float = 0.0
    duplicate_prob: float = 0.0      # broker re-sends the last fill event
    disconnect_at: int | None = None  # step index
    disconnect_steps: int = 0
    ack_latency: int = 1              # steps
    fill_participation: float = 0.35  # fraction of submitted size filled per step
    stale_after: int | None = None    # steps without a quote before the feed is stale


class FeedMonitor:
    """Detects stale data by the age of the last quote."""

    def __init__(self, stale_after_ns: int):
        self.stale_after_ns = stale_after_ns
        self.last_quote_ns: int | None = None
        self.alerts: list[int] = []
        self._stale = False

    def on_quote(self, ts_ns: int) -> None:
        self.last_quote_ns = ts_ns
        self._stale = False

    def check(self, now_ns: int) -> bool:
        if self.last_quote_ns is None:
            return self._stale
        age = now_ns - self.last_quote_ns
        if age > self.stale_after_ns:
            if not self._stale:
                self.alerts.append(now_ns)
            self._stale = True
        return self._stale

    @property
    def stale(self) -> bool:
        return self._stale

    def detection_delay_ns(self, outage_start_ns: int) -> int | None:
        for t in self.alerts:
            if t >= outage_start_ns:
                return t - outage_start_ns
        return None


class Reconciler:
    """Compares the gateway's book against the broker's statement."""

    def __init__(self, tolerance: float = 1e-9):
        self.tolerance = tolerance
        self.breaks: list[dict] = []

    def check(self, ts_ns: int, symbol: str, internal: float,
              external: float, cash_internal: float = 0.0,
              cash_external: float = 0.0) -> bool:
        dq = internal - external
        dc = cash_internal - cash_external
        if abs(dq) > self.tolerance or abs(dc) > self.tolerance:
            self.breaks.append({"ts_ns": ts_ns, "symbol": symbol,
                                "qty_drift": dq, "cash_drift": dc})
            return False
        return True


class ExecutionGateway:
    """Order state machine with pretrade limits, idempotency and a kill switch.

    Parameters
    ----------
    max_order_notional : float
        Reject an order whose quantity times reference price exceeds this.
    max_position : float
        Reject an order that would take the symbol's absolute position beyond
        this limit.
    price_collar : float
        Reject a limit order whose price is more than this fraction away from the
        reference price (the fat-finger control).
    max_orders_per_step : int
        Rate limit on submissions.
    kill_drawdown : float or None
        Trip the kill switch when the mark-to-market PnL falls below
        ``-kill_drawdown``.
    """

    def __init__(self, max_order_notional: float = np.inf,
                 max_position: float = np.inf, price_collar: float = 0.1,
                 max_orders_per_step: int = 10, kill_drawdown: float | None = None,
                 dedupe: bool = True, pretrade: bool = True,
                 feed_monitor: FeedMonitor | None = None,
                 allow_reducing_when_stale: bool = False):
        self.max_order_notional = max_order_notional
        self.max_position = max_position
        self.price_collar = price_collar
        self.max_orders_per_step = max_orders_per_step
        self.kill_drawdown = kill_drawdown
        self.dedupe = dedupe
        self.pretrade = pretrade
        self.feed_monitor = feed_monitor
        self.allow_reducing_when_stale = allow_reducing_when_stale
        self.orders: dict[str, Order] = {}
        self.position: dict[str, float] = {}
        self.cash: float = 0.0
        self.seen_fills: set[str] = set()
        self.seen_clients: set[str] = set()
        self.events: list[OrderEvent] = []
        self.rejects: list[tuple[int, str, str]] = []
        self.duplicates_suppressed = 0
        self.halted = False
        self.halt_reason = ""
        self.submitted_this_step = 0
        self.step = 0
        self.pnl = 0.0
        self.kill_trips: list[int] = []
        self._mark: dict[str, float] = {}

    # -- pretrade ---------------------------------------------------------- #
    def check(self, order: Order, reference_price: float) -> str:
        if not self.pretrade:
            return ""
        notional = order.quantity * reference_price
        if notional > self.max_order_notional:
            return "notional_limit"
        signed = order.quantity * order.side.value
        after = self.position.get(order.symbol, 0.0) + signed
        if abs(after) > self.max_position:
            return "position_limit"
        if order.limit_price is not None and reference_price > 0:
            dev = abs(order.limit_price / reference_price - 1.0)
            if dev > self.price_collar:
                return "price_collar"
        if self.submitted_this_step >= self.max_orders_per_step:
            return "rate_limit"
        if self.halted:
            return "halted"
        if self.feed_monitor is not None and self.feed_monitor.stale:
            reduces = (self.position.get(order.symbol, 0.0) * order.side.value) < 0
            if not (self.allow_reducing_when_stale and reduces):
                return "stale_feed"
        return ""

    def submit(self, order: Order, reference_price: float, ts_ns: int) -> str:
        """Returns ``"submitted"`` or the rejection reason."""
        if self.dedupe and order.client_id in self.seen_clients:
            # A retry after a timeout reuses the client id; the effect is applied once.
            return "duplicate_client_id"
        reason = self.check(order, reference_price)
        if reason:
            order.state = OrderState.REJECTED
            self.rejects.append((ts_ns, order.client_id, reason))
            return reason
        self.seen_clients.add(order.client_id)
        self.submitted_this_step += 1
        self.orders[order.client_id] = order
        return "submitted"

    # -- broker events ----------------------------------------------------- #
    def on_event(self, ev: OrderEvent) -> str:
        """Apply a broker message; returns ``"applied"`` or ``"suppressed"``."""
        self.events.append(ev)
        if self.dedupe and ev.fill_id is not None:
            if ev.fill_id in self.seen_fills:
                self.duplicates_suppressed += 1
                return "suppressed"
            self.seen_fills.add(ev.fill_id)
        order = None
        for o in self.orders.values():
            if o.client_id == ev.client_id:
                order = o
                break
        if ev.kind == "ack" and order is not None:
            order.state = OrderState.ACKED
            order.broker_id = ev.fill_id
            return "applied"
        if ev.kind == "reject" and order is not None:
            order.state = OrderState.REJECTED
            self.rejects.append((ev.ts_ns, ev.client_id, ev.reason or "broker_reject"))
            return "applied"
        if ev.kind == "fill" and order is not None:
            qty = ev.quantity
            if qty <= 0:
                return "applied"
            order.filled += qty
            prev = order.avg_price
            order.avg_price = ((prev * (order.filled - qty) + ev.price * qty)
                               / max(order.filled, 1e-12))
            order.state = (OrderState.FILLED if order.open_quantity <= 1e-12
                           else OrderState.PARTIAL)
            signed = qty * order.side.value
            self.position[order.symbol] = self.position.get(order.symbol, 0.0) + signed
            self.cash -= signed * ev.price
            self.pnl = self.cash + sum(
                q * self._mark.get(sym, 0.0) for sym, q in self.position.items())
            return "applied"
        if ev.kind in ("cancel", "expired") and order is not None:
            order.state = (OrderState.CANCELLED if ev.kind == "cancel"
                           else OrderState.EXPIRED)
            return "applied"
        return "unknown"

    def mark(self, symbol: str, price: float) -> None:
        self._mark[symbol] = price
        self.pnl = self.cash + sum(q * self._mark.get(s, 0.0)
                                   for s, q in self.position.items())
        if (self.kill_drawdown is not None and not self.halted
                and self.pnl < -self.kill_drawdown):
            self.halted = True
            self.halt_reason = "kill_switch"
            self.kill_trips.append(self.step)

    def cancel_all(self, ts_ns: int) -> int:
        n = 0
        for o in self.orders.values():
            if o.state in (OrderState.ACKED, OrderState.PARTIAL):
                o.state = OrderState.CANCELLED
                n += 1
        return n

    def reset_step(self) -> None:
        self.submitted_this_step = 0
        self.step += 1


class BrokerSimulator:
    """A broker/exchange double that injects the faults the chapter measures."""

    def __init__(self, fault: FaultConfig, seed: int = 0):
        self.fault = fault
        self.rng = np.random.default_rng(seed)
        self.pending: list[tuple[int, Order]] = []   # (due_step, order)
        self.pending_fills: list[tuple[int, OrderEvent]] = []
        self.broker_position: dict[str, float] = {}
        self.fill_counter = 0
        self.acked_at: dict[str, int] = {}
        self.dropped: list[str] = []
        self.disconnected = False

    def on_step(self, step: int, gateway: ExecutionGateway, price: float,
                ts_ns: int, outstanding: list[Order]) -> list[OrderEvent]:
        events: list[OrderEvent] = []
        self.disconnected = (self.fault.disconnect_at is not None
                             and self.fault.disconnect_at <= step
                             < self.fault.disconnect_at + self.fault.disconnect_steps)
        for o in outstanding:
            if o.state in (OrderState.FILLED, OrderState.CANCELLED,
                           OrderState.REJECTED, OrderState.EXPIRED):
                continue
            if o.client_id not in self.acked_at:
                if self.rng.random() < self.fault.reject_prob:
                    events.append(OrderEvent(ts_ns, "reject", o.client_id,
                                             reason="broker_reject"))
                    self.acked_at[o.client_id] = step
                    self.dropped.append(o.client_id)
                    continue
                if step - o.created_ns >= self.fault.ack_latency and not self.disconnected:
                    events.append(OrderEvent(ts_ns, "ack", o.client_id,
                                             fill_id=f"ack-{o.client_id}"))
                    self.acked_at[o.client_id] = step
                continue
            if self.disconnected:
                continue
            qty = min(o.open_quantity,
                      max(1.0, round(o.quantity * self.fault.fill_participation)))
            if qty > 0:
                self.fill_counter += 1
                fid = f"fill-{self.fill_counter}"
                px = price * (1 + 1e-4 * o.side.value)
                events.append(OrderEvent(ts_ns, "fill", o.client_id, fid, qty, px))
                self.broker_position[o.symbol] = (
                    self.broker_position.get(o.symbol, 0.0) + qty * o.side.value)
                if self.rng.random() < self.fault.duplicate_prob:
                    events.append(OrderEvent(ts_ns, "fill", o.client_id, fid, qty, px))
        return events


def availability(mtbf: float, mttr: float) -> float:
    """Steady-state availability of one component."""
    return mtbf / (mtbf + mttr)


def series_availability(mtbf: float, mttr: float, components: int) -> float:
    """Availability of ``components`` independent components in series."""
    return availability(mtbf, mttr) ** components


def detection_delay_expected(threshold_s: float, mean_interval_s: float) -> float:
    """Expected detection delay for a staleness monitor.

    The monitor fires at the first check after the age exceeds the threshold; on
    average that is half an interval after the threshold under a uniform arrival
    model, plus any polling lag.
    """
    return threshold_s + mean_interval_s / 2.0
