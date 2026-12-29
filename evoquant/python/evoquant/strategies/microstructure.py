"""Limit order book primitives: matching, book statistics, imbalance and
liquidity estimators.

The book is price-time priority. A market order walks the opposite side from the
best price; a limit order rests at its price; a cancel removes the remaining
size. The estimators (Roll spread, Kyle lambda, Amihud illiquidity) are computed
from trade and quote series.
"""
import numpy as np

__all__ = ["OrderBook", "simulate_snapshots", "roll_spread", "kyle_lambda",
           "amihud", "effective_spread", "queue_fill_probability"]


class OrderBook:
    """Price-time priority limit order book with integer-tick prices."""

    def __init__(self):
        self.bids = {}   # price -> list of [size, order_id]
        self.asks = {}
        self._next_id = 1
        self._live = {}

    def add(self, side, price, size):
        if side not in ("bid", "ask") or size <= 0 or price <= 0:
            raise ValueError("side bid/ask, positive price and size required")
        book = self.bids if side == "bid" else self.asks
        oid = self._next_id
        self._next_id += 1
        book.setdefault(price, []).append([size, oid])
        self._live[oid] = (side, price, size)
        return oid

    def cancel(self, oid):
        if oid not in self._live:
            raise KeyError("unknown order")
        side, price, size = self._live.pop(oid)
        book = self.bids if side == "bid" else self.asks
        level = book.get(price, [])
        for entry in level:
            if entry[1] == oid:
                level.remove(entry)
                break
        if not level and price in book:
            del book[price]

    def best_bid(self):
        return max(self.bids) if self.bids else None

    def best_ask(self):
        return min(self.asks) if self.asks else None

    def mid(self):
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else 0.5 * (a + b)

    def spread(self):
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else a - b

    def depth(self, levels=1):
        bids = sorted(self.bids, reverse=True)[:levels]
        asks = sorted(self.asks)[:levels]
        return (sum(sum(e[0] for e in self.bids[p]) for p in bids),
                sum(sum(e[0] for e in self.asks[p]) for p in asks))

    def obi(self, levels=1):
        bid_depth, ask_depth = self.depth(levels)
        total = bid_depth + ask_depth
        return 0.0 if total == 0 else (bid_depth - ask_depth) / total

    def market(self, side, size):
        """Execute a market order; returns a list of (price, size) fills."""
        if side not in ("buy", "sell") or size <= 0:
            raise ValueError("side buy/sell and positive size required")
        book = self.asks if side == "buy" else self.bids
        fills = []
        remaining = size
        prices = sorted(book) if side == "buy" else sorted(book, reverse=True)
        for price in prices:
            if remaining <= 0:
                break
            level = book[price]
            while level and remaining > 0:
                entry = level[0]
                take = min(entry[0], remaining)
                entry[0] -= take
                remaining -= take
                fills.append((price, take))
                if entry[0] == 0:
                    oid = entry[1]
                    level.pop(0)
                    self._live.pop(oid, None)
            if not level:
                del book[price]
        if remaining > 0:
            raise ValueError("insufficient depth for the market order")
        return fills


def simulate_snapshots(n_steps=4000, seed=0, impact=0.4, spread_ticks=2,
                       tick=0.01, depth_mean=500.0, depth_sd=0.4):
    """Simulate a mid path with book snapshots and a next-change response.

    The next mid change is ``impact * OBI + noise``, so the imbalance has
    predictive power by construction. The exercise is to measure it.
    """
    rng = np.random.default_rng(seed)
    mid = np.empty(n_steps)
    mid[0] = 100.0
    obi = np.zeros(n_steps)
    bid_depth = np.empty(n_steps)
    ask_depth = np.empty(n_steps)
    spread = spread_ticks * tick
    changes = np.zeros(n_steps)
    for t in range(n_steps - 1):
        bd = depth_mean * np.exp(rng.normal(0, depth_sd))
        ad = depth_mean * np.exp(rng.normal(0, depth_sd))
        bid_depth[t], ask_depth[t] = bd, ad
        obi[t] = (bd - ad) / (bd + ad)
        shock = rng.normal(0, tick)
        changes[t + 1] = impact * obi[t] * tick + shock
        mid[t + 1] = mid[t] + changes[t + 1]
    bid_depth[-1], ask_depth[-1] = bid_depth[-2], ask_depth[-2]
    obi[-1] = (bid_depth[-1] - ask_depth[-1]) / (bid_depth[-1] + ask_depth[-1])
    return {"mid": mid, "obi": obi, "bid_depth": bid_depth,
            "ask_depth": ask_depth, "spread": np.full(n_steps, spread),
            "changes": changes}


def roll_spread(prices):
    """Roll's implied spread from the negative autocovariance of price changes."""
    p = np.asarray(prices, dtype=float)
    if p.ndim != 1 or p.size < 10:
        raise ValueError("price vector of length >= 10 required")
    d = np.diff(p)
    cov = float(np.cov(d[1:], d[:-1], ddof=1)[0, 1])
    return float(2.0 * np.sqrt(-cov)) if cov < 0 else 0.0


def kyle_lambda(price_changes, signed_volume):
    """Kyle's lambda: the price impact per unit of signed order flow."""
    y = np.asarray(price_changes, dtype=float)
    x = np.asarray(signed_volume, dtype=float)
    if y.shape != x.shape or y.ndim != 1 or y.size < 10:
        raise ValueError("matching one-dimensional vectors of length >= 10")
    if np.var(x) <= 0:
        raise ValueError("signed volume must vary")
    return float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))


def amihud(returns, volume):
    """Amihud illiquidity: mean absolute return per unit of volume."""
    r = np.asarray(returns, dtype=float)
    v = np.asarray(volume, dtype=float)
    if r.shape != v.shape or r.ndim != 1 or np.any(v <= 0):
        raise ValueError("matching returns and positive volume required")
    return float(np.mean(np.abs(r) / v))


def effective_spread(trade_price, mid, side):
    """Effective half-spread in the direction of the trade, in price units."""
    price = float(trade_price)
    mid = float(mid)
    if side not in ("buy", "sell"):
        raise ValueError("side buy or sell required")
    return 2.0 * (price - mid) if side == "buy" else 2.0 * (mid - price)


def queue_fill_probability(position, n_trades=2000, mean_trade=50.0, seed=0):
    """Share of a simulated trade sequence left once the queue ahead has cleared.

    Trades arrive at the price with exponential size; the order fills when their
    cumulative size exceeds ``position``. The result is the fill probability if
    trading stops at a random point in the sequence, not after all ``n_trades``.
    """
    if position < 0:
        raise ValueError("nonnegative queue position required")
    rng = np.random.default_rng(seed)
    sizes = rng.exponential(mean_trade, n_trades)
    cumulative = np.cumsum(sizes)
    return float(np.mean(cumulative > position))
