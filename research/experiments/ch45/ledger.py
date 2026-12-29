"""The cash and position ledger printed in Chapter 45."""
from dataclasses import dataclass
from collections import defaultdict

@dataclass(frozen=True)
class Fill:
    event_id: str
    order_id: str
    instrument: str
    side: int       # +1 buy, -1 sell
    quantity: int   # positive whole units
    price: float
    fee: float
    timestamp_ns: int
    sequence: int

class Ledger:
    def __init__(self, cash: float):
        if cash < 0:
            raise ValueError("initial cash must be nonnegative")
        self.cash = float(cash)
        self.positions = defaultdict(int)
        self.seen_events = set()
        self.fills = []

    def apply_fill(self, fill: Fill) -> None:
        if fill.event_id in self.seen_events:
            raise ValueError("duplicate event id")
        if fill.side not in (-1, 1) or fill.quantity <= 0:
            raise ValueError("invalid side or quantity")
        if fill.price <= 0 or fill.fee < 0:
            raise ValueError("invalid price or fee")
        signed_qty = fill.side * fill.quantity
        self.cash -= signed_qty * fill.price + fill.fee
        self.positions[fill.instrument] += signed_qty
        self.seen_events.add(fill.event_id)
        self.fills.append(fill)

    def equity(self, marks: dict[str, float]) -> float:
        missing = set(self.positions) - set(marks)
        if missing:
            raise ValueError(f"missing marks: {sorted(missing)}")
        if any(p <= 0 for p in marks.values()):
            raise ValueError("marks must be positive")
        return self.cash + sum(
            qty * marks[symbol] for symbol, qty in self.positions.items()
        )
