from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, Mapping

@dataclass(frozen=True)
class DecisionContext:
    decision_time: datetime
    dataset_version: str
    base_currency: str

class MarketView(Protocol):
    def history(self, instrument: str, field: str, count: int) -> tuple[float, ...]: ...

class Strategy(Protocol):
    def target_weights(self, context: DecisionContext, market: MarketView) -> Mapping[str, float]: ...

@dataclass(frozen=True)
class Order:
    order_id: str
    instrument: str
    quantity: float
    submitted_at: datetime

@dataclass(frozen=True)
class Fill:
    order_id: str
    quantity: float
    price: float
    fee: float
    executed_at: datetime
