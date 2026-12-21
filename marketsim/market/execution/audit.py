"""Market-local exchange audit. No Security, agent or repository references."""

from __future__ import annotations

from dataclasses import dataclass, field

from marketsim.market.fourheap.exchange_events import CommandResult
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price


@dataclass(slots=True)
class ExchangeAudit:
    """The existing session ledger, owned independently of instrument valuation."""

    asset_id: int
    day: int
    tick: int | None = None
    submitted_orders: list[dict] = field(default_factory=list)
    submitted_records: dict[int, dict] = field(default_factory=dict)
    executions: list[dict] = field(default_factory=list)
    arrivals: list[tuple[int, int, int]] = field(default_factory=list)
    command_results: list[CommandResult] = field(default_factory=list)
    event_seq: int = 0
    arrival_seq: int = 0
    execution_seq: int = 0
    remainders: dict[int, dict] = field(default_factory=dict)
    cancellations: dict[int, tuple[str, int | None, int]] = field(default_factory=dict)

    @staticmethod
    def order_record(order: Order) -> dict:
        """Initial order snapshot, taken before matching mutates quantity."""
        return {
            "day": order.day,
            "price": order.price,
            "order_type": order.order_type,
            "quantity": order.quantity,
            "agent_id": order.agent_id,
            "time": order.time,
            "order_id": order.order_id,
            "asset_id": order.asset_id,
            "executed_price": None,
            "executed_mode": None,
            "parent_id": order.parent_id,
            "root_order_id": getattr(order, "root_order_id", order.order_id),
            "seq_num": getattr(order, "seq_num", None),
            "matched_with": None,
            "valid_until": order.valid_until,
        }

    def register_submission(self, *, order: Order) -> dict:
        record = self.order_record(order)
        self.submitted_orders.append(record)
        self.submitted_records[order.order_id] = record
        return record

    def record_arrival(self, *, order: Order, tick: int) -> int:
        self.event_seq += 1
        self.arrival_seq = self.event_seq
        self.arrivals.append((tick, self.arrival_seq, order.order_id))
        return self.arrival_seq

    def record_execution(
        self,
        arriving: Order,
        resting: Order,
        price: Price,
        quantity: int,
        arrival_seq: int | None,
        trading_phase: str,
    ) -> None:
        """One canonical execution, independent of the two settlement legs."""
        self.execution_seq += 1
        self.event_seq += 1
        buying = arriving if arriving.order_type == 1 else resting
        selling = arriving if arriving.order_type == -1 else resting
        self.executions.append(
            {
                "day": self.day,
                "time_tick": self.tick,
                "event_seq": self.event_seq,
                "arrival_seq": arrival_seq,
                "asset_id": self.asset_id,
                "price": float(price),
                "quantity": int(quantity),
                "buy_order_id": buying.order_id,
                "sell_order_id": selling.order_id,
                "buy_agent_id": buying.agent_id,
                "sell_agent_id": selling.agent_id,
                "aggressor_side": "BUY" if arriving.order_type == 1 else "SELL",
                "trading_phase": trading_phase,
            }
        )

    def record_order_event(
        self, event: str, order: Order, reason: str | None = None, tick: int | None = None
    ) -> None:
        if event == "remainder":
            self.remainders[order.order_id] = self.order_record(order)
        elif event == "cancelled":
            self.cancellations.setdefault(
                order.order_id,
                (
                    reason or "AGENT_WITHDRAWAL",
                    tick if tick is not None else self.tick,
                    int(order.quantity),
                ),
            )
