"""Value-level reference vectors for a future non-Python matching adapter."""

from __future__ import annotations

import json
from dataclasses import fields, is_dataclass
from decimal import Context, Decimal, localcontext
from pathlib import Path
from typing import Any

import pytest

from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.matching import MarketBatch, MatchingBackend, PythonMatchingBackend
from marketsim.market.fourheap.exchange_events import CancelAllOrders, CancelOrder, ModifyOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext


class MatchingContractVector:
    """The input is already sealed; never call EventQueue from a matcher test."""

    ASSET_ID = 7
    DAY = 0
    REGISTERED_IDS = (2, 8, 12)
    DECIMAL_PRECISION = 28

    @classmethod
    def metadata(cls) -> dict:
        return {
            "asset_id": cls.ASSET_ID,
            "day": cls.DAY,
            "registered_ids": list(cls.REGISTERED_IDS),
            "decimal_precision": cls.DECIMAL_PRECISION,
            "decimal_rounding": Context(prec=cls.DECIMAL_PRECISION).rounding,
        }

    @classmethod
    def value(cls, item: Any) -> Any:
        # Keep decimal precision, numeric types, and command variants. Never
        # compare Order objects (their equality intentionally checks only IDs).
        if isinstance(item, Decimal):
            return {"decimal": str(item)}
        if isinstance(item, float):
            return {"float_hex": item.hex()}
        if is_dataclass(item):
            return {
                "type": type(item).__name__,
                **{field.name: cls.value(getattr(item, field.name)) for field in fields(item)},
            }
        if isinstance(item, dict):
            return {str(key): cls.value(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [cls.value(value) for value in item]
        if item is None or type(item) in (str, int, bool):
            return item
        raise TypeError(f"Unspecified contract value: {type(item)}")

    @classmethod
    def run(cls, *, mode: str, backend: MatchingBackend) -> list[dict]:
        asset_id, day = cls.ASSET_ID, cls.DAY
        low, high, seller = cls.REGISTERED_IDS
        owners = {agent_id: OwnedOrderIds(owner_id=agent_id) for agent_id in (low, high, seller)}
        child_ids = MarketChildIds(asset_id)
        audit = ExchangeAudit(asset_id=asset_id, day=day)
        book = backend.create_book(asset_id=asset_id, child_ids=child_ids, audit=audit)
        book.start_resting_replication()

        def order(
            *,
            agent: int,
            side: int,
            quantity: int,
            price: str,
            tick: int,
            expiry: int | None = None,
        ) -> Order:
            return Order(
                asset_id=asset_id,
                agent_id=agent,
                day=day,
                time=tick,
                order_id=owners[agent].next_root(),
                order_type=side,
                quantity=quantity,
                price=Price(Decimal(price)),
                valid_until=expiry,
            )

        # Equal price; the lower order ID arrived later. The first sell must
        # execute against the lower ID, not the earlier arrival.
        high_bid = order(agent=high, side=1, quantity=7, price="100.00", tick=0)
        low_bid = order(agent=low, side=1, quantity=4, price="100.00", tick=0)
        ask = order(agent=seller, side=-1, quantity=3, price="100.01", tick=0, expiry=1)
        sweep = order(agent=seller, side=-1, quantity=6, price="99.50", tick=1)
        # 2 of high_bid's 7 units will have traded; replacement leaves 8.
        modify = ModifyOrder(
            asset_id=asset_id,
            agent_id=high,
            day=day,
            time=2,
            request_id="replace",
            root_order_id=high_bid.order_id,
            replacement_order_id=owners[high].next_root(),
            new_total_quantity=10,
            new_price=Price(Decimal("99.99")),
        )
        unauthorized = CancelOrder(
            asset_id=asset_id,
            agent_id=low,
            day=day,
            time=2,
            request_id="wrong-owner",
            root_order_id=high_bid.order_id,
        )
        cancelled = CancelAllOrders(
            asset_id=asset_id,
            agent_id=high,
            day=day,
            time=3,
            request_id="withdraw",
            resting_before_tick=3,
        )
        unknown = CancelOrder(
            asset_id=asset_id,
            agent_id=99,
            day=day,
            time=3,
            request_id="unregistered",
            root_order_id=high_bid.order_id,
        )

        transcript = []
        for tick, events in enumerate(
            ((high_bid, low_bid, ask), (sweep,), (unauthorized, modify), (cancelled, unknown), ())
        ):
            audit.tick = tick
            with TickContext.worker_preparation(day=day, tick=tick, asset_id=asset_id):
                book.cancel_outdated_orders(current_time=tick)
                preparation = {
                    "delta": cls.value(book.drain_resting_changes()),
                    "count": book.resting_order_count(),
                    "best_bid": cls.value(book.get_best_bid()),
                    "best_ask": cls.value(book.get_best_ask()),
                    "cancellations": cls.value(audit.cancellations),
                }

            # The input transcript records the values BEFORE the engine can
            # mutate them. Audit submissions are the existing exchange ingress.
            for seq, event in enumerate(events, start=1):
                if isinstance(event, Order):
                    event.seq_num = seq
                    audit.register_submission(order=event)
            batch = MarketBatch(asset_id, day, tick, mode, frozenset(owners), tuple(events))
            arrivals = cls.value(events)
            with TickContext.worker_execution(day=day, tick=tick, asset_id=asset_id):
                result = backend.match(batch=batch, book=book, audit=audit, timings=PhaseTimings())
            transcript.append(
                {
                    "tick": tick,
                    "arrivals": arrivals,
                    "preparation": preparation,
                    "result": cls.value(result),
                    "execution_delta": cls.value(book.drain_resting_changes()),
                    "resting": cls.value(list(book.resting_orders())),
                    "resting_count": book.resting_order_count(),
                    "best_bid": cls.value(book.get_best_bid()),
                    "best_ask": cls.value(book.get_best_ask()),
                    "midprices": cls.value(dict(book.midprices)),
                    "allocator": cls.value(child_ids.snapshot()),
                    "audit": cls.value(audit),
                }
            )

        assert transcript[0]["midprices"]["0"] == {"decimal": "100.005"}
        assert audit.executions[0]["buy_agent_id"] == low
        assert audit.executions[1]["buy_agent_id"] == high
        assert audit.cancellations[ask.order_id][:2] == ("VALIDITY_EXPIRED", 2)
        assert [row.status for row in audit.command_results] == [
            "REJECTED",
            "APPLIED",
            "APPLIED",
            "REJECTED",
        ]
        assert audit.command_results[1].replacement_quantity == 8
        assert book.resting_order_count() == 0
        return transcript


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_native_matching_contract_reference(mode: str) -> None:
    fixture = Path(__file__).with_name("native_matching_contract_v1.json")
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    assert expected["version"] == 1
    assert expected["market"] == MatchingContractVector.metadata()
    with localcontext(Context(prec=MatchingContractVector.DECIMAL_PRECISION)):
        assert (
            MatchingContractVector.run(mode=mode, backend=PythonMatchingBackend()) == expected[mode]
        )
