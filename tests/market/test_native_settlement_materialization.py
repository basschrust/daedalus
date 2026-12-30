"""Settlement materialization checks without requiring the optional native wheel."""

from __future__ import annotations

from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Context, Decimal, Inexact, localcontext
from unittest.mock import Mock

import pytest

from marketsim.analysis.matching_transcript import MatchingTranscript
from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.native_matching import LegWire, RustMatchingBook, _OrderSnapshot
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import (
    CHILD_FLAG,
    MAX_SIGNED_BIGINT,
    SEQUENCE_BITS,
    MarketChildIds,
)
from marketsim.utils.tick_phases import TickContext


class SettlementFixture:
    """Supply already verified fill data at the adapter's private record/clear boundary."""

    ASSET = 7
    DAY = 3
    TICK = 10

    def __init__(self) -> None:
        self.engine = Mock(spec=["clear"])
        self.book = RustMatchingBook(
            engine=self.engine,
            asset_id=self.ASSET,
            child_ids=MarketChildIds(self.ASSET),
            audit=ExchangeAudit(self.ASSET, self.DAY, self.TICK),
        )

    def order(
        self, *, identity: int, side: int, quantity: int, limit: Price, parent: int | None = None
    ) -> Order:
        return Order(
            asset_id=self.ASSET,
            day=self.DAY,
            time=self.TICK - 1,
            agent_id=11 + side,
            order_id=identity,
            parent_id=parent,
            root_order_id=parent,
            order_type=side,
            quantity=quantity,
            price=limit,
            valid_until=self.TICK + 1,
            seq_num=2,
        )

    def record(
        self, *, order: Order, quantity: int, price: Price, cents: int, arrived: bool, other: int
    ) -> tuple[_OrderSnapshot, LegWire]:
        snapshot = _OrderSnapshot.capture(order)
        self.book._record_leg(
            order=order,
            snapshot=snapshot,
            quantity=quantity,
            price=price,
            cents=cents,
            arrived=arrived,
            other=other,
        )
        return snapshot, (order.order_id, quantity, cents, arrived, other)


def test_partial_fill_reuses_source_snapshot_and_detaches_settlement() -> None:
    fixture = SettlementFixture()
    root = (1 << 53) + 1
    child = CHILD_FLAG | (fixture.ASSET << SEQUENCE_BITS)
    price, limit = Price(Decimal("100.01")), Price(Decimal("101.02"))
    buy = fixture.order(identity=child, side=1, quantity=9, limit=limit, parent=root)
    sell = fixture.order(identity=5, side=-1, quantity=2, limit=price)
    buy_snapshot, buy_wire = fixture.record(
        order=buy, quantity=2, price=price, cents=10001, arrived=True, other=sell.order_id
    )
    sell_snapshot, sell_wire = fixture.record(
        order=sell, quantity=2, price=price, cents=10001, arrived=False, other=buy.order_id
    )
    # The source fragment has its original outstanding quantity. Neither the
    # partial fill nor the full fill allocates another immutable order wire.
    assert fixture.book._matched_legs[child].snapshot is buy_snapshot
    assert fixture.book._matched_legs[sell.order_id].snapshot is sell_snapshot
    assert buy_snapshot.wire[6] == 9
    assert fixture.book._matched_legs[child].quantity == buy.quantity == 2
    assert buy.executed_price is price and buy.executed_mode == "arrived"
    expected_buy = MatchingTranscript.value(buy)
    expected_sell = MatchingTranscript.value(sell)
    # Once recorded, the externally owned mutable inputs must not be used
    # to reconstruct the settlement legs. Deliberately corrupt both.
    buy.quantity = 999
    buy.price = Price(1)
    buy.root_order_id = 0
    buy.matched_with = -1
    sell.agent_id = 999
    sell.executed_price = Price(1)
    fixture.engine.clear.return_value = [sell_wire, buy_wire]
    with TickContext.worker_execution(day=fixture.DAY, tick=fixture.TICK, asset_id=fixture.ASSET):
        result = fixture.book.market_clear(current_time=fixture.TICK)
    assert [row.order.order_id for row in result] == [sell.order_id, child]
    assert MatchingTranscript.value(result[0].order) == expected_sell
    assert MatchingTranscript.value(result[1].order) == expected_buy
    assert result[0].order is not sell and result[1].order is not buy
    assert result[0].order is not result[1].order
    assert result[1].order.price is limit and result[1].price is price
    assert result[1].volume == 2 and result[1].cash == Decimal("200.02")
    assert result[0].cash == Decimal("-200.02")
    assert not fixture.book._matched_legs
    assert buy_snapshot.wire[6] == 9


@pytest.mark.parametrize("rounding", [ROUND_DOWN, ROUND_HALF_EVEN])
@pytest.mark.parametrize("precision", [11, 28])
def test_cash_reuses_first_price_per_side_and_only_within_one_clear(
    rounding: str, precision: int
) -> None:
    fixture = SettlementFixture()
    context = Context(prec=precision, rounding=rounding)
    low, high, next_price = (Price(Decimal(raw)) for raw in ("0.01", "100000000.00", "12.34"))
    # Independent reference expression: the first execution price on each
    # side is kept even when following executions occur at another price.
    # Large quantities exercise context rounding and exact Decimal flags.
    first_clear = [
        (1, 1, high, 10_000_000_000, MAX_SIGNED_BIGINT),
        (2, -1, low, 1, 3),
        (3, 1, low, 1, 3),
        (4, -1, high, 10_000_000_000, MAX_SIGNED_BIGINT),
    ]
    second_clear = [
        (5, -1, next_price, 1234, 17),
        (6, 1, next_price, 1234, 17),
    ]
    for rows in (first_clear, second_clear):
        wires: list[LegWire] = []
        first_prices: dict[int, Price] = {}
        for identity, side, price, cents, quantity in rows:
            order = fixture.order(identity=identity, side=side, quantity=quantity, limit=price)
            _, wire = fixture.record(
                order=order,
                quantity=quantity,
                price=price,
                cents=cents,
                arrived=side == 1,
                other=identity + 100,
            )
            wires.append(wire)
            first_prices.setdefault(side, price)
        with localcontext(context) as reference:
            expected = [
                int(quantity) * Decimal(first_prices[side]) * side
                for _, side, _, _, quantity in rows
            ]
            flags = reference.flags.copy()
        fixture.engine.clear.return_value = wires
        with (
            localcontext(context) as candidate,
            TickContext.worker_execution(
                day=fixture.DAY, tick=fixture.TICK, asset_id=fixture.ASSET
            ),
        ):
            actual = fixture.book.market_clear(current_time=fixture.TICK)
            assert candidate.flags == flags
        assert [row.order.order_id for row in actual] == [row[0] for row in rows]
        assert [row.price for row in actual] == [row[2] for row in rows]
        assert all(type(row.cash) is Decimal for row in actual)
        assert [row.cash.as_tuple() for row in actual] == [cash.as_tuple() for cash in expected]
        assert not fixture.book._matched_legs


@pytest.mark.parametrize("fault", ["outstanding", "bool", "omitted"])
def test_clear_verifies_executed_quantity_not_original_outstanding(fault: str) -> None:
    fixture = SettlementFixture()
    order = fixture.order(identity=1, side=1, quantity=9, limit=Price(100))
    _, wire = fixture.record(
        order=order, quantity=1, price=Price(100), cents=10000, arrived=True, other=2
    )
    identity, quantity, cents, arrived, other = wire
    assert quantity == 1
    fixture.engine.clear.return_value = (
        []
        if fault == "omitted"
        else [(identity, 9 if fault == "outstanding" else True, cents, arrived, other)]
    )
    with TickContext.worker_execution(day=fixture.DAY, tick=fixture.TICK, asset_id=fixture.ASSET):
        with pytest.raises(RuntimeError, match="Native clear"):
            fixture.book.market_clear(current_time=fixture.TICK)
        with pytest.raises(RuntimeError, match="discard"):
            fixture.book.market_clear(current_time=fixture.TICK)


def test_cash_decimal_trap_remains_fail_closed() -> None:
    fixture = SettlementFixture()
    price = Price(Decimal("100000000.00"))
    quantity = MAX_SIGNED_BIGINT
    order = fixture.order(identity=1, side=1, quantity=quantity, limit=price)
    _, wire = fixture.record(
        order=order, quantity=quantity, price=price, cents=10_000_000_000, arrived=True, other=2
    )
    fixture.engine.clear.return_value = [wire]
    context = Context(prec=11, traps=[Inexact])
    with localcontext(context), pytest.raises(Inexact):
        int(quantity) * Decimal(price) * order.order_type
    with (
        localcontext(context),
        TickContext.worker_execution(day=fixture.DAY, tick=fixture.TICK, asset_id=fixture.ASSET),
    ):
        with pytest.raises(Inexact):
            fixture.book.market_clear(current_time=fixture.TICK)
        with pytest.raises(RuntimeError, match="discard"):
            fixture.book.market_clear(current_time=fixture.TICK)
