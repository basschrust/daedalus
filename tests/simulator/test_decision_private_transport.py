"""Private observation deltas remain exact, owner-scoped and session-local."""

from dataclasses import dataclass, fields, is_dataclass, replace
from decimal import Decimal
from pickle import dumps, loads
from struct import pack, unpack
from typing import Any

import pytest

from marketsim.market.market_data.order_flow_view import (
    OrderFlowCancellation,
    OrderFlowFill,
    OrderFlowOrder,
    OrderFlowView,
)
from marketsim.market.market_data.participant_view import (
    ArbitrageInputsView,
    CashBalanceView,
    CommandAcknowledgement,
    DailyMomentumBar,
    DailyMomentumHistory,
    FuturesReplicationView,
    MarketMakerInputsView,
    MarketMakerParametersView,
    MomentumParametersView,
    OptionMakerInputsView,
    OptionSeriesParametersView,
    OrderArrivalView,
    OwnExecutionView,
    OwnOrderView,
    ParticipantReports,
    ParticipantView,
    PendingCommandView,
    PositionView,
    RelativeMomentumHistoryView,
    StrategyInputsView,
    TradingParametersView,
)
from marketsim.simulator.decision_private_transport import (
    PrivateObservationTransport,
    RecordDelta,
    RetainedRecords,
    SequenceDelta,
)


class ReferenceComparison(PrivateObservationTransport):
    """Independent 6.b.1 comparison oracle, including unusual scalar values."""

    @classmethod
    def _exact_equal(cls, left: Any, right: Any) -> bool:
        if left is right:
            return True
        kind = type(left)
        if kind is not type(right):
            return False
        if kind in (int, str, bool, bytes, type(None)):
            return left == right
        if isinstance(left, Decimal):
            return left.compare_total(right) == 0
        if isinstance(left, float):
            return pack("!d", left) == pack("!d", right)
        if isinstance(left, tuple):
            return len(left) == len(right) and all(
                cls._exact_equal(a, b) for a, b in zip(left, right, strict=True)
            )
        if is_dataclass(left):
            return all(
                cls._exact_equal(getattr(left, name), getattr(right, name))
                for name in kind.__match_args__
            )
        return left == right


@dataclass(frozen=True)
class CustomRecord:
    value: Any


class CustomFloat(float):
    pass


class CustomTuple(tuple):
    pass


def participant(*, owner: int, day: int = 0, tick: int = 0) -> ParticipantView:
    return ParticipantView(
        agent_id=owner,
        day=day,
        tick=tick,
        base_currency="PLN",
        positions=(PositionView(1, 2, 0, Decimal("0.00"), Decimal("0"), None, None),),
        cash_balances=(CashBalanceView("PLN", Decimal("100.00")),),
        open_orders=(OwnOrderView(1, 7, 7, 1, Decimal("9.00"), 10, 0, None, False),),
        pending_commands=(PendingCommandView(1, 3, "r", "cancel", 7),),
        reports=None,
        trading_parameters=(TradingParametersView(1, 2, 0, 100.0, 1.0, 0.0, None, False, 0.0),),
        momentum_parameters=(MomentumParametersView(1, 10.0, (10.0, 11.0), 2.0),),
        relative_momentum_history=RelativeMomentumHistoryView(
            "2026-01-01",
            (DailyMomentumHistory(1, "X", (DailyMomentumBar("2026-01-01", 2.0, 3.0),)),),
        ),
        strategy_inputs=(StrategyInputsView(1, (0, 10.0)),),
        market_maker_inputs=MarketMakerInputsView(
            (MarketMakerParametersView(1, 0.0, ((Decimal("0"), None, Decimal("0.01")),)),), 0
        ),
        option_maker_inputs=OptionMakerInputsView(
            (OptionSeriesParametersView(1, 0.0, 0.2, 0.1),), (1,), (2,)
        ),
        arbitrage_inputs=ArbitrageInputsView(
            (FuturesReplicationView(2, Decimal("10"), ((1, Decimal("0.5")),)),), (1,)
        ),
    )


def order(*, sequence: int) -> OrderFlowOrder:
    return OrderFlowOrder(sequence, sequence // 100, 1, Decimal("10.00"), 10)


def test_all_channels_reconstruct_and_empty_fields_are_not_stale() -> None:
    encoder = PrivateObservationTransport(agent_id=3)
    decoder = PrivateObservationTransport(agent_id=3)
    first = replace(
        participant(owner=3),
        order_flow=(OrderFlowView(1, 0, 0, 0, 0, (order(sequence=1), order(sequence=2))),),
    )
    second = replace(
        first,
        tick=1,
        positions=(
            replace(first.positions[0], collateral=Decimal("-0.00")),
            replace(first.positions[0], asset_id=2, quantity=10),
        ),
        cash_balances=(CashBalanceView("PLN", Decimal("100.0")),),
        open_orders=(),
        pending_commands=(),
        reports=ParticipantReports(3, 0, 0, (), (), ()),
        trading_parameters=(replace(first.trading_parameters[0], volume_factor=-0.0),),
        momentum_parameters=(),
        relative_momentum_history=None,
        strategy_inputs=(),
        market_maker_inputs=replace(first.market_maker_inputs, previous_tick_volume=5),
        option_maker_inputs=replace(first.option_maker_inputs, hedge_future_ids=()),
        arbitrage_inputs=None,
        order_flow=(
            OrderFlowView(
                1,
                0,
                1,
                0,
                1,
                (
                    replace(order(sequence=2), fills=(OrderFlowFill(0, Decimal("10.0"), 2),)),
                    order(sequence=3),
                ),
            ),
        ),
    )
    third = replace(second, tick=2, order_flow=(), reports=None)
    fourth = participant(owner=3, day=1, tick=0)
    for expected in (first, second, third, fourth):
        frame = encoder.encode(view=expected, day=expected.day, tick=expected.tick)
        actual = decoder.decode(
            frame=loads(dumps(frame, protocol=5)), day=expected.day, tick=expected.tick
        )
        assert actual == expected
        assert repr(actual) == repr(expected)
        if expected is second:
            assert actual.cash_balances[0].amount.as_tuple() == Decimal("100.0").as_tuple()
            assert actual.positions[0].collateral.is_signed()
            assert pack("!d", actual.trading_parameters[0].volume_factor) == pack("!d", -0.0)
        if expected.tick == 0:
            assert frame.full == expected and frame.delta is None


def test_keyed_sequences_handle_removal_insertion_reorder_and_ambiguous_keys() -> None:
    encoder = PrivateObservationTransport(agent_id=3)
    decoder = PrivateObservationTransport(agent_id=3)
    base = participant(owner=3)
    a, b, c = (replace(base.open_orders[0], order_id=i, root_order_id=i) for i in (1, 2, 3))
    frames = [
        replace(base, open_orders=(a, b, c)),
        replace(base, tick=1, open_orders=(c, replace(a, quantity=2))),
        replace(base, tick=2, open_orders=(a, a)),
        replace(base, tick=3, open_orders=(b, a, c)),
    ]
    for expected in frames:
        frame = encoder.encode(view=expected, day=0, tick=expected.tick)
        actual = decoder.decode(frame=frame, day=0, tick=expected.tick)
        assert actual.open_orders == expected.open_orders


def test_wrong_owner_missing_and_duplicate_frames_are_rejected() -> None:
    encoder = PrivateObservationTransport(agent_id=3)
    decoder = PrivateObservationTransport(agent_id=3)
    peer = PrivateObservationTransport(agent_id=4)
    first = encoder.encode(view=participant(owner=3), day=0, tick=0)
    second = encoder.encode(view=participant(owner=3, tick=1), day=0, tick=1)
    with pytest.raises(ValueError, match="owner or clock"):
        peer.decode(frame=first, day=0, tick=0)
    with pytest.raises(ValueError, match="owner or clock"):
        decoder.decode(frame=second, day=0, tick=1)
    with pytest.raises(ValueError, match="owner or clock"):
        encoder.encode(view=participant(owner=4, tick=2), day=0, tick=2)
    decoder.decode(frame=first, day=0, tick=0)
    with pytest.raises(ValueError, match="clock must advance"):
        decoder.decode(frame=first, day=0, tick=0)
    assert decoder.decode(frame=second, day=0, tick=1) == participant(owner=3, tick=1)


def test_invalid_retained_index_fails_without_advancing_cache() -> None:
    encoder = PrivateObservationTransport(agent_id=3)
    decoder = PrivateObservationTransport(agent_id=3)
    first = encoder.encode(view=participant(owner=3), day=0, tick=0)
    decoder.decode(frame=first, day=0, tick=0)
    second = encoder.encode(view=participant(owner=3, tick=1), day=0, tick=1)
    invalid = replace(
        second,
        delta=RecordDelta((("open_orders", SequenceDelta((RetainedRecords(9, 1),))),)),
    )
    with pytest.raises(ValueError, match="Invalid private retained range"):
        decoder.decode(frame=invalid, day=0, tick=1)
    assert decoder.decode(frame=second, day=0, tick=1) == participant(owner=3, tick=1)


def test_large_rolling_order_flow_keeps_delta_small() -> None:
    encoder = PrivateObservationTransport(agent_id=3)
    decoder = PrivateObservationTransport(agent_id=3)
    first = replace(
        participant(owner=3),
        order_flow=(OrderFlowView(1, 0, 0, 0, 0, tuple(order(sequence=i) for i in range(500))),),
    )
    decoder.decode(frame=encoder.encode(view=first, day=0, tick=0), day=0, tick=0)
    orders = tuple(
        (
            replace(order(sequence=i), cancellations=(OrderFlowCancellation(0, 2),))
            if i == 250
            else order(sequence=i)
        )
        for i in range(20, 520)
    )
    second = replace(
        first,
        tick=1,
        order_flow=(OrderFlowView(1, 0, 1, 0, 1, orders),),
    )
    frame = encoder.encode(view=second, day=0, tick=1)
    payload = dumps(frame, protocol=5)
    assert len(payload) < len(dumps(second, protocol=5)) / 5
    assert decoder.decode(frame=loads(payload), day=0, tick=1) == second


def test_dense_flow_fast_path_matches_generic_delta_including_exact_prices() -> None:
    old = tuple(order(sequence=i) for i in range(10, 30))
    changed = replace(old[7], price=Decimal("10.0"))
    for new in (
        old[5:7] + (changed,) + old[8:] + (order(sequence=30),),
        (old[4], old[2], old[4]),  # Duplicate/reordered custom window.
        old[3:9],  # Removed rows at both ends.
        (order(sequence=9),) + old,  # Earlier window start.
        tuple(order(sequence=i) for i in range(40, 50)),
    ):
        changed_flag, delta = PrivateObservationTransport._order_flow_delta(old=old, new=new)
        actual = (
            PrivateObservationTransport._apply_sequence(old=old, delta=delta)
            if isinstance(delta, SequenceDelta)
            else delta
        )
        assert changed_flag
        assert repr(actual) == repr(new)


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        (Decimal("1.0"), Decimal("1.00"), False),
        (Decimal("-0.00"), Decimal("0.00"), False),
        (Decimal("-0.00"), Decimal("-0.00"), True),
        (Decimal("NaN17"), Decimal("NaN17"), True),
        (Decimal("NaN17"), Decimal("NaN18"), False),
        (Decimal("sNaN17"), Decimal("NaN17"), False),
        (Decimal("sNaN17"), Decimal("sNaN17"), True),
        (Decimal("Infinity"), Decimal("-Infinity"), False),
        (0.0, -0.0, False),
        (1.25, 1.25, True),
        (1.25, 1.5, False),
        (float("inf"), float("inf"), True),
        (float("inf"), float("-inf"), False),
        (
            unpack("!d", bytes.fromhex("7ff8000000000041"))[0],
            unpack("!d", bytes.fromhex("7ff8000000000041"))[0],
            True,
        ),
        (
            unpack("!d", bytes.fromhex("7ff8000000000041"))[0],
            unpack("!d", bytes.fromhex("7ff8000000000042"))[0],
            False,
        ),
        (
            unpack("!d", bytes.fromhex("7ff0000000000041"))[0],
            unpack("!d", bytes.fromhex("7ff8000000000041"))[0],
            False,
        ),
        (True, 1, False),
        (1, 1.0, False),
        (1.0, Decimal("1.0"), False),
        (None, 0, False),
        (CustomFloat(1), 1.0, False),
        (CustomFloat(0.0), CustomFloat(-0.0), False),
        (CustomTuple((0.0,)), CustomTuple((-0.0,)), False),
        (CustomTuple((1,)), (1,), False),
        (CustomRecord(Decimal("1.00")), CustomRecord(Decimal("1.0")), False),
        ((1, (0.0,)), (1, (-0.0,)), False),
        ((1,), (1, 2), False),
    ],
)
def test_exact_scalar_and_fallback_comparisons(left: Any, right: Any, same: bool) -> None:
    # Test the root dispatcher and the inlined scalar loop of a known record,
    # even with unusual runtime types (annotations do not coerce values).
    for before, after in (
        (left, right),
        ((left,), (right,)),
        (CashBalanceView("PLN", left), CashBalanceView("PLN", right)),
    ):
        assert ReferenceComparison._exact_equal(before, after) is same
        assert PrivateObservationTransport._exact_equal(before, after) is same
        assert PrivateObservationTransport._exact_equal(after, before) is same


def test_known_record_readers_cover_every_field() -> None:
    view = replace(
        participant(owner=3),
        reports=ParticipantReports(
            3,
            0,
            0,
            (OrderArrivalView(1, 0, 0, 1, 7, 1, Decimal("10.00"), 10),),
            (OwnExecutionView(1, 0, 0, 2, 7, 7, 1, Decimal("10.00"), 2),),
            (CommandAcknowledgement(1, 0, 0, "r", "cancel", "ok", "", (7,), 2, None, 0, 3),),
        ),
        order_flow=(
            OrderFlowView(
                1,
                0,
                1,
                0,
                1,
                (
                    replace(
                        order(sequence=1),
                        fills=(OrderFlowFill(0, Decimal("10.00"), 2),),
                        cancellations=(OrderFlowCancellation(0, 3),),
                    ),
                ),
            ),
        ),
    )
    stack = [view]
    covered = set()
    while stack:
        record = stack.pop()
        if isinstance(record, tuple):
            stack.extend(record)
            continue
        if not is_dataclass(record):
            continue
        covered.add(type(record))
        copied = loads(dumps(record, protocol=5))
        assert copied is not record
        assert ReferenceComparison._exact_equal(record, copied)
        assert PrivateObservationTransport._exact_equal(record, copied)
        for field in fields(record):
            value = getattr(record, field.name)
            stack.append(value)
            # Force each leaf/child to differ, including optional and tuple
            # fields. The oracle must reject every changed observation field.
            changed = replace(copied, **{field.name: 0 if value is None else None})
            assert not ReferenceComparison._exact_equal(record, changed), field.name
            assert not PrivateObservationTransport._exact_equal(record, changed), field.name
    assert set(PrivateObservationTransport._RECORD_READERS) <= covered


def test_retained_identity_and_nested_changes_match_reference_frames() -> None:
    encoder = PrivateObservationTransport(agent_id=3)
    reference = ReferenceComparison(agent_id=3)
    decoder = PrivateObservationTransport(agent_id=3)
    base = participant(owner=3)
    flow = tuple(order(sequence=i) for i in range(10, 30))
    orders = tuple(replace(base.open_orders[0], order_id=i) for i in (1, 2, 3))
    first = replace(base, open_orders=orders, order_flow=(OrderFlowView(1, 0, 0, 0, 0, flow),))
    identical = replace(
        first,
        tick=1,
        open_orders=tuple(list(orders)),
        positions=tuple(list(first.positions)),
        order_flow=tuple(list(first.order_flow)),
    )
    changed = replace(
        identical,
        tick=2,
        cash_balances=(CashBalanceView("PLN", Decimal("100.0")),),
        trading_parameters=(replace(base.trading_parameters[0], volume_factor=-0.0),),
        open_orders=(orders[2], replace(orders[0], price=Decimal("9.0"))),
        order_flow=(
            replace(
                first.order_flow[0],
                tick=2,
                orders=flow[1:4] + (replace(flow[4], price=Decimal("10.0")),) + flow[5:],
            ),
        ),
    )
    duplicate = replace(changed, tick=3, open_orders=(orders[0], orders[0]))
    duplicate_same = replace(duplicate, tick=4, open_orders=tuple(list(duplicate.open_orders)))
    fresh_day = participant(owner=3, day=1, tick=0)
    for view in (first, identical, changed, duplicate, duplicate_same, fresh_day):
        frame = encoder.encode(view=view, day=view.day, tick=view.tick)
        expected = reference.encode(view=view, day=view.day, tick=view.tick)
        assert ReferenceComparison._exact_equal(frame, expected)
        if view is identical or view is duplicate_same:
            assert frame.delta == RecordDelta(())
        actual = decoder.decode(frame=loads(dumps(frame, protocol=5)), day=view.day, tick=view.tick)
        assert ReferenceComparison._exact_equal(actual, view)
