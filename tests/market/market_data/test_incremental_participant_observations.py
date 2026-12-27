"""Private observation construction is incremental, not a second exchange ledger."""

from decimal import Decimal
from unittest.mock import Mock

import pytest

from marketsim.market.fourheap.exchange_events import ModifyOrder, OwnOrderObservation
from marketsim.market.fourheap.order import Order
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.participant_publisher import (
    ParticipantOrderViewCache,
    ParticipantViewPublisher,
)
from marketsim.market.market_data.participant_view import OwnOrderView, PendingCommandView
from marketsim.market.price import Price
from marketsim.simulator.decision_private_transport import PrivateObservationTransport
from marketsim.utils.tick_phases import TickPhase
from tests.market.market_data.test_market_gateway import execute, market_fixture, prepare


def full_order_views(*, market: Security, owner: int, tick: int) -> tuple[OwnOrderView, ...]:
    """Independent version of the pre-optimization snapshot algorithm."""
    rows: dict[int, OwnOrderView] = {}
    pending = [
        order
        for arrival, bucket in market.event_queue._scheduled_activities.items()
        if arrival >= tick
        for order in bucket
    ]
    resting = [
        order
        for order in market.order_book.resting_orders()
        if order.valid_until is None or order.valid_until >= tick
    ]
    for awaiting, orders in ((True, pending), (False, resting)):
        for order in orders:
            if order.agent_id == owner and order.quantity > 0:
                record = market._submitted_order_records[order.root_order_id]
                assert record["agent_id"] == owner
                rows[order.order_id] = OwnOrderView(
                    asset_id=market.asset_id,
                    order_id=order.order_id,
                    root_order_id=order.root_order_id,
                    order_type=order.order_type,
                    price=Decimal(record["price"]),
                    quantity=int(order.quantity),
                    arrival_tick=order.time,
                    valid_until=order.valid_until,
                    awaiting_arrival=awaiting,
                )
    return tuple(rows[identity] for identity in sorted(rows))


def test_incremental_private_views_match_full_reconstruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market, actors = market_fixture()
    markets = {7: market}
    cache = ParticipantOrderViewCache(day=0)
    ids = {}

    def add(
        *,
        name: str,
        owner: int,
        side: int,
        price: int,
        quantity: int,
        arrival: int,
        validity: int | None = None,
    ) -> None:
        identity = actors[owner].order_ids.next_root()
        ids[name] = identity
        market.add_orders(
            [
                Order(
                    order_id=identity,
                    agent_id=owner,
                    asset_id=7,
                    day=0,
                    time=arrival,
                    order_type=side,
                    price=Price(price),
                    quantity=quantity,
                    valid_until=validity,
                )
            ]
        )

    def captured(*, owner: int, tick: int):
        view = ParticipantViewPublisher.capture(
            actors[owner], markets, agent_id=owner, day=0, tick=tick, order_cache=cache
        )
        expected = full_order_views(market=market, owner=owner, tick=tick)
        assert PrivateObservationTransport._exact_equal(view.open_orders, expected)
        return view

    controller, _ = prepare(markets, 0)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1):
            add(name="keep", owner=1, side=1, price=98, quantity=7, arrival=0)
            add(name="part", owner=1, side=1, price=100, quantity=10, arrival=0)
            add(name="pending", owner=1, side=1, price=80, quantity=2, arrival=3)
            ids["replacement"] = actors[1].order_ids.next_root()
            market.submit_command(
                ModifyOrder(
                    agent_id=1,
                    asset_id=7,
                    day=0,
                    time=3,
                    request_id="later",
                    root_order_id=ids["keep"],
                    replacement_order_id=ids["replacement"],
                    new_price=Price(97),
                    new_total_quantity=8,
                )
            )
            captured(owner=1, tick=0)
        with controller.actor(2):
            add(name="expire", owner=2, side=-1, price=130, quantity=2, arrival=0, validity=1)
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 1)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1):
            first = captured(owner=1, tick=1)
            first_orders = {v.root_order_id: v for v in first.open_orders}
            assert first_orders[ids["pending"]].awaiting_arrival
            command = first.pending_commands[0]
            assert command == PendingCommandView(
                7,
                3,
                "later",
                "ModifyOrder",
                ids["keep"],
                ids["replacement"],
                Decimal("97.00"),
                8,
            )
        with controller.actor(2):
            assert captured(owner=2, tick=1).pending_commands == ()
            add(name="fill", owner=2, side=-1, price=100, quantity=4, arrival=1)
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 2)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1):
            second = captured(owner=1, tick=2)
            second_orders = {v.root_order_id: v for v in second.open_orders}
            assert second_orders[ids["keep"]] is first_orders[ids["keep"]]
            assert second_orders[ids["pending"]] is first_orders[ids["pending"]]
            assert second_orders[ids["part"]].quantity == 6
            assert second_orders[ids["part"]].order_id != ids["part"]
            assert first_orders[ids["part"]].quantity == 10
            assert second.pending_commands[0] is command
            # A second admission to an already indexed future bucket must be
            # visible immediately, without exposing other owners' observations.
            add(name="another", owner=1, side=1, price=79, quantity=1, arrival=3)
            assert len(captured(owner=1, tick=2).open_orders) == 4
        with controller.actor(2):
            assert captured(owner=2, tick=2).open_orders == ()
            with pytest.raises(RuntimeError):
                market.own_open_orders(agent_id=1, current_time=2)
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 3)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        # The incremental reader must not scan the complete resting book.
        scan = Mock(side_effect=AssertionError("unexpected full book scan"))
        with monkeypatch.context() as patch:
            patch.setattr(market.order_book, "resting_orders", scan)
            third = ParticipantViewPublisher.capture(
                actors[1], markets, agent_id=1, day=0, tick=3, order_cache=cache
            )
            scan.assert_not_called()
        assert PrivateObservationTransport._exact_equal(
            third.open_orders, full_order_views(market=market, owner=1, tick=3)
        )
        assert third.pending_commands[0] is command
        pending = next(v for v in third.open_orders if v.root_order_id == ids["pending"])
        assert pending.awaiting_arrival
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 4)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        fourth = captured(owner=1, tick=4)
        final = {v.root_order_id: v for v in fourth.open_orders}
        assert ids["keep"] not in final and ids["replacement"] in final
        assert fourth.pending_commands == ()
        assert not final[ids["pending"]].awaiting_arrival
        assert final[ids["pending"]] is not pending
        assert pending.awaiting_arrival  # old immutable snapshot intact
        assert second_orders[ids["part"]] is final[ids["part"]]
        assert ids["keep"] not in cache.orders[7, 1]


def test_exact_root_price_and_owner_are_rechecked_even_with_retained_observation() -> None:
    market, actors = market_fixture()
    cache = ParticipantOrderViewCache(day=0)
    identity = actors[1].order_ids.next_root()
    controller, _ = prepare({7: market}, 0)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        market.add_orders(
            [
                Order(
                    order_id=identity,
                    agent_id=1,
                    asset_id=7,
                    day=0,
                    time=1,
                    order_type=1,
                    quantity=1,
                    price=Price(99),
                )
            ]
        )
        args = dict(agent_id=1, day=0, tick=0, order_cache=cache)
        before = ParticipantViewPublisher.capture(actors[1], {7: market}, **args)
        # Inject a different Decimal representation to exercise the exactness
        # guard; production submission records never change their original price.
        record = market._submitted_order_records[identity]
        record["price"] = Decimal("99.0000")
        after = ParticipantViewPublisher.capture(actors[1], {7: market}, **args)
        assert before.open_orders[0].price.compare_total(after.open_orders[0].price) != 0
        record["agent_id"] = 2
        with pytest.raises(AssertionError, match="foreign root"):
            ParticipantViewPublisher.capture(actors[1], {7: market}, **args)
        with pytest.raises(RuntimeError, match="another session"):
            ParticipantViewPublisher.capture(
                actors[1],
                {7: market},
                agent_id=1,
                day=0,
                tick=0,
                order_cache=ParticipantOrderViewCache(day=1),
            )


def test_standalone_pending_observations_remain_uncached() -> None:
    market, actors = market_fixture()
    order = Order(
        order_id=actors[1].order_ids.next_root(),
        agent_id=1,
        asset_id=7,
        day=0,
        time=2,
        order_type=1,
        quantity=3,
        price=Price(99),
    )
    market.add_orders([order])
    (before,) = market.own_open_orders(agent_id=1, current_time=0)
    order.quantity = 1
    (after,) = market.own_open_orders(agent_id=1, current_time=0)
    assert isinstance(after, OwnOrderObservation)
    assert before.quantity == 3 and after.quantity == 1
