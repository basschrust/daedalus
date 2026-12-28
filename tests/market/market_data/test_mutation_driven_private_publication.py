"""Private order batch: independently compare the legacy observer at every barrier."""

from decimal import Decimal
from unittest.mock import Mock

import pytest

from marketsim.market.fourheap.exchange_events import ModifyOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.market_data.participant_publisher import (
    ParticipantOrderViewCache,
    ParticipantViewPublisher,
)
from marketsim.market.price import Price
from marketsim.simulator.decision_private_transport import PrivateObservationTransport
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickPhase
from tests.market.market_data.test_market_gateway import execute, market_fixture, prepare


def test_sparse_publication_matches_owner_reads_across_mutations(monkeypatch) -> None:
    market, actors = market_fixture()
    other, _ = market_fixture(asset_id=3)
    markets = {7: market, 3: other}  # intentionally noncanonical insertion order
    cache = ParticipantOrderViewCache(day=0)
    timings = PhaseTimings()
    ids = {}

    def add(venue, *, name, owner=1, side=1, price=95, quantity=3, arrival=0, validity=None):
        identity = actors[owner].order_ids.next_root()
        ids[name] = identity
        venue.add_orders(
            [
                Order(
                    order_id=identity,
                    agent_id=owner,
                    asset_id=venue.asset_id,
                    day=0,
                    time=arrival,
                    order_type=side,
                    price=Price(price),
                    quantity=quantity,
                    valid_until=validity,
                )
            ]
        )

    snapshots = {}
    for tick in range(6):
        controller, _ = prepare(markets, tick)
        with controller.phase(TickPhase.DECISION):
            batch = cache.publish(markets, tick=tick, timings=timings)
            with pytest.raises(RuntimeError, match="once per advancing tick"):
                cache.publish(markets, tick=tick, timings=timings)
            for owner in actors:
                with controller.actor(owner):
                    expected = ParticipantViewPublisher.capture(
                        actors[owner], markets, agent_id=owner, day=0, tick=tick
                    )
                    # No owner/market lookups are needed when consuming the batch.
                    with monkeypatch.context() as patch:
                        for venue in markets.values():
                            patch.setattr(
                                venue, "own_open_orders", Mock(side_effect=AssertionError)
                            )
                            patch.setattr(
                                venue.event_queue,
                                "own_pending_commands",
                                Mock(side_effect=AssertionError),
                            )
                        actual = ParticipantViewPublisher.capture(
                            actors[owner],
                            markets,
                            agent_id=owner,
                            day=0,
                            tick=tick,
                            order_batch=batch,
                        )
                    assert PrivateObservationTransport._exact_equal(actual, expected)
                    snapshots[tick, owner] = actual
                    with pytest.raises(RuntimeError):
                        batch.for_owner(agent_id=3 - owner, day=0, tick=tick)
                    with pytest.raises(RuntimeError, match="coordinator"):
                        market.private_observation_partitions(tick=tick)
                    with pytest.raises(RuntimeError, match="coordinator"):
                        market.event_queue.pending_observation_partitions(tick=tick)
                    if market.order_book is not None:
                        with pytest.raises(RuntimeError, match="coordinator"):
                            market._resting_index(day=0).owner_partitions(tick=tick)
            if tick == 0:
                with controller.actor(1):
                    add(market, name="steady")
                    add(other, name="other", price=90)
                    add(market, name="partial", price=100, quantity=10)
                    add(market, name="pending", arrival=4, price=85)
                    ids["replacement"] = actors[1].order_ids.next_root()
                    market.submit_command(
                        ModifyOrder(
                            agent_id=1,
                            asset_id=7,
                            day=0,
                            time=4,
                            request_id="later",
                            root_order_id=ids["steady"],
                            replacement_order_id=ids["replacement"],
                            new_price=Price(94),
                            new_total_quantity=4,
                        )
                    )
                    assert batch.for_owner(agent_id=1, day=0, tick=0) == ((), ())
                with controller.actor(2):
                    add(market, name="expiring", owner=2, side=-1, price=130, validity=2)
            elif tick == 2:
                with controller.actor(2):
                    add(market, name="fill", owner=2, side=-1, price=100, quantity=4, arrival=2)
            execute_after = tick < 5
        if execute_after:
            execute(controller, markets, actors)

    first, unchanged, changed = (snapshots[t, 1] for t in (1, 2, 3))
    assert tuple(row.asset_id for row in first.open_orders) == (3, 7, 7, 7)
    assert unchanged.open_orders is first.open_orders
    assert unchanged.pending_commands is first.pending_commands
    assert changed.open_orders is not unchanged.open_orders
    assert changed.pending_commands is first.pending_commands
    assert [row.quantity for row in changed.open_orders if row.root_order_id == ids["partial"]] == [
        6
    ]
    assert [row.quantity for row in first.open_orders if row.root_order_id == ids["partial"]] == [
        10
    ]
    assert snapshots[3, 2].open_orders == ()
    assert (7, 2) not in cache.orders
    assert snapshots[5, 1].pending_commands == ()
    assert (7, 1) not in cache.commands
    final = {row.root_order_id: row for row in snapshots[5, 1].open_orders}
    assert ids["steady"] not in final and ids["replacement"] in final
    assert not final[ids["pending"]].awaiting_arrival


def test_root_audit_guards_and_session_clock_remain_exact() -> None:
    market, actors = market_fixture()
    cache = ParticipantOrderViewCache(day=0)
    timings = PhaseTimings()
    with pytest.raises(RuntimeError, match="coordinator"):
        cache.publish({7: market}, tick=0, timings=timings)
    order_id = actors[1].order_ids.next_root()
    controller, _ = prepare({7: market}, 0)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        market.add_orders(
            [
                Order(
                    order_id=order_id,
                    agent_id=1,
                    asset_id=7,
                    day=0,
                    time=0,
                    order_type=1,
                    price=Price(99),
                    quantity=1,
                )
            ]
        )
    execute(controller, {7: market}, actors)

    controller, _ = prepare({7: market}, 1)
    with controller.phase(TickPhase.DECISION):
        batch = cache.publish({7: market}, tick=1, timings=timings)
        with controller.actor(1):
            before, _ = batch.for_owner(agent_id=1, day=0, tick=1)
    execute(controller, {7: market}, actors)

    market._submitted_order_records[order_id]["price"] = Decimal("99.0000")
    controller, _ = prepare({7: market}, 2)
    with controller.phase(TickPhase.DECISION):
        next_batch = cache.publish({7: market}, tick=2, timings=timings)
        with controller.actor(1):
            after, _ = next_batch.for_owner(agent_id=1, day=0, tick=2)
            assert before[0].price.compare_total(after[0].price) != 0
            with pytest.raises(RuntimeError, match="another decision clock"):
                batch.for_owner(agent_id=1, day=0, tick=2)
    execute(controller, {7: market}, actors)

    market._submitted_order_records[order_id]["agent_id"] = 2
    controller, _ = prepare({7: market}, 3)
    with controller.phase(TickPhase.DECISION):
        with pytest.raises(AssertionError, match="foreign root"):
            cache.publish({7: market}, tick=3, timings=timings)


def test_removing_market_or_registration_evicts_previous_partitions() -> None:
    market, actors = market_fixture()
    other, _ = market_fixture(asset_id=3)
    markets = {7: market, 3: other}
    cache = ParticipantOrderViewCache(day=0)
    timings = PhaseTimings()
    controller, _ = prepare(markets, 0)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        for venue in markets.values():
            venue.add_orders(
                [
                    Order(
                        order_id=actors[1].order_ids.next_root(),
                        agent_id=1,
                        asset_id=venue.asset_id,
                        day=0,
                        time=0,
                        order_type=1,
                        price=Price(99),
                        quantity=1,
                    )
                ]
            )
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 1)
    with controller.phase(TickPhase.DECISION):
        batch = cache.publish(markets, tick=1, timings=timings)
        with controller.actor(1):
            assert len(batch.for_owner(agent_id=1, day=0, tick=1)[0]) == 2
    execute(controller, markets, actors)

    controller, _ = prepare(markets, 2)
    market.agents.pop(1)
    other.status = "expired"
    with controller.phase(TickPhase.DECISION):
        batch = cache.publish(markets, tick=2, timings=timings)
        with controller.actor(1):
            assert batch.for_owner(agent_id=1, day=0, tick=2) == ((), ())
        assert not cache.orders and not cache._order_images and not cache._owner_orders
