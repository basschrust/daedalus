"""Completed reports stay private, exact and confined to their settled tick."""

from dataclasses import FrozenInstanceError
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.market.fourheap.exchange_events import CancelOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.market_data.observation_service import ObservationService
from marketsim.market.market_data.participant_publisher import (
    CompletedReportCache,
    ParticipantReportBatch,
    ParticipantViewPublisher,
)
from marketsim.market.market_data.participant_view import ParticipantReports
from marketsim.market.price import Price
from marketsim.simulator.decision_private_transport import PrivateObservationTransport
from marketsim.utils.tick_phases import TickController, TickPhase
from tests.market.market_data.test_market_gateway import (
    Participant,
    execute,
    market_fixture,
    prepare,
)


def test_batch_matches_real_order_execution_and_command_reports(monkeypatch):
    first, actors = market_fixture(7)
    second, _ = market_fixture(3)
    markets = {7: first, 3: second}  # Opposite of the canonical market order.
    actors[3] = Participant(3)  # No market membership or completed activity.
    roots = {}

    for tick in range(3):
        controller, views = prepare(markets, tick)
        service = ObservationService(day=0, tick=tick)
        with controller.phase(TickPhase.DECISION):
            service.prepare_completed_reports(markets)
            if tick:
                with pytest.raises(RuntimeError, match="already published"):
                    service.prepare_completed_reports(markets)
            for identity, actor in actors.items():
                with controller.actor(identity):
                    expected = ParticipantViewPublisher.capture(
                        actor, markets, agent_id=identity, day=0, tick=tick
                    )
                    # After publication, a participant lookup cannot revisit
                    # the market report scanner (even for an empty report).
                    with monkeypatch.context() as patch:
                        patch.setattr(
                            ParticipantViewPublisher,
                            "completed_reports",
                            Mock(side_effect=AssertionError),
                        )
                        actual = service.capture_participant(
                            actor, markets, views, agent_id=identity, asset_ids=frozenset()
                        )
                    assert PrivateObservationTransport._exact_equal(actual, expected)
                    if tick == 0:
                        assert actual.reports is None
                    elif identity == 3:
                        assert actual.reports == ParticipantReports(
                            identity, 0, tick - 1, (), (), ()
                        )
                    elif tick == 1:
                        assert tuple(row.asset_id for row in actual.reports.arrivals) == (3, 7)
                        assert tuple(row.asset_id for row in actual.reports.executions) == (3, 7)
                    elif identity == 1:
                        assert tuple(row.asset_id for row in actual.reports.acknowledgements) == (
                            3,
                            7,
                        )
                    if tick:
                        with pytest.raises(FrozenInstanceError):
                            actual.reports.tick = 99
            if tick == 0:
                for identity, side, quantity in ((1, 1, 10), (2, -1, 4)):
                    with controller.actor(identity):
                        for market in markets.values():
                            root = actors[identity].order_ids.next_root()
                            roots[market.asset_id, identity] = root
                            market.add_orders(
                                [
                                    Order(
                                        order_id=root,
                                        agent_id=identity,
                                        asset_id=market.asset_id,
                                        day=0,
                                        time=tick,
                                        order_type=side,
                                        quantity=quantity,
                                        price=Price(Decimal("100.00")),
                                    )
                                ]
                            )
            elif tick == 1:
                with controller.actor(1):
                    for market in markets.values():
                        market.submit_command(
                            CancelOrder(
                                agent_id=1,
                                asset_id=market.asset_id,
                                day=0,
                                time=tick,
                                request_id=f"cancel-{market.asset_id}",
                                root_order_id=roots[market.asset_id, 1],
                            )
                        )
        if tick < 2:
            execute(controller, markets, actors)


def test_batch_scans_each_eligible_market_once_and_rejects_foreign_or_stale_access(monkeypatch):
    # Synthetic completed ledgers also cover stale ownership and closed,
    # nontradable, other-session and empty venues without touching live state.
    def venue(asset_id, *, day=0, status="active", tradable=True, owners=(1, 2)):
        return SimpleNamespace(
            asset_id=asset_id,
            current_day=day,
            status=status,
            is_tradable=tradable,
            agents=dict.fromkeys(owners),
            _order_arrivals=[(0, 1, 10), (0, 2, 11), (0, 3, 12), (1, 4, 13)],
            _submitted_order_records={
                i: {
                    "agent_id": owner,
                    "price": Decimal("1.2300"),
                    "quantity": 1,
                    "order_type": 1,
                }
                for i, owner in ((10, 1), (11, 2), (12, 4), (13, 1))
            },
            _executions=[],
            _exchange_command_results=[],
        )

    markets = {
        m.asset_id: m
        for m in (
            venue(7),
            venue(3, owners=(1,)),
            venue(8, status="expired"),
            venue(9, tradable=False),
            venue(10, day=1),
            venue(11, owners=()),
        )
    }
    controller = TickController(day=0, tick=1)
    with pytest.raises(RuntimeError):
        ParticipantReportBatch.publish(markets, day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        with pytest.raises(RuntimeError):
            ParticipantReportBatch.publish(markets, day=0, tick=0)
    with controller.phase(TickPhase.DECISION):
        cache = CompletedReportCache()
        expected = {}
        for owner in (1, 2, 3, 4):
            with controller.actor(owner):
                expected[owner] = ParticipantViewPublisher.completed_reports(
                    markets, agent_id=owner, day=0, tick=0, cache=cache
                )
        scan = Mock(wraps=ParticipantViewPublisher._market_reports)
        monkeypatch.setattr(ParticipantViewPublisher, "_market_reports", scan)
        with pytest.raises(RuntimeError, match="clock"):
            ParticipantReportBatch.publish(markets, day=0, tick=1)
        batch = ParticipantReportBatch.publish(markets, day=0, tick=0)
        assert [call.args[0].asset_id for call in scan.call_args_list] == [3, 7]
        with pytest.raises(RuntimeError):
            batch.for_owner(agent_id=1, day=0, tick=0)
        for owner in (1, 2, 3, 4):
            with controller.actor(owner):
                actual = batch.for_owner(agent_id=owner, day=0, tick=0)
                assert PrivateObservationTransport._exact_equal(actual, expected[owner])
                assert all(row.tick == 0 for row in actual.arrivals)
                with pytest.raises(RuntimeError, match="coordinator"):
                    ParticipantReportBatch.publish(markets, day=0, tick=0)
                with pytest.raises(RuntimeError):
                    batch.for_owner(agent_id=owner + 1, day=0, tick=0)
                with pytest.raises(RuntimeError):
                    batch.for_owner(agent_id=owner, day=1, tick=0)
        assert scan.call_count == 2

    assert tuple(row.asset_id for row in expected[1].arrivals) == (3, 7)
    assert tuple(row.asset_id for row in expected[2].arrivals) == (7,)
    assert expected[3].arrivals == expected[4].arrivals == ()

    later = TickController(day=0, tick=2)
    with later.phase(TickPhase.PREPARATION):
        pass
    with later.phase(TickPhase.DECISION), later.actor(1):
        with pytest.raises(RuntimeError, match="another completed tick"):
            batch.for_owner(agent_id=1, day=0, tick=1)


def test_opening_and_final_reports_keep_existing_contract():
    # A final tick can be the very first tick of a one-tick session.
    controller = TickController(day=0, tick=0)
    service = ObservationService(day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        pass
    with controller.phase(TickPhase.DECISION):
        service.prepare_completed_reports({})
        with pytest.raises(RuntimeError):
            service.final_reports({}, agent_ids=(2, 1))
        with controller.actor(1):
            with pytest.raises(RuntimeError):
                service.prepare_completed_reports({})
    with controller.phase(TickPhase.SEAL):
        pass
    with controller.phase(TickPhase.PUBLICATION):
        pass
    with controller.phase(TickPhase.VALUATION):
        final = service.final_reports({}, agent_ids=(2, 1))
        assert tuple(final) == (2, 1)
        assert final[1] == ParticipantReports(1, 0, 0, (), (), ())
    # On a new day the previous session's report is not reconstructed from
    # the reset market ledgers; it retains its previous session and tick.
    controller = TickController(day=1, tick=0)
    service = ObservationService(day=1, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        pass
    with controller.phase(TickPhase.DECISION):
        service.prepare_completed_reports({})
        with controller.actor(1):
            actor = Participant(1)
            view = service.capture_participant(
                actor, {}, {}, agent_id=1, asset_ids=frozenset(), previous_session_reports=final[1]
            )
            assert view.reports is final[1]
            with pytest.raises(RuntimeError, match="Carried reports"):
                service.capture_participant(
                    actor,
                    {},
                    {},
                    agent_id=1,
                    asset_ids=frozenset(),
                    previous_session_reports=final[2],
                )
