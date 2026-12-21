"""Exercise detached gateway messages against the real per-market exchange."""

import pickle
from collections import defaultdict
from dataclasses import FrozenInstanceError
from decimal import Decimal
from types import MappingProxyType
from unittest.mock import Mock

import pytest

from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.exchange_events import CancelOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway import MarketGateway, OrderInstruction
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.market.market_data.participant_publisher import (
    CompletedReportCache,
    ParticipantViewPublisher,
)
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.price import Price
from marketsim.settlement.engine import SettlementEngine
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds
from marketsim.utils.tick_phases import TickController, TickPhase


class Participant:
    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.group = "test"
        self.position = {7: 3}
        self.futures_position = {8: 2}
        self.futures_value = {8: {"collateral": Price(200), "unsettled_pnl": Price(-2)}}
        self.cash = {"PLN": Price(1000 + agent_id)}
        self.base_currency = "PLN"
        self.order_ids = OwnedOrderIds(owner_id=agent_id)
        self.decision = Mock()
        self.record_valuation = Mock()
        self.portfolio = Mock(agent_id=agent_id)
        self.on_execution = Mock()

    def information_requirements(self):
        return ()

    def take_action(self, **kwargs):
        self.decision(**kwargs)


def market_fixture(asset_id=7):
    market = object.__new__(Security)
    market.asset_id = asset_id
    market.current_day = 0
    market.status = "active"
    market.is_tradable = True
    market.name = "Test"
    market.short_name = "TEST"
    market.instrument_class = "stock"
    market.currency = "PLN"
    market.reference_price = Price(100)
    market.market_type = "continuous"
    market.logger = Mock()
    actors = {i: Participant(i) for i in (1, 2)}
    market.agents = {i: RegisteredParticipant(agent_id=i, group="test") for i in actors}
    market.agent_groups = {"test"}
    market.orders_by_agent_type = {"test": defaultdict(int)}
    market.trade_stats = {}
    market.bid_ask_history = {}
    market.traded_prices = {0: dict.fromkeys(("open", "high", "low", "close"), Price(100))}
    market.traded_prices[0]["volume"] = 0
    market.last_traded_price = Price(100)
    market.submitted_orders = []
    market._submitted_order_records = {}
    market._executions = []
    market._order_arrivals = []
    market._exchange_command_results = []
    market._exchange_event_seq = market._arrival_seq = market._execution_seq = 0
    market._order_remainders = {}
    market._order_cancellations = {}
    market._order_audit_tick = 0
    market.matched_orders = []
    market.matched_orders_hashed = {}
    market.child_ids = MarketChildIds(asset_id)
    market.order_book = market._create_order_book()
    market.event_queue = EventQueue(rand_seed=123, asset_id=asset_id)
    market.record_market_execution = Mock()
    return market, actors


def gateway(agent_id=1, tick=0):
    return MarketGateway(agent_id=agent_id, day=0, tick=tick, asset_ids={7}, session_ticks=5)


def prepare(markets, tick):
    controller = TickController(day=0, tick=tick)
    with controller.phase(TickPhase.PREPARATION):
        for market in markets.values():
            market.prepare_tick(tick)
        views = MappingProxyType(
            {i: MarketViewPublisher.capture(m, day=0, tick=tick) for i, m in markets.items()}
        )
    return controller, views


def execute(controller, markets, actors):
    with controller.phase(TickPhase.SEAL):
        for market in markets.values():
            market.event_queue.seal_tick(controller.tick)
    batches = {}
    matched = {}
    for asset_id, market in markets.items():
        with controller.phase(TickPhase.EXECUTION, asset_id=asset_id):
            matched[asset_id] = market.step(controller.tick)
    with controller.phase(TickPhase.PUBLICATION):
        for asset_id, market in markets.items():
            if legs := matched[asset_id]:
                batches[asset_id] = market.publish_execution_batch(
                    matched_orders=legs, tick=controller.tick
                )
    settlement = SettlementEngine(day=controller.day, tick=controller.tick)
    for asset_id, market in markets.items():
        with controller.phase(TickPhase.SETTLEMENT, asset_id=asset_id):
            if asset_id in batches:
                batch = batches[asset_id]
                settlement.settle_batch(
                    batch=batch, portfolios={i: a.portfolio for i, a in actors.items()}
                )
                for leg in batch.legs:
                    actors[leg.agent_id].on_execution(execution=leg, terms=batch.terms)
    with controller.phase(TickPhase.VALUATION):
        pass


def test_gateway_buffers_detached_message_and_rejects_reuse():
    market, actors = market_fixture()
    markets = {7: market}
    agent = actors[1]
    controller, views = prepare(markets, 0)
    retained = []
    order_id = agent.order_ids.next_root()

    def decide(*, market_views, participant_view, gateway):
        assert market_views is views
        assert participant_view.agent_id == 1
        assert participant_view.open_orders == ()
        assert participant_view.cash_for("PLN") == Decimal(1001)
        assert participant_view.position_for(8).futures_quantity == 2
        receipt = gateway.submit_order(
            asset_id=7, order_id=order_id, order_type=1, quantity=10, price=Decimal("99.99")
        )
        assert receipt.status == "BUFFERED"
        assert receipt.instruction_id == order_id
        assert market._submitted_order_records == {}
        assert market.event_queue.own_pending_orders(agent_id=1, current_time=0) == ()
        assert not hasattr(gateway, "markets")
        retained.append(gateway)

    agent.decision.side_effect = decide
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1):
            MarketMessageRouter.dispatch(
                agent, markets, views, agent_id=1, day=0, tick=0, session_ticks=5
            )
            with pytest.raises(RuntimeError, match="closed"):
                retained[0].submit_order(
                    asset_id=7, order_id=order_id, order_type=1, quantity=1, price=Decimal(99)
                )
            pending = market.event_queue.own_pending_orders(agent_id=1, current_time=0)
            assert len(pending) == 1 and pending[0].order_id == order_id
            assert views[7].best_bid is None
    execute(controller, markets, actors)
    assert market.order_book.buy_unmatched.peek_order().order_id == order_id


@pytest.mark.parametrize(
    "changes",
    [
        {"quantity": 0},
        {"quantity": True},
        {"order_type": 0},
        {"price": Decimal("0.001")},
        {"price": Decimal("NaN")},
        {"price": Decimal("Infinity")},
        {"valid_until": -1},
        {"order_id": (3 << 40)},
    ],
)
def test_invalid_new_order_instruction_rejected(changes):
    fields = dict(
        agent_id=1,
        asset_id=7,
        day=0,
        time=0,
        order_id=(2 << 40),
        order_type=1,
        quantity=10,
        price=Decimal(100),
    )
    fields.update(changes)
    with pytest.raises(ValueError):
        OrderInstruction(**fields)


def test_message_and_private_snapshot_are_serializable_immutable_values():
    message = OrderInstruction(
        agent_id=1,
        asset_id=7,
        day=0,
        time=0,
        order_id=2 << 40,
        order_type=1,
        quantity=1,
        price=Price(99),
    )
    assert type(message.price) is Decimal
    assert pickle.loads(pickle.dumps(message)) == message
    with pytest.raises(FrozenInstanceError):
        message.quantity = 3
    market, actors = market_fixture()
    agent = actors[1]
    markets = {7: market}
    controller, _ = prepare(markets, 0)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        view = ParticipantViewPublisher.capture(agent, markets, agent_id=1, day=0, tick=0)
        assert pickle.loads(pickle.dumps(view)) == view
        with pytest.raises(FrozenInstanceError):
            view.positions[0].quantity = 0
        agent.cash["PLN"] = Price(5)
        agent.position[7] = 100
        assert view.cash_for("PLN") == Decimal(1001)
        assert view.position_for(7).quantity == 3


def test_owner_asset_day_tick_and_duplicate_checks():
    g = gateway()
    root = 2 << 40
    with pytest.raises(RuntimeError):
        g.submit_order(asset_id=7, order_id=root, order_type=1, quantity=10, price=Decimal(100))
    controller = TickController(day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        pass
    with controller.phase(TickPhase.DECISION):
        with controller.actor(2):
            with pytest.raises(RuntimeError):
                g.cancel_all(asset_id=7, request_id="wrong")
        with controller.actor(1):
            for kwargs in ({"asset_id": 8}, {"arrival_tick": 5}, {"arrival_tick": -1}):
                with pytest.raises(ValueError):
                    g.submit_order(
                        **(
                            dict(
                                asset_id=7,
                                order_id=root,
                                order_type=1,
                                quantity=10,
                                price=Decimal(100),
                            )
                            | kwargs
                        )
                    )
            with pytest.raises(ValueError):
                g.cancel_order(asset_id=7, root_order_id=3 << 40, request_id="foreign")
            with pytest.raises(ValueError):
                g.submit(
                    CancelOrder(
                        agent_id=1, asset_id=7, day=1, time=0, request_id="day", root_order_id=root
                    )
                )
            with pytest.raises(TypeError):
                g.submit(
                    Order(
                        agent_id=1,
                        asset_id=7,
                        day=0,
                        time=0,
                        order_id=root,
                        order_type=1,
                        quantity=10,
                        price=Price(100),
                    )
                )
            g.submit_order(asset_id=7, order_id=root, order_type=1, quantity=10, price=Decimal(100))
            with pytest.raises(ValueError, match="Duplicate"):
                g.submit_order(
                    asset_id=7, order_id=root, order_type=1, quantity=1, price=Decimal(100)
                )
            g.cancel_all(asset_id=7, request_id="old")
            with pytest.raises(ValueError, match="Duplicate"):
                g.cancel_all(asset_id=7, request_id="old")
            assert len(g._close()) == 2


def test_partial_fill_then_cancel_replace_private_reports():
    market, actors = market_fixture()
    markets = {7: market}
    buyer, seller = actors.values()
    buy_root = buyer.order_ids.next_root()
    sell_root = seller.order_ids.next_root()
    replacement = buyer.order_ids.next_root()
    controller, _ = prepare(markets, 0)
    with controller.phase(TickPhase.DECISION):
        for agent, root, side, quantity in ((buyer, buy_root, 1, 10), (seller, sell_root, -1, 4)):
            with controller.actor(agent.agent_id):
                g = gateway(agent.agent_id)
                g.submit_order(
                    asset_id=7,
                    order_id=root,
                    order_type=side,
                    quantity=quantity,
                    price=Decimal(100),
                )
                MarketMessageRouter.route(
                    markets, g._close(), agent_id=agent.agent_id, day=0, tick=0, session_ticks=5
                )
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 1)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1):
            own = ParticipantViewPublisher.capture(buyer, markets, agent_id=1, day=0, tick=1)
            assert len(own.executions) == 1
            assert own.executions[0].root_order_id == buy_root
            assert own.executions[0].quantity == 4
            assert not hasattr(own.executions[0], "sell_agent_id")
            assert len(own.open_orders) == 1
            assert own.open_orders[0].root_order_id == buy_root
            assert own.open_orders[0].quantity == 6
            assert own.open_orders[0].price == Decimal(100)
            with pytest.raises(RuntimeError):
                ParticipantViewPublisher.capture(seller, markets, agent_id=2, day=0, tick=1)
            g = gateway(tick=1)
            g.modify_order(
                asset_id=7,
                root_order_id=buy_root,
                replacement_order_id=replacement,
                request_id="replace",
                new_price=Decimal(99),
                new_total_quantity=9,
            )
            MarketMessageRouter.route(
                markets, g._close(), agent_id=1, day=0, tick=1, session_ticks=5
            )
        with controller.actor(2):
            other = ParticipantViewPublisher.capture(seller, markets, agent_id=2, day=0, tick=1)
            assert other.open_orders == ()
            assert other.executions[0].root_order_id == sell_root
            assert other.executions[0].order_type == -1
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 2)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1):
            own = ParticipantViewPublisher.capture(buyer, markets, agent_id=1, day=0, tick=2)
            assert own.executions == ()
            (ack,) = own.acknowledgements
            assert ack.status == "APPLIED" and ack.reason == "REPLACED"
            assert ack.replacement_order_id == replacement
            assert ack.replacement_quantity == 5
            assert own.open_orders[0].root_order_id == replacement
            g = gateway(tick=2)
            g.cancel_order(asset_id=7, root_order_id=replacement, request_id="cancel")
            MarketMessageRouter.route(
                markets, g._close(), agent_id=1, day=0, tick=2, session_ticks=5
            )
        with controller.actor(2):
            other = ParticipantViewPublisher.capture(seller, markets, agent_id=2, day=0, tick=2)
            assert other.acknowledgements == ()
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 3)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        own = ParticipantViewPublisher.capture(buyer, markets, agent_id=1, day=0, tick=3)
        assert own.open_orders == ()
        assert own.acknowledgements[0].reason == "CANCELLED"


def test_future_instruction_is_private_and_never_appears_in_public_snapshot():
    market, actors = market_fixture()
    markets = {7: market}
    buyer = actors[1]
    controller, _ = prepare(markets, 0)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        g = gateway()
        root = buyer.order_ids.next_root()
        g.submit_order(
            asset_id=7, order_id=root, order_type=1, quantity=4, price=Decimal(99), arrival_tick=2
        )
        MarketMessageRouter.route(markets, g._close(), agent_id=1, day=0, tick=0, session_ticks=5)
    execute(controller, markets, actors)
    controller, views = prepare(markets, 1)
    assert views[7].best_bid is None
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1):
            own = ParticipantViewPublisher.capture(buyer, markets, agent_id=1, day=0, tick=1)
            assert own.open_orders[0].awaiting_arrival
            assert own.open_orders[0].arrival_tick == 2
        with controller.actor(2):
            other = ParticipantViewPublisher.capture(actors[2], markets, agent_id=2, day=0, tick=1)
            assert other.open_orders == ()
    execute(controller, markets, actors)
    controller, views = prepare(markets, 2)
    assert views[7].best_bid is None
    with controller.phase(TickPhase.DECISION):
        pass
    execute(controller, markets, actors)
    assert market.order_book.buy_unmatched.peek_order().order_id == root


def test_failed_decision_does_not_forward_partially_buffered_instructions():
    market, actors = market_fixture()
    markets = {7: market}
    agent = actors[1]
    controller, views = prepare(markets, 0)
    held = []

    def fail(*, market_views, participant_view, gateway):
        gateway.submit_order(
            asset_id=7,
            order_id=agent.order_ids.next_root(),
            order_type=1,
            quantity=10,
            price=Decimal(100),
        )
        held.append(gateway)
        raise ValueError("strategy failure")

    agent.decision.side_effect = fail
    with pytest.raises(ValueError, match="strategy failure"):
        with controller.phase(TickPhase.DECISION), controller.actor(1):
            MarketMessageRouter.dispatch(
                agent, markets, views, agent_id=1, day=0, tick=0, session_ticks=5
            )
    assert market._submitted_order_records == {}
    assert not market.event_queue.scheduled_activities
    assert held[0]._close() == ()


def test_simulator_dispatches_agents_using_published_views():
    from marketsim.simulator.simulator import Simulator

    market, actors = market_fixture()
    agent = actors[1]
    sim = object.__new__(Simulator)
    sim.day = 0
    sim.current_time = 0
    sim.sim_time = 5
    sim.lob_plot_interval = 10
    sim.markets = {7: market}
    sim.agents = actors
    seen = []

    def decide(*, market_views, participant_view, gateway):
        seen.append((market_views[7], participant_view))
        assert market_views[7] is sim.market_views[7]
        if gateway.tick == 0:
            gateway.submit_order(
                asset_id=7,
                order_id=agent.order_ids.next_root(),
                order_type=1,
                quantity=1,
                price=Decimal(99),
            )

    agent.decision.side_effect = decide
    sim.step()
    sim.step()
    assert len(seen) == 2
    assert seen[0][0].best_bid is None
    assert seen[1][0].best_bid == Decimal(99)
    assert seen[1][1].open_orders[0].quantity == 1
    assert sim.current_time == 2


def test_future_command_is_private_and_duplicate_is_rejected_before_forwarding():
    market, actors = market_fixture()
    markets = {7: market}
    agent = actors[1]
    root = agent.order_ids.next_root()
    replacement = agent.order_ids.next_root()
    controller, _ = prepare(markets, 0)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        g = gateway()
        g.submit_order(asset_id=7, order_id=root, order_type=1, quantity=10, price=Decimal(99))
        g.modify_order(
            asset_id=7,
            root_order_id=root,
            replacement_order_id=replacement,
            request_id="later",
            new_price=Decimal(98),
            arrival_tick=2,
        )
        MarketMessageRouter.route(markets, g._close(), agent_id=1, day=0, tick=0, session_ticks=5)
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 1)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1):
            own = ParticipantViewPublisher.capture(agent, markets, agent_id=1, day=0, tick=1)
            (arrival,) = own.arrivals
            assert arrival.order_id == root and arrival.quantity == 10
            (pending,) = own.pending_commands
            assert pending.request_id == "later" and pending.arrival_tick == 2
            assert pending.replacement_order_id == replacement
            assert type(pending.new_price) is Decimal and pending.new_price == Decimal(98)
            with pytest.raises(RuntimeError):
                market.event_queue.own_pending_commands(agent_id=2, current_time=1)
            g = gateway(tick=1)
            new_root = agent.order_ids.next_root()
            g.submit_order(
                asset_id=7, order_id=new_root, order_type=1, quantity=1, price=Decimal(97)
            )
            g.cancel_all(asset_id=7, request_id="later", arrival_tick=2)
            with pytest.raises(ValueError, match="Duplicate pending"):
                MarketMessageRouter.route(
                    markets, g._close(), agent_id=1, day=0, tick=1, session_ticks=5
                )
            assert new_root not in market._submitted_order_records
            g = gateway(tick=1)
            g.submit_order(
                asset_id=7, order_id=replacement, order_type=1, quantity=1, price=Decimal(97)
            )
            with pytest.raises(ValueError, match="reserved"):
                MarketMessageRouter.route(
                    markets, g._close(), agent_id=1, day=0, tick=1, session_ticks=5
                )
        with controller.actor(2):
            other = ParticipantViewPublisher.capture(actors[2], markets, agent_id=2, day=0, tick=1)
            assert other.pending_commands == () and other.arrivals == ()
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 2)
    with controller.phase(TickPhase.DECISION):
        pass
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 3)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        own = ParticipantViewPublisher.capture(agent, markets, agent_id=1, day=0, tick=3)
        assert own.pending_commands == ()
        assert own.arrivals[0].order_id == replacement
        assert own.acknowledgements[0].status == "APPLIED"


def test_final_tick_reports_survive_session_reset():
    from marketsim.simulator.simulator import Simulator

    market, actors = market_fixture()
    agent = actors[1]
    sim = object.__new__(Simulator)
    sim.day = 0
    sim.current_time = 0
    sim.sim_time = 1
    sim.lob_plot_interval = 10
    sim.markets = {7: market}
    sim.agents = actors
    seen = []
    root = agent.order_ids.next_root()

    def decide(*, market_views, participant_view, gateway):
        seen.append(participant_view)
        if gateway.day == 0:
            gateway.submit_order(
                asset_id=7, order_id=root, order_type=1, quantity=10, price=Decimal(99)
            )

    agent.decision.side_effect = decide
    sim.step()
    assert seen[0].reports is None
    assert sim._gateway_final_reports[1].arrivals[0].order_id == root
    # Simulate the SoD clearing daily audit ledgers. The carried values are
    # serializable without the former market or its order objects.
    carried = pickle.loads(pickle.dumps(sim._gateway_final_reports))
    next_market, _ = market_fixture()
    next_market.current_day = 1
    sim.markets = {7: next_market}
    sim.day = 1
    sim.current_time = 0
    sim._gateway_final_reports = carried
    sim.step()
    assert seen[1].reports.day == 0 and seen[1].reports.tick == 0
    assert seen[1].arrivals[0].order_id == root
    assert seen[1].open_orders == ()
    assert sim._gateway_final_reports[1].day == 1
    assert sim._gateway_final_reports[1].arrivals == ()


def test_cancel_all_old_quotes_keeps_same_tick_new_quotes():
    market, actors = market_fixture()
    markets = {7: market}
    agent = actors[1]
    old_root = agent.order_ids.next_root()
    new_root = agent.order_ids.next_root()
    controller, _ = prepare(markets, 0)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        g = gateway()
        g.submit_order(asset_id=7, order_id=old_root, order_type=1, quantity=10, price=Decimal(99))
        MarketMessageRouter.route(markets, g._close(), agent_id=1, day=0, tick=0, session_ticks=5)
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 1)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        g = gateway(tick=1)
        g.submit_order(asset_id=7, order_id=new_root, order_type=1, quantity=10, price=Decimal(98))
        g.cancel_all(asset_id=7, request_id="withdraw-old-quotes", resting_before_tick=1)
        MarketMessageRouter.route(markets, g._close(), agent_id=1, day=0, tick=1, session_ticks=5)
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 2)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        own = ParticipantViewPublisher.capture(agent, markets, agent_id=1, day=0, tick=2)
        assert tuple(o.root_order_id for o in own.open_orders) == (new_root,)
        assert own.acknowledgements[0].cancelled_order_ids == (old_root,)


def test_multiple_markets_route_to_their_own_queues_and_enforce_registration():
    (first, actors), (second, _), (forbidden, _) = (
        market_fixture(asset_id) for asset_id in (7, 8, 9)
    )
    agent = actors[1]
    del forbidden.agents[1]
    markets = {7: first, 8: second, 9: forbidden}
    controller, views = prepare(markets, 0)
    roots = [agent.order_ids.next_root(), agent.order_ids.next_root()]

    def decide(*, market_views, participant_view, gateway):
        assert set(market_views) == {7, 8, 9}
        assert gateway.asset_ids == frozenset({7, 8})
        with pytest.raises(ValueError, match="not authorized"):
            gateway.submit_order(
                asset_id=9,
                order_id=agent.order_ids.next_root(),
                order_type=1,
                quantity=1,
                price=Decimal(99),
            )
        for asset_id, root in zip((7, 8), roots, strict=True):
            gateway.submit_order(
                asset_id=asset_id,
                order_id=root,
                order_type=1,
                quantity=1,
                price=Decimal(99),
            )

    agent.decision.side_effect = decide
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        MarketMessageRouter.dispatch(
            agent,
            markets,
            views,
            agent_id=1,
            day=0,
            tick=0,
            session_ticks=5,
        )
        for market, root in zip((first, second), roots, strict=True):
            (pending,) = market.event_queue.own_pending_orders(agent_id=1, current_time=0)
            assert pending.order_id == root
    execute(controller, markets, actors)
    assert first.order_book.buy_unmatched.peek_order().order_id == roots[0]
    assert second.order_book.buy_unmatched.peek_order().order_id == roots[1]
    assert forbidden.order_book.buy_unmatched.peek_order() is None


def test_completed_report_cache_and_resting_index_preserve_owner_scope(monkeypatch) -> None:
    market, actors = market_fixture()
    markets = {7: market}
    controller, _ = prepare(markets, 0)
    with controller.phase(TickPhase.DECISION):
        for identity, side, quantity in ((1, 1, 10), (2, -1, 4)):
            with controller.actor(identity):
                g = gateway(identity)
                g.submit_order(
                    asset_id=7,
                    order_id=actors[identity].order_ids.next_root(),
                    order_type=side,
                    quantity=quantity,
                    price=Decimal(100),
                )
                MarketMessageRouter.route(
                    markets, g._close(), agent_id=identity, day=0, tick=0, session_ticks=5
                )
    execute(controller, markets, actors)
    controller, _ = prepare(markets, 1)
    cache = CompletedReportCache()
    with controller.phase(TickPhase.DECISION):
        direct = {}
        for identity in actors:
            with controller.actor(identity):
                direct[identity] = ParticipantViewPublisher.capture(
                    actors[identity], markets, agent_id=identity, day=0, tick=1
                )
        build = Mock(wraps=ParticipantViewPublisher._market_reports)
        monkeypatch.setattr(ParticipantViewPublisher, "_market_reports", build)
        resting_cache = market._resting_observation_cache
        for identity in actors:
            with controller.actor(identity):
                cached = ParticipantViewPublisher.capture(
                    actors[identity], markets, agent_id=identity, day=0, tick=1, report_cache=cache
                )
                assert repr(cached) == repr(direct[identity])
                assert market._resting_observation_cache is resting_cache
                with pytest.raises(RuntimeError):
                    cache.for_market(market=market, day=0, tick=0, agent_id=3 - identity)
        build.assert_called_once()
        with controller.actor(1):
            # Resting cache cannot hide a new, owner-specific pending instruction.
            g = gateway(1, tick=1)
            g.submit_order(
                asset_id=7,
                order_id=actors[1].order_ids.next_root(),
                order_type=1,
                quantity=2,
                price=Decimal(98),
                arrival_tick=2,
            )
            MarketMessageRouter.route(
                markets, g._close(), agent_id=1, day=0, tick=1, session_ticks=5
            )
            assert len(market.own_open_orders(agent_id=1, current_time=1)) == 2
        with controller.actor(2):
            assert market.own_open_orders(agent_id=2, current_time=1) == ()
