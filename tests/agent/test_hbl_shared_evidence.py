"""One immutable public HBL calculation per eligible history and policy."""

import pickle
from dataclasses import FrozenInstanceError, replace
from struct import pack
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.agent.helpers.hbl_belief import HistoricalBelief
from marketsim.agent.helpers.hbl_optimizer import HBLPriceOptimizer
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.market_data import shared_observations
from marketsim.market.market_data.hbl_evidence_publisher import HBLEvidencePublisher
from marketsim.market.market_data.observation_requirements import (
    ObservationChannel,
    ObservationRequest,
)
from marketsim.market.market_data.order_flow_publisher import OrderFlowPublisher
from marketsim.market.market_data.shared_observations import SharedObservations
from marketsim.market.price import Price
from marketsim.simulator.decision_private_transport import PrivateObservationTransport
from marketsim.simulator.decision_request_codec import DecisionRequestCodec
from marketsim.utils.tick_phases import TickPhase
from tests.agent.test_hbl_belief_optimization import make_flow
from tests.agent.test_hbl_gateway import prepare, scenario
from tests.simulator.test_decision_private_transport import participant


@pytest.mark.parametrize("grace", [None, 0, -1, True, float("nan"), float("inf")])
def test_evidence_request_requires_positive_finite_grace(grace):
    with pytest.raises(ValueError):
        ObservationRequest(ObservationChannel.HBL_EVIDENCE, lookback=2, grace_period=grace)
    with pytest.raises(ValueError):
        ObservationRequest(ObservationChannel.HBL_EVIDENCE, lookback=0, grace_period=2.5)


def test_raw_order_flow_does_not_accept_hbl_policy():
    with pytest.raises(ValueError):
        ObservationRequest(ObservationChannel.ORDER_FLOW, lookback=2, grace_period=2.5)


def test_shared_evidence_is_scoped_to_exact_window_policy_and_tick(monkeypatch):
    builder = Mock(wraps=HistoricalBelief)
    monkeypatch.setattr(shared_observations, "HistoricalBelief", builder)
    flow = make_flow(2)
    cache = SharedObservations(day=flow.day, tick=flow.tick)
    first = cache.hbl_evidence(flow, lookback=10, grace_period=2.5)
    assert first is not None
    assert cache.hbl_evidence(flow, lookback=10, grace_period=2.5) is first
    assert builder.call_count == 1
    assert cache.hbl_evidence(flow, lookback=10, grace_period=7.5) is not first
    assert cache.hbl_evidence(flow, lookback=11, grace_period=2.5) is not first
    assert cache.hbl_evidence(replace(flow, asset_id=8), lookback=10, grace_period=2.5) is not first
    assert builder.call_count == 4
    # No calculation for insufficient history, including repeated subscriptions.
    insufficient = cache.hbl_evidence(flow, lookback=100, grace_period=2.5)
    assert insufficient.belief is None
    assert cache.hbl_evidence(flow, lookback=100, grace_period=2.5) is insufficient
    unusable = cache.hbl_evidence(flow, lookback=10, grace_period=1.5, book_eligible=False)
    assert unusable.belief is None
    assert cache.hbl_evidence(flow, lookback=10, grace_period=1.5, book_eligible=False) is unusable
    one_side = replace(
        flow, asset_id=9, orders=tuple(o for o in flow.orders if o.order_type == BUY)
    )
    assert cache.hbl_evidence(one_side, lookback=10, grace_period=2.5).belief is None
    assert builder.call_count == 4
    with pytest.raises(RuntimeError, match="Conflicting"):
        cache.hbl_evidence(replace(flow), lookback=10, grace_period=2.5)
    with pytest.raises(RuntimeError, match="Conflicting"):
        cache.hbl_evidence(flow, lookback=10, grace_period=2.5, book_eligible=False)
    for later_flow in (replace(flow, tick=flow.tick + 1), replace(flow, day=flow.day + 1)):
        with pytest.raises(RuntimeError, match="another decision tick"):
            cache.hbl_evidence(later_flow, lookback=10, grace_period=2.5)
        fresh = SharedObservations(day=later_flow.day, tick=later_flow.tick)
        assert fresh.hbl_evidence(later_flow, lookback=10, grace_period=2.5) is not first
    for kwargs in ({"lookback": 11, "grace_period": 2.5}, {"lookback": 10, "grace_period": 7.5}):
        with pytest.raises(ValueError, match="disagrees"):
            first.require_flow(flow, **kwargs)
        with pytest.raises(ValueError, match="disagrees"):
            first.require_policy(day=flow.day, tick=flow.tick, **kwargs)
    for changed in (
        replace(flow, tick=21),
        replace(flow, day=1),
        replace(flow, start_tick=1),
        replace(flow, asset_id=8),
        replace(flow, execution_count=26),
    ):
        with pytest.raises(ValueError, match="disagrees"):
            first.require_flow(changed, lookback=10, grace_period=2.5)
    with pytest.raises(FrozenInstanceError):
        first.tick = 21
    with pytest.raises(FrozenInstanceError):
        first.belief.buy = None
    with pytest.raises(FrozenInstanceError):
        first.belief.for_side(BUY).success.prefix = ()


def test_publisher_reuses_across_owners_but_checks_subscription(monkeypatch):
    agent, market = scenario(monkeypatch)
    peer = SimpleNamespace(agent_id=1, markets=agent.markets)
    cache = SharedObservations(day=0, tick=1)
    controller, views = prepare(market, 1)
    builder = Mock(wraps=HistoricalBelief)
    monkeypatch.setattr(shared_observations, "HistoricalBelief", builder)

    def capture(actor, assets=frozenset({7}), grace=2.5):
        return HBLEvidencePublisher.capture(
            actor,
            {7: market},
            views,
            asset_ids=assets,
            day=0,
            tick=1,
            lookback=1,
            grace_period=grace,
            shared=cache,
        )

    with controller.phase(TickPhase.DECISION):
        with controller.actor(agent.agent_id):
            flow = OrderFlowPublisher.capture(market, day=0, tick=1, lookback=1)
            (first,) = capture(agent)
            first.require_flow(flow, lookback=1, grace_period=2.5)
            with pytest.raises(RuntimeError):
                capture(peer)
        with controller.actor(peer.agent_id):
            (second,) = capture(peer)
            assert second is first
            assert capture(peer, frozenset()) == ()
            (different,) = capture(peer, grace=1.5)
            assert different is not first
    assert builder.call_count == 2


@pytest.mark.parametrize("side", [BUY, SELL])
def test_shared_optimizer_matches_local_exactly_for_private_valuations(side, monkeypatch):
    optimizer = HBLPriceOptimizer(
        buy_upper_mid_shade=0.99,
        buy_half_shade=0.5,
        sell_upper_mid_shade=0.99,
        sell_half_shade=0.5,
    )
    cases = []
    for seed in range(12):
        flow = make_flow(seed, count=150)
        grace = (0.1, 2.5, 3.7, 100.0)[seed % 4]
        shared = SharedObservations(day=flow.day, tick=flow.tick).hbl_evidence(
            flow, lookback=25, grace_period=grace
        )
        assert shared is not None
        for bid, ask in [(99.5, 99.8), (99.98, 100.02), (100.2, 100.5), (100.0, 100.0)]:
            for private_value in (-0.3, 0.1, 1.5):
                args = dict(
                    side=side,
                    flow=flow,
                    estimate=Price(100),
                    private_value=private_value,
                    best_buy=bid,
                    best_ask=ask,
                    grace_period=grace,
                )
                cases.append((args, optimizer.optimize(**args), shared))
    # A shared query must never rebuild the order history.
    builder = Mock(side_effect=AssertionError("Unexpected local belief rebuild"))
    monkeypatch.setattr("marketsim.agent.helpers.hbl_optimizer.HistoricalBelief", builder)
    for args, reference, shared in cases:
        for actual in (
            optimizer.optimize(**args, belief=shared.belief),
            optimizer.optimize(**(args | {"flow": shared})),
        ):
            assert type(actual) is type(reference)
            if actual is not None:
                assert type(actual[0]) is type(reference[0])
                assert pack("!d", float(actual[0])) == pack("!d", float(reference[0]))
                assert pack("!d", actual[1]) == pack("!d", reference[1])
    builder.assert_not_called()


def test_wire_roundtrip_memoizes_only_shared_value_and_clears_old_evidence():
    flow = make_flow(2)
    shared = SharedObservations(day=flow.day, tick=flow.tick).hbl_evidence(
        flow, lookback=25, grace_period=2.5
    )
    assert shared is not None
    encoders = {owner: PrivateObservationTransport(agent_id=owner) for owner in (3, 5)}
    decoders = {owner: PrivateObservationTransport(agent_id=owner) for owner in (3, 5)}
    views = tuple(
        replace(
            participant(owner=owner, day=flow.day, tick=flow.tick),
            order_flow=(flow,),
            hbl_evidence=(shared,),
        )
        for owner in encoders
    )
    # Begin the fixture at tick zero: the private protocol requires an initial full frame.
    initial = tuple(replace(view, tick=0, order_flow=(), hbl_evidence=()) for view in views)
    for view in initial:
        frame = encoders[view.agent_id].encode(view=view, day=0, tick=0)
        assert decoders[view.agent_id].decode(frame=frame, day=0, tick=0) == view
    # Use a valid consecutive frame with an actual historical event at tick 0.
    flow = replace(
        flow,
        tick=1,
        orders=tuple(replace(order, tick=0, fills=(), cancellations=()) for order in flow.orders),
    )
    shared = SharedObservations(day=0, tick=1).hbl_evidence(flow, lookback=25, grace_period=2.5)
    views = tuple(
        replace(view, tick=1, order_flow=(flow,), hbl_evidence=(shared,)) for view in views
    )
    frames = tuple(encoders[view.agent_id].encode(view=view, day=0, tick=1) for view in views)
    decoded_frames = pickle.loads(DecisionRequestCodec.encode(request=frames))
    actual = tuple(
        decoders[view.agent_id].decode(frame=frame, day=0, tick=1)
        for view, frame in zip(views, decoded_frames, strict=True)
    )
    for before, after in zip(views, actual, strict=True):
        assert PrivateObservationTransport._exact_equal(before, after)
    assert actual[0].hbl_evidence[0] is actual[1].hbl_evidence[0]
    assert actual[0].agent_id != actual[1].agent_id
    for view in views:
        empty = replace(view, tick=2, hbl_evidence=(), order_flow=())
        frame = encoders[view.agent_id].encode(view=empty, day=0, tick=2)
        assert decoders[view.agent_id].decode(frame=frame, day=0, tick=2) == empty
