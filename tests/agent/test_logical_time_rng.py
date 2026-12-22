"""Logical event addresses are independent of prior draws and worker scheduling."""

import pickle
import random
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from marketsim.agent.helpers.rng import (
    choice,
    current_logical_time,
    logical_tick,
    normal,
    poisson,
    random_value,
)
from marketsim.utils.seed import LogicalTimeStreams, derive_seed, logical_event_index, philox_rng
from tests.standalone_actions import StandaloneActions


def owner(agent_id=17, seed=67):
    owner_seed = derive_seed(seed, "agent", agent_id)
    return SimpleNamespace(rng=philox_rng(owner_seed), rng_streams=LogicalTimeStreams(owner_seed))


def bundle(agent, asset_id=4):
    return (
        random_value(agent, purpose="activity", asset_id=asset_id),
        choice(agent, [1, -1], purpose="order_side", asset_id=asset_id),
        int(poisson(agent, 7.0, purpose="order_quantity", asset_id=asset_id)),
        float(normal(agent, 0.0, 0.5, purpose="price_offset", asset_id=asset_id)),
    )


def at(agent, day, tick, asset_id=4):
    with logical_tick(day=day, tick=tick):
        return bundle(agent, asset_id)


def test_skipped_ticks_and_extra_draws_cannot_shift_same_purpose():
    base, modified = owner(), owner()
    expected = {(day, tick): at(base, day, tick) for day in range(3) for tick in range(30)}
    for day in range(3):
        for tick in range(30):
            if tick % 3 == 0:
                continue
            with logical_tick(day=day, tick=tick):
                # Variable-length rejection sampling and separate slots do not
                # move any other event, even within the same purpose.
                poisson(modified, 1000, purpose="order_quantity", asset_id=4, slot="extra")
                normal(modified, 0, 1, size=1000, purpose="price_offset", asset_id=9)
                assert bundle(modified) == expected[day, tick]
                assert bundle(modified) == expected[day, tick]
    assert modified.rng_streams.snapshot() == base.rng_streams.snapshot()


def test_random_access_creation_and_processing_order():
    actor = owner()
    events = [(day, tick, asset) for day in range(2) for tick in range(10) for asset in (0, 4)]
    forward = {event: at(actor, *event) for event in events}
    reverse = {event: at(actor, *event) for event in reversed(events)}
    assert forward == reverse
    assert actor.rng_streams.snapshot()[1] == ()


def test_same_tick_on_different_days_uses_distinct_counter_ranges():
    streams = owner().rng_streams
    a = streams.at("activity", 0, day=0, tick=1)
    b = streams.at("activity", 0, day=1, tick=1)
    assert tuple(a.bit_generator.state["state"]["key"]) == tuple(
        b.bit_generator.state["state"]["key"]
    )
    assert logical_event_index(0, 1) != logical_event_index(1, 1)
    assert tuple(a.bit_generator.state["state"]["counter"]) == (0, 0, 1, 0)
    assert tuple(b.bit_generator.state["state"]["counter"]) == (0, 0, 1, 1)
    assert not np.array_equal(a.random(16), b.random(16))


def test_keys_separate_owner_asset_purpose_slot_and_root():
    generators = [
        owner().rng_streams.at("activity", 0, day=0, tick=0),
        owner(18).rng_streams.at("activity", 0, day=0, tick=0),
        owner(seed=68).rng_streams.at("activity", 0, day=0, tick=0),
        owner().rng_streams.at("activity", 1, day=0, tick=0),
        owner().rng_streams.at("activity", day=0, tick=0),
        owner().rng_streams.at("order_quantity", 0, day=0, tick=0),
        owner().rng_streams.at("activity", 0, day=0, tick=0, slot="second"),
        LogicalTimeStreams(derive_seed(67, "market", 17)).at("activity", 0, day=0, tick=0),
    ]
    keys = [tuple(r.bit_generator.state["state"]["key"]) for r in generators]
    assert len(set(keys)) == len(keys)


def test_slots_replay_regardless_of_other_slots_or_distribution_draw_count():
    actor = owner()
    with logical_tick(day=2, tick=5):
        expected = poisson(actor, 7, purpose="quantity", slot="first", size=30)
        poisson(actor, 1000, purpose="quantity", slot="second", size=1000)
        actual = poisson(actor, 7, purpose="quantity", slot="first", size=30)
        np.testing.assert_array_equal(expected, actual)
        # A generator used locally within an event supports vector sampling.
        first = actor.rng_streams.at("quantity", day=2, tick=5, slot="vector")
        second = actor.rng_streams.at("quantity", day=2, tick=5, slot="vector")
        np.testing.assert_array_equal(first.random(12), second.random(12))


def test_peer_draws_and_new_markets_do_not_change_target_events():
    original, modified, peer = owner(), owner(), owner(101)
    for tick in range(30):
        at(peer, 0, tick, 4)
        at(modified, 0, tick, 100)
        assert at(original, 0, tick) == at(modified, 0, tick)


def test_checkpoint_roundtrip_preserves_event_identity_and_lifetime_streams():
    actor = owner()
    lifetime = actor.rng_streams.get("private_values")
    lifetime.integers(0, 2, dtype=np.uint32)
    at(actor, 3, 10)
    restored, restored_lifetime = pickle.loads(pickle.dumps((actor, lifetime)))
    assert restored_lifetime is restored.rng_streams.get("private_values")
    assert restored.rng_streams.snapshot() == actor.rng_streams.snapshot()
    for day, tick in [(5, 0), (0, 0), (3, 10), (100, 19)]:
        assert at(restored, day, tick) == at(actor, day, tick)
    np.testing.assert_array_equal(restored_lifetime.random(20), lifetime.random(20))


def test_thread_workers_replay_explicit_event_coordinates():
    actor = owner()
    reference = owner()
    events = [(i // 8, i % 8) for i in range(64)]
    expected = {event: at(reference, *event) for event in events}

    def worker(event):
        assert current_logical_time() is None
        result = at(actor, *event)
        assert current_logical_time() is None
        return event, result

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert dict(pool.map(worker, reversed(events))) == expected


def test_scope_reset_after_nested_call_or_exception():
    actor = owner()
    assert current_logical_time() is None
    with logical_tick(day=7, tick=8):
        expected = bundle(actor)
        with pytest.raises(RuntimeError, match="test failure"):
            with logical_tick(day=10, tick=11):
                assert current_logical_time() == (10, 11)
                raise RuntimeError("test failure")
        assert current_logical_time() == (7, 8)
        assert bundle(actor) == expected
    assert current_logical_time() is None


def test_dispatch_provides_exact_coordinates_and_does_not_consume_globals():
    actor = owner()
    py_state = random.getstate()
    np_state = pickle.dumps(np.random.get_state())
    compatibility = pickle.dumps(actor.rng.bit_generator.state)
    snapshot = actor.rng_streams.snapshot()
    with logical_tick(day=3, tick=10):
        assert (current_logical_time(), bundle(actor)) == ((3, 10), at(actor, 3, 10))
    assert current_logical_time() is None
    assert random.getstate() == py_state
    assert pickle.dumps(np.random.get_state()) == np_state
    assert pickle.dumps(actor.rng.bit_generator.state) == compatibility
    assert actor.rng_streams.snapshot() == snapshot


@pytest.mark.parametrize(
    "draw,args",
    [(random_value, ()), (choice, ([1, -1],)), (poisson, (3,)), (normal, (0, 1))],
)
def test_registered_draws_require_purpose_and_clock(draw, args):
    actor = owner()
    with pytest.raises(RuntimeError, match="outside logical_tick"):
        draw(actor, *args, purpose="example")
    with logical_tick(day=0, tick=0), pytest.raises(ValueError, match="explicit purpose"):
        draw(actor, *args)


@pytest.mark.parametrize(
    "day,tick",
    [(-1, 0), (0, -1), (2**64, 0), (0, 2**64), (True, 1), (0, 1.5)],
)
def test_invalid_coordinates_fail(day, tick):
    with pytest.raises(ValueError):
        owner().rng_streams.at("activity", day=day, tick=tick)
    with pytest.raises(ValueError), logical_tick(day=day, tick=tick):
        pass


@pytest.mark.parametrize(
    "purpose,asset,slot",
    [
        ("", 0, "main"),
        ("x", -1, "main"),
        ("x", True, "main"),
        ("x", 0, ""),
        ("x", 0, " spaced"),
        ("x", 0, 1),
    ],
)
def test_invalid_event_keys_fail(purpose, asset, slot):
    with pytest.raises(ValueError):
        owner().rng_streams.at(purpose, asset, day=0, tick=0, slot=slot)


def test_simulator_dispatches_with_day_and_tick(tmp_path):
    from marketsim.simulator.simulator import Simulator

    actor = owner()
    seen = []
    actor.agent_id = 17
    actor.position = {}
    actor.futures_position = {}
    actor.futures_value = {}
    actor.cash = {}
    actor.base_currency = "PLN"
    actor.information_requirements = lambda: ()
    actor.take_action = lambda **kwargs: seen.append((current_logical_time(), bundle(actor)))
    actor.sod = Mock()
    actor.prepare_eod_settlement = Mock(return_value=None)
    actor.portfolio = Mock(agent_id=actor.agent_id)
    actor.value_eod = Mock()
    actor.persist_eod = Mock()
    actor.record_valuation = Mock()
    # Exercise the actual Simulator, including its read-only market_views property,
    # without creating repositories, markets or configured agents.
    sim = object.__new__(Simulator)
    sim.agents = {17: actor}
    sim.markets = {}
    sim.logger = Mock()
    sim.day = 0
    sim.current_time = 99
    sim.sim_time = 2
    sim.output_dir = tmp_path
    sim.risk_greeks = {}
    sim.market_knowledge_by_asset = {}
    for day in (2, 3):
        sim.sod(day=day)
        sim.step()
        sim.step()
        sim.eod(day=day)
    assert [address for address, _ in seen] == [(2, 0), (2, 1), (3, 0), (3, 1)]
    assert [result for _, result in seen] == [at(actor, *address) for address, _ in seen]


def test_market_sentiment_has_distinct_initial_transition_and_day_slots():
    from marketsim.agent.regime_trader import RegimeTraderAgent

    actor = RegimeTraderAgent.__new__(RegimeTraderAgent)
    actor.rng_streams = owner().rng_streams
    actor.configuration = {
        "bullish_probability": 0.4,
        "bearish_probability": 0.4,
        "regime_switch_probability": 1.0,
    }
    market = SimpleNamespace(asset_id=0, rng_streams=LogicalTimeStreams(42))
    with logical_tick(day=0, tick=0):
        expected = actor._draw_regime(market, slot="transition")
        assert actor._market_regime(market, 0) == expected
        assert actor._market_regime(market, 0) == expected
    with logical_tick(day=1, tick=0):
        expected = actor._draw_regime(market, slot="transition")
        assert actor._market_regime(market, 0) == expected
        assert market.regime_sentiment["day"] == 1
    assert not actor.rng_streams.snapshot()[1]
    assert not market.rng_streams.snapshot()[1]


def test_real_noise_agent_skipping_ticks_preserves_common_tick_orders(tmp_path, monkeypatch):
    from marketsim.agent.noise_agent import NoiseAgent
    from marketsim.market.price import Price
    from marketsim.utils.id_generator import IdGenerator, use_id_generator

    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())

    def scenario(skipped):
        orders = {}

        def record(batch):
            for order in batch:
                orders[order.time] = (order.order_type, order.quantity, order.price)

        market = SimpleNamespace(
            asset_id=0,
            instrument_class="stock",
            last_traded_price=Price(100),
            order_book=SimpleNamespace(get_best_bid=lambda: 99.0, get_best_ask=lambda: 101.0),
            add_orders=record,
        )
        with use_id_generator(IdGenerator()):
            agent = NoiseAgent(
                markets=[market],
                repository=Mock(),
                output_dir=tmp_path,
                configuration={"lam": 0.7, "mean_volume": 3.0},
            )
        agent.rng_streams = owner(agent.agent_id).rng_streams
        agent.private_values.stream_seed = derive_seed(67, "agent_private_values", agent.agent_id)
        for tick in range(100):
            if tick not in skipped:
                StandaloneActions.at(agent, day=0, tick=tick)
        return orders

    skipped = set(range(0, 100, 3))
    baseline = scenario(set())
    expected = {tick: order for tick, order in baseline.items() if tick not in skipped}
    assert expected
    assert scenario(skipped) == expected
