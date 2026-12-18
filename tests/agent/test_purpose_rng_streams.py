"""Purpose and asset isolation, without changing economic model parameters."""

import pickle
import random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from marketsim.agent.helpers.rng import choice, normal, poisson, random_value
from marketsim.utils.seed import PurposeStreams, derive_seed, philox_rng
from tests.standalone_actions import StandaloneActions


def owner(agent_id=17, seed=67):
    owner_seed = derive_seed(seed, "agent", agent_id)
    return SimpleNamespace(rng=philox_rng(owner_seed), rng_streams=PurposeStreams(owner_seed))


def draw_bundle(agent, asset_id):
    return (
        random_value(agent, purpose="activity", asset_id=asset_id),
        choice(agent, [1, -1], purpose="order_side", asset_id=asset_id),
        int(poisson(agent, 7.0, purpose="order_quantity", asset_id=asset_id)),
        float(normal(agent, 0.0, 0.5, purpose="price_offset", asset_id=asset_id)),
    )


def test_streams_are_lazy_and_cached():
    streams = PurposeStreams(42)
    assert streams.snapshot() == (42, ())
    activity = streams.get("activity", 0)
    assert isinstance(activity.bit_generator, np.random.Philox)
    assert activity is streams.get("activity", 0)
    assert activity is not streams.get("activity", 1)
    assert activity is not streams.get("activity")
    assert activity is not streams.get("price_offset", 0)
    assert len(streams.snapshot()[1]) == 4


@pytest.mark.parametrize("purpose", ["activity", "order_side", "price_offset"])
def test_extra_quantity_draws_do_not_advance_other_purposes(purpose):
    baseline, modified = owner(), owner()
    expected = baseline.rng_streams.get(purpose, 4).random(64)
    for _ in range(500):
        poisson(modified, 10.0, purpose="order_quantity", asset_id=4)
    actual = modified.rng_streams.get(purpose, 4).random(64)
    np.testing.assert_array_equal(actual, expected)


def test_other_assets_and_agents_do_not_advance_the_target():
    baseline, modified, peer = owner(), owner(), owner(18)
    for _ in range(100):
        draw_bundle(modified, 12)
        draw_bundle(peer, 4)
        assert draw_bundle(baseline, 4) == draw_bundle(modified, 4)


def test_creating_streams_in_reverse_order_preserves_draws_and_snapshot():
    left, right = owner(), owner()
    keys = [("activity", 1), ("order_quantity", 0), ("activity", None), ("activity", 0)]
    a = {key: left.rng_streams.get(*key).random(7).tolist() for key in keys}
    b = {key: right.rng_streams.get(*key).random(7).tolist() for key in reversed(keys)}
    assert a == b
    assert left.rng_streams.snapshot() == right.rng_streams.snapshot()


def test_owner_seed_purpose_and_asset_are_domain_separated():
    keys = [
        owner().rng_streams.get("activity", 0),
        owner(18).rng_streams.get("activity", 0),
        owner(seed=68).rng_streams.get("activity", 0),
        owner().rng_streams.get("activity", 1),
        owner().rng_streams.get("activity"),
        owner().rng_streams.get("price_offset", 0),
    ]
    assert len({tuple(r.bit_generator.state["state"]["key"]) for r in keys}) == len(keys)


def test_pickle_preserves_all_streams_including_buffered_words_and_aliases():
    agent = owner()
    # Odd-sized draws exercise Philox's partially consumed buffers.
    draw_bundle(agent, 3)
    agent.rng_streams.get("order_side", 3).integers(0, 2, dtype=np.uint32)
    alias = agent.rng_streams.get("price_offset", 3)
    restored, restored_alias = pickle.loads(pickle.dumps((agent, alias)))
    assert restored.rng_streams.snapshot() == agent.rng_streams.snapshot()
    assert restored_alias is restored.rng_streams.get("price_offset", 3)
    for _ in range(20):
        assert draw_bundle(restored, 3) == draw_bundle(agent, 3)
    # Future stream creation is deterministic after resume as well.
    assert draw_bundle(restored, 99) == draw_bundle(agent, 99)
    assert restored.rng_streams.snapshot() == agent.rng_streams.snapshot()


def test_registered_draws_never_use_globals_or_compatibility_rng():
    agent = owner()
    py_state = random.getstate()
    numpy_state = pickle.dumps(np.random.get_state())
    compatibility = pickle.dumps(agent.rng.bit_generator.state)
    for _ in range(20):
        draw_bundle(agent, 4)
    assert random.getstate() == py_state
    assert pickle.dumps(np.random.get_state()) == numpy_state
    assert pickle.dumps(agent.rng.bit_generator.state) == compatibility


@pytest.mark.parametrize(
    "draw,args",
    [(random_value, ()), (choice, ([1, -1],)), (poisson, (3,)), (normal, (0, 1))],
)
def test_registered_helpers_require_an_explicit_purpose(draw, args):
    with pytest.raises(ValueError, match="explicit purpose"):
        draw(owner(), *args)


def test_legacy_fixture_still_uses_its_supplied_generator():
    left = SimpleNamespace(rng=philox_rng(42))
    right = SimpleNamespace(rng=philox_rng(42))
    assert draw_bundle(left, 4) == draw_bundle(right, 9)


@pytest.mark.parametrize(
    "purpose,asset_id", [("", 0), (" activity", 0), ("x", -1), ("x", True), ("x", 0.5)]
)
def test_invalid_stream_keys_fail(purpose, asset_id):
    with pytest.raises(ValueError):
        PurposeStreams(42).get(purpose, asset_id)


def test_same_purpose_remains_sequential_not_logical_time_addressed():
    left, right = owner(), owner()
    values = left.rng_streams.get("order_quantity", 0).random(3)
    assert right.rng_streams.get("order_quantity", 0).random() == values[0]
    # Skipping the next draw does not magically jump to the third event.
    assert right.rng_streams.get("order_quantity", 0).random() == values[1]
    assert right.rng_streams.get("order_quantity", 0).random() == values[2]


def test_shared_sentiment_does_not_depend_on_first_agent():
    from marketsim.agent.regime_trader import RegimeTraderAgent

    def scenario(reverse):
        agents = []
        for agent_id in (17, 18):
            actor = RegimeTraderAgent.__new__(RegimeTraderAgent)
            actor.rng_streams = owner(agent_id).rng_streams
            actor.configuration = {
                "bullish_probability": 0.4,
                "bearish_probability": 0.4,
                "regime_switch_probability": 0.4,
            }
            agents.append(actor)
        markets = [
            SimpleNamespace(asset_id=i, rng_streams=PurposeStreams(derive_seed(67, "market", i)))
            for i in (0, 1)
        ]
        trajectory = []
        for tick in range(100):
            for actor in reversed(agents) if reverse else agents:
                for market in reversed(markets) if reverse else markets:
                    actor._market_regime(market, tick)
            trajectory.append(tuple(m.regime_sentiment["regime"] for m in markets))
        assert all(not a.rng_streams.snapshot()[1] for a in agents)
        return trajectory, [m.rng_streams.snapshot() for m in markets]

    assert scenario(False) == scenario(True)


def test_real_noise_agent_extra_asset_keeps_original_asset_draws(monkeypatch, tmp_path):
    from marketsim.agent.noise_agent import NoiseAgent
    from marketsim.market.price import Price
    from marketsim.utils.id_generator import IdGenerator, use_id_generator

    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())

    def scenario(assets):
        orders = {i: [] for i in assets}
        markets = []
        for i in assets:

            def record(batch, asset_id=i):
                orders[asset_id].extend((o.time, o.order_type, o.quantity, o.price) for o in batch)

            book = SimpleNamespace(get_best_bid=lambda: 99.0, get_best_ask=lambda: 101.0)
            markets.append(
                SimpleNamespace(
                    asset_id=i,
                    instrument_class="stock",
                    last_traded_price=Price(100),
                    order_book=book,
                    add_orders=record,
                )
            )
        with use_id_generator(IdGenerator()):
            agent = NoiseAgent(
                markets=markets,
                repository=Mock(),
                output_dir=tmp_path,
                configuration={"lam": 0.7, "mean_volume": 3.0},
            )
        agent.rng_streams = owner(agent.agent_id).rng_streams
        agent.private_values.stream_seed = derive_seed(67, "agent_private_values", agent.agent_id)
        for tick in range(100):
            StandaloneActions.run(agent, tick)
        return orders[0], tuple(state for state in agent.rng_streams.snapshot()[1] if state[1] == 0)

    baseline = scenario([0])
    assert baseline[0]
    # The additional market is visited first, but the original asset's streams
    # and proposed prices/quantities/sides are unchanged. Order IDs are not
    # compared here: root order IDs deliberately enumerate all orders per agent.
    assert baseline == scenario([1, 0])
