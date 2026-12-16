"""Philox and logical-identity RNG replay, without a database or simulator IO."""

import pickle
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from marketsim.agent.helpers.rng import choice, normal, poisson, random_value
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fundamental_return_regime import FundamentalReturnRegime
from marketsim.market.volume_regime import VolumeRegime
from marketsim.risk.shared_montecarlo import SharedGaussianPaths
from marketsim.utils.seed import (
    counter_rng,
    derive_seed,
    derive_stream_seed,
    philox_rng,
    stream_rng,
)


def test_explicit_bit_generator_and_seed_domains():
    assert isinstance(philox_rng(123).bit_generator, np.random.Philox)
    assert derive_seed(67, "agent", 10) != derive_seed(67, "agent", 11)
    assert derive_stream_seed(derive_seed(67, "agent", 10), "day", 1) != derive_stream_seed(
        derive_seed(67, "agent", 10), "day", 2
    )
    assert stream_rng(67, "a", 1).random() != stream_rng(67, "b", 1).random()
    with pytest.raises(ValueError):
        philox_rng(-1)
    with pytest.raises(ValueError):
        derive_stream_seed(-1, "a", 1)


def test_same_stream_from_independent_python_process():
    seed = derive_stream_seed(1234, "market", "WIG20:1:42")
    local = philox_rng(seed).integers(0, 10**8, size=6).tolist()
    source = (
        "from marketsim.utils.seed import philox_rng; "
        f"print(philox_rng({seed}).integers(0, 10**8, size=6).tolist())"
    )
    result = subprocess.run(
        [sys.executable, "-c", source], check=True, capture_output=True, text=True
    )
    assert result.stdout.strip() == str(local)


def test_agent_streams_are_isolated_and_pickle_resume_exact():
    a = SimpleNamespace(rng=philox_rng(derive_seed(67, "agent", 5)))
    b = SimpleNamespace(rng=philox_rng(derive_seed(67, "agent", 6)))
    target = SimpleNamespace(rng=philox_rng(derive_seed(67, "agent", 6)))
    for _ in range(50):
        (random_value(a), poisson(a, 2.5), normal(a, 0, 1), choice(a, [-1, 1]))
    expected = (random_value(target), int(poisson(target, 3)))
    assert (random_value(b), int(poisson(b, 3))) == expected
    restored = pickle.loads(pickle.dumps(a))
    assert random_value(a) == random_value(restored)
    assert int(poisson(a, 5)) == int(poisson(restored, 5))


def test_volume_regime_independent_of_asset_query_order():
    first = VolumeRegime(seed=derive_seed(34, "volume_regime", "shared"))
    second = VolumeRegime(seed=derive_seed(34, "volume_regime", "shared"))
    forward = {(day, asset): first.factor(day, asset) for day in range(9) for asset in (3, 5, 7)}
    reverse = {
        (day, asset): second.factor(day, asset) for day in reversed(range(9)) for asset in (7, 5, 3)
    }
    assert forward == reverse
    assert isinstance(first.rng.bit_generator, np.random.Philox)
    restored = pickle.loads(pickle.dumps(first))
    assert restored.factor(10, 3) == first.factor(10, 3)


def test_fundamental_daily_shocks_use_independent_philox_streams():
    def make():
        return FundamentalReturnRegime(
            symbols=["B", "A"],
            mean_daily_returns={"A": 0.001, "B": 0.002},
            covariance_daily=np.array([[0.02, 0.01], [0.01, 0.03]]),
            seed=123,
        )

    a, b = make(), make()
    assert a.returns(7) == b.returns(7)
    assert isinstance(a._rng.bit_generator, np.random.Philox)
    restored = pickle.loads(pickle.dumps(a))
    assert restored.returns(10) == a.returns(10)


def test_queue_independent_of_append_order_and_previous_tick_draws():
    def event_queue(reverse=False, with_previous=False):
        queue = EventQueue(derive_seed(3, "event_queue", "WIG20:4"))
        if with_previous:
            for i in range(15):
                queue.schedule_activity(SimpleNamespace(time=0, number=100 + i))
            queue.get_activities(0)
        values = list(range(30))
        if reverse:
            values.reverse()
        for i in values:
            queue.schedule_activity(SimpleNamespace(time=1, number=i))
        return queue

    left = event_queue()
    right = event_queue(reverse=True, with_previous=True)
    p = [(o.number, o.seq_num) for o in left.get_activities(1)]
    q = [(o.number, o.seq_num) for o in right.get_activities(1)]
    assert p == q
    assert [n for n, _ in p] == list(left.last_batch["shuffled_ids"])
    restored = pickle.loads(pickle.dumps(left))
    assert restored.debug_snapshot() == left.debug_snapshot()
    with pytest.raises(RuntimeError, match="sealed"):
        left.schedule_activity(SimpleNamespace(time=1, number=999))


def test_monte_carlo_days_are_replayable_and_horizons_order_independent():
    args = dict(
        calibration_id="cal-1",
        seed=derive_seed(67, "monte_carlo", 1),
        scenarios=2000,
        mean=np.zeros(2),
        factor=np.array([[0.1, 0], [0.02, 0.12]]),
    )
    a = SharedGaussianPaths(**args, horizons=(1, 5, 10))
    b = SharedGaussianPaths(**args, horizons=(1, 5))
    assert np.array_equal(a.at(10), SharedGaussianPaths(**args, horizons=(10,)).at(10))
    assert np.array_equal(a.at(1), b.at(1))
    assert np.array_equal(a.at(5), b.at(5))
    assert np.array_equal(a._daily_shock(2), b._daily_shock(2))


def test_global_random_state_not_advanced_by_production_rngs():
    py_before = random.getstate()
    np_before = np.random.get_state()
    for i in range(15):
        _ = stream_rng(123, "logical-event", i).standard_normal(4)
    assert random.getstate() == py_before
    after = np.random.get_state()
    assert after[0] == np_before[0]
    assert np.array_equal(after[1], np_before[1])
    assert after[2:] == np_before[2:]


def test_private_offsets_are_keyed_to_asset_not_first_access():
    from marketsim.market.private_values.private_values import PrivateValues

    seed = derive_seed(67, "agent_private_values", 5)
    a = PrivateValues(100, 3.0, rng=philox_rng(42), stream_seed=seed)
    b = PrivateValues(100, 3.0, rng=philox_rng(42), stream_seed=seed)
    first = {asset: a.value_at_position(2, asset_id=asset) for asset in (10, 20, 30)}
    second = {asset: b.value_at_position(2, asset_id=asset) for asset in (30, 20, 10)}
    assert first == second
    c = PrivateValues(100, 3.0, rng=philox_rng(42), stream_seed=seed + 1)
    assert a.value_at_position(2, asset_id=10) != c.value_at_position(2, asset_id=10)


def test_counter_addressing_reserves_nonoverlapping_event_ranges():
    a = counter_rng(1, "market", "WIG20", 0)
    b = counter_rng(1, "market", "WIG20", 1)
    c = counter_rng(1, "market", "WIG20", 2)
    assert tuple(a.bit_generator.state["state"]["counter"]) == (0, 0, 0, 0)
    assert tuple(b.bit_generator.state["state"]["counter"]) == (0, 0, 1, 0)
    assert tuple(c.bit_generator.state["state"]["counter"]) == (0, 0, 2, 0)
    assert np.array_equal(counter_rng(1, "market", "WIG20", 1).random(20), b.random(20))
    assert not np.array_equal(a.random(20), c.random(20))
    with pytest.raises(ValueError):
        counter_rng(1, "market", "WIG20", 2**128)
