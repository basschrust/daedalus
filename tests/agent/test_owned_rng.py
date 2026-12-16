"""Agent RNG streams are isolated, reproducible, and checkpoint-serializable."""

import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest

from marketsim.agent.helpers.rng import choice, logical_tick, normal, poisson, random_value
from marketsim.market.private_values.private_values import PrivateValues
from marketsim.utils.seed import LogicalTimeStreams, derive_seed


def _agent(root: int, identity: int):
    return SimpleNamespace(rng=np.random.default_rng(derive_seed(root, "agent", identity)))


def _draws(agent):
    with logical_tick(day=0, tick=0):
        return (
            random_value(agent, purpose="activity"),
            choice(agent, (1, -1), purpose="order_side"),
            int(poisson(agent, 7.0, purpose="order_quantity")),
            float(normal(agent, 0.0, 0.5, purpose="price_offset")),
        )


def test_same_root_and_agent_id_reproduce():
    assert _draws(_agent(67, 11)) == _draws(_agent(67, 11))


def test_agent_streams_are_distinct_and_root_seed_matters():
    assert _draws(_agent(67, 11)) != _draws(_agent(67, 12))
    assert _draws(_agent(67, 11)) != _draws(_agent(68, 11))


def test_agent_calls_do_not_advance_global_rngs():
    old_py_state = random.getstate()
    old_numpy_state = np.random.get_state()
    try:
        random.seed(123)
        np.random.seed(321)
        py_state = random.getstate()
        numpy_state = np.random.get_state()
        _draws(_agent(67, 11))
        assert random.getstate() == py_state
        new_state = np.random.get_state()
        assert new_state[0] == numpy_state[0]
        assert np.array_equal(new_state[1], numpy_state[1])
        assert new_state[2:] == numpy_state[2:]
    finally:
        random.setstate(old_py_state)
        np.random.set_state(old_numpy_state)


def test_pickle_preserves_agent_generator_and_private_value_shared_reference():
    agent = _agent(67, 11)
    agent.pv = PrivateValues(100, 0.2, rng=agent.rng)
    restored = pickle.loads(pickle.dumps(agent))
    assert restored.rng is restored.pv.rng
    assert _draws(restored) == _draws(agent)
    assert restored.pv.value_for_exchange(0, 1) == pytest.approx(agent.pv.value_for_exchange(0, 1))


def test_agent_does_not_consume_peer_rng_stream():
    first = _agent(67, 11)
    peer = _agent(67, 12)
    expected = _draws(_agent(67, 12))
    for _ in range(100):
        _draws(first)
    assert _draws(peer) == expected


def test_seeds_have_domain_separation():
    assert derive_seed(67, "agent", 10) != derive_seed(67, "volume", 10)
    assert derive_seed(67, "agent", 10) != derive_seed(68, "agent", 10)


def test_simulator_registers_distinct_per_agent_rng_streams():
    from marketsim.simulator.simulator import Simulator

    def registered_agents(seed):
        fake = SimpleNamespace(
            seed=seed,
            logger=SimpleNamespace(info=lambda *a, **k: None),
            fx_rate_provider=None,
            sim_time=10,
            volume_regime=None,
            market_knowledge_by_asset={},
            agents={},
        )
        agents = [
            SimpleNamespace(
                agent_id=agent_id,
                markets={},
                configuration={},
                pv=PrivateValues(100, 1.0),
                get_id=lambda agent_id=agent_id: agent_id,
            )
            for agent_id in (11, 12)
        ]
        Simulator.add_agents(fake, agents)
        assert agents[0].rng is not agents[1].rng
        assert all(isinstance(agent.rng_streams, LogicalTimeStreams) for agent in agents)
        assert all(agent.pv.rng is agent.rng_streams.get("private_values") for agent in agents)
        assert all(agent.pv.rng is not agent.rng for agent in agents)
        return agents

    a, b = registered_agents(67)
    a2, b2 = registered_agents(67)
    a3, _ = registered_agents(68)
    assert _draws(a) == _draws(a2)
    assert _draws(b) == _draws(b2)
    assert _draws(a3) != _draws(registered_agents(67)[0])
