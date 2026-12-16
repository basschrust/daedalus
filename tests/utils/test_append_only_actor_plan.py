"""Declaration-order plans preserve actor identities and owner-local sequences."""

from concurrent.futures import ThreadPoolExecutor
from pickle import dumps, loads
from types import SimpleNamespace

import pytest

from marketsim.utils.distributed_ids import (
    MAX_MARKET_ID,
    StableIdPlan,
    agent_actor_key,
    market_actor_key,
    plan_from_scenario,
)
from marketsim.utils.id_generator import IdGenerator, id_generator
from marketsim.utils.seed import derive_seed, philox_rng


def _agent():
    agent_id = id_generator.next_agent()
    return SimpleNamespace(agent_id=agent_id, order_ids=id_generator.root_ids_for(agent_id))


def _market():
    asset_id = id_generator.next_market()
    return SimpleNamespace(asset_id=asset_id, child_ids=id_generator.child_ids_for(asset_id))


def test_append_only_100_vs_101_preserves_ids_seeds_and_root_sequences():
    base = plan_from_scenario(
        markets={"PKO": {}, "PZU": {}},
        agents={"noise_medium": {"number": 50}, "noise_wide": {"number": 50}},
    )
    extra = agent_actor_key("manipulator", 0)
    modified = base.extended(agents=[extra])
    modified.require_extension_of(base)

    def run(plan, reverse):
        ids = IdGenerator()
        ids.install_plan(plan)
        for key in reversed(plan.markets) if reverse else plan.markets:
            ids.construct_actor("market", key, _market)
        actors = {
            key: ids.construct_actor("agent", key, _agent)
            for key in (reversed(plan.agents) if reverse else plan.agents)
        }
        ids.require_all_actors_constructed()
        result = {}
        for key, agent in actors.items():
            seed = derive_seed(67, "agent", agent.agent_id)
            rng = philox_rng(seed)
            result[key] = (agent.agent_id, seed, rng.random(8).tolist(), [])
        for _ in range(10):
            if extra in actors:
                for _ in range(17):
                    actors[extra].order_ids.next_root()
            for key, agent in actors.items():
                result[key][3].append(agent.order_ids.next_root())
        return result

    left, right = run(base, False), run(modified, True)
    assert left == {key: right[key] for key in base.agents}
    assert right[extra][0] == 100


def test_preallocated_actors_can_be_constructed_concurrently_in_reverse_order():
    keys = [agent_actor_key("noise", i) for i in range(50)]
    ids = IdGenerator()
    ids.install_plan(StableIdPlan.build(markets=["stock"], agents=keys))
    with ThreadPoolExecutor(max_workers=8) as pool:
        actors = list(
            pool.map(lambda key: ids.construct_actor("agent", key, _agent), reversed(keys))
        )
    assert [actor.agent_id for actor in actors] == list(reversed(range(50)))
    ids.construct_actor("market", "stock", _market)
    ids.require_all_actors_constructed()


@pytest.mark.parametrize(
    "markets,agents",
    [
        (["new", "m1", "m2"], ["a1", "a2"]),
        (["m1", "m2"], ["a2", "a1"]),
        (["m1"], ["a1", "a2"]),
        (["m1", "m2"], ["a1"]),
        (["m1", "m2"], ["a1", "new", "a2"]),
    ],
)
def test_insertion_reordering_and_removal_are_not_append_only(markets, agents):
    base = StableIdPlan.build(markets=["m1", "m2"], agents=["a1", "a2"])
    changed = StableIdPlan.build(markets=markets, agents=agents)
    with pytest.raises(ValueError, match="Not an append-only"):
        changed.require_extension_of(base)


def test_adding_market_with_local_agents_can_shift_global_prefix():
    group = {"number": 1}
    base = plan_from_scenario(markets={"PKO": {}}, agents={"global": group})
    changed = plan_from_scenario(
        markets={"PKO": {}, "PZU": {"agent_groups": {"local": group}}},
        agents={"global": group},
    )
    with pytest.raises(ValueError, match="append-only agent plan at ID 0"):
        changed.require_extension_of(base)


def test_option_identity_uses_strike_and_append_only_order():
    def plan(strikes):
        return plan_from_scenario(
            markets={
                "series": {
                    "instrument_class": "option",
                    "derivatives_config": {"strikes": strikes},
                    "agent_groups": {"mm": {"number": 1}},
                }
            }
        )

    original = plan([100, 120])
    appended = plan([100.0, "120.00", 140])
    appended.require_extension_of(original)
    assert appended.id_for("market", market_actor_key("series", strike=140)) == 2
    inserted = plan([100, 110, 120])
    assert original.markets[1] == inserted.markets[2]
    with pytest.raises(ValueError, match="append-only market"):
        inserted.require_extension_of(original)
    with pytest.raises(ValueError, match="Duplicate market"):
        plan([100, "100.001"])


def test_late_market_extension_is_independent_of_prior_trading_and_rng():
    base = StableIdPlan.build(markets=["PKO"], agents=["noise"])
    left, right = IdGenerator(), IdGenerator()
    for ids in (left, right):
        ids.install_plan(base)
        ids.construct_actor("market", "PKO", _market)
        ids.construct_actor("agent", "noise", _agent)
    for _ in range(99):
        right.root_ids_for(0).next_root()
        right.child_ids_for(0).next_child()
    philox_rng(123).random(1000)
    for ids in (left, right):
        ids.install_plan(base.extended(markets=["FW20"]))
    a = left.construct_actor("market", "FW20", _market)
    b = right.construct_actor("market", "FW20", _market)
    assert a.asset_id == b.asset_id == 1
    assert a.child_ids.next_child() == b.child_ids.next_child()


def test_plan_and_owner_references_survive_checkpoint(tmp_path):
    ids = IdGenerator()
    plan = StableIdPlan.build(markets=["PKO"], agents=["noise"])
    ids.install_plan(plan)
    agent = ids.construct_actor("agent", "noise", _agent)
    market = ids.construct_actor("market", "PKO", _market)
    agent.order_ids.next_root()
    market.child_ids.next_child()
    path = tmp_path / "actor_id_plan.json"
    plan.write(path)
    assert StableIdPlan.read(path) == plan
    restored, a, m = loads(dumps((ids, agent, market)))
    assert restored.snapshot() == ids.snapshot()
    assert restored.root_ids_for(0) is a.order_ids
    assert restored.child_ids_for(0) is m.child_ids
    assert a.order_ids.next_root() == agent.order_ids.next_root()
    assert m.child_ids.next_child() == market.child_ids.next_child()
    with pytest.raises(ValueError, match="Duplicate actor construction"):
        restored.construct_actor("agent", "noise", _agent)
    restored.require_all_actors_constructed()
    copy = IdGenerator()
    copy.restore_snapshot(restored.snapshot())
    assert copy.snapshot() == restored.snapshot()


def test_unplanned_duplicate_or_unconsumed_claims_fail():
    ids = IdGenerator()
    ids.install_plan(StableIdPlan.build(markets=[], agents=["a", "b"]))
    with pytest.raises(RuntimeError, match="declared identity"):
        ids.next_agent()
    with pytest.raises(KeyError, match="Unregistered"):
        ids.construct_actor("agent", "unknown", _agent)
    ids.construct_actor("agent", "a", _agent)
    with pytest.raises(ValueError, match="Duplicate actor"):
        ids.construct_actor("agent", "a", _agent)
    with pytest.raises(RuntimeError, match="Not all planned"):
        ids.require_all_actors_constructed()
    with pytest.raises(RuntimeError, match="did not honor"):
        ids.construct_actor("agent", "b", lambda: SimpleNamespace(agent_id=1))
    with pytest.raises(RuntimeError, match="incomplete or failed"):
        ids.snapshot()


def test_cannot_install_new_plan_after_unplanned_actor_ids_have_been_allocated():
    ids = IdGenerator()
    ids.next_agent()
    with pytest.raises(ValueError, match="before allocating"):
        ids.install_plan(StableIdPlan.build(markets=[], agents=["a"]))


def test_market_plan_enforces_child_encoding_capacity(monkeypatch):
    import marketsim.utils.distributed_ids as module

    monkeypatch.setattr(module, "MAX_MARKET_ID", 1)
    assert MAX_MARKET_ID > 1
    with pytest.raises(OverflowError, match="market namespace"):
        StableIdPlan.build(markets=["a", "b", "c"], agents=[])
