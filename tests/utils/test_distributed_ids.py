"""Actor-based identifier contracts that do not depend on execution mode."""

from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pickle import dumps, loads

import pytest

from marketsim.utils.distributed_ids import (
    MAX_AGENT_ID,
    MAX_SIGNED_BIGINT,
    OwnedOrderIds,
    StableIdPlan,
    agent_actor_key,
    market_actor_key,
    order_owner,
    plan_from_scenario,
    root_order_id,
)


def _separate_worker(agent_id, count):
    source = OwnedOrderIds(owner_id=agent_id)
    return [source.next_root() for _ in range(count)]


def test_actor_ids_follow_declared_order_not_sorted_order():
    left = StableIdPlan.build(
        markets=["future", "stock", "option"], agents=["mm:1", "noise:1", "mm:0"]
    )
    right = StableIdPlan.build(
        markets=["option", "future", "stock"], agents=["noise:1", "mm:0", "mm:1"]
    )
    assert left != right
    assert left.fingerprint != right.fingerprint
    assert left.id_for("agent", "mm:1") == 0
    assert left.id_for("market", "stock") == 1
    assert left.id_for("agent", "mm:1") == left.id_for("market", "future")
    with pytest.raises(ValueError, match="append-only market"):
        right.require_extension_of(left)


def test_unknown_keys_and_duplicate_actor_names_fail():
    with pytest.raises(ValueError, match="Duplicate"):
        StableIdPlan.build(markets=["foo", "foo"], agents=[])
    plan = StableIdPlan.build(markets=["a"], agents=["b"])
    with pytest.raises(KeyError, match="Unregistered"):
        plan.id_for("agent", "unknown")
    with pytest.raises(ValueError, match="plans differ"):
        plan.require_compatible("other-fingerprint")


def test_agent_owned_sequences_are_disjoint_and_bigint_safe():
    a, b = OwnedOrderIds(owner_id=0), OwnedOrderIds(owner_id=1)
    values = [a.next_root(), a.next_root(), b.next_root(), b.next_root()]
    assert len(set(values)) == len(values)
    assert max(values) <= MAX_SIGNED_BIGINT
    assert all(order_owner(value) in {0, 1} for value in values)


def test_remainders_have_unique_ids_and_preserve_original_root():
    roots = OwnedOrderIds(owner_id=10)
    exchange_a = OwnedOrderIds()
    root = roots.next_root()
    child1 = exchange_a.next_child(root, agent_id=10)
    child2 = exchange_a.next_child(child1, agent_id=10)
    assert len({root, child1, child2}) == 3
    assert root_order_id(child1) == root_order_id(child2) == root
    with pytest.raises(ValueError, match="differs from parent"):
        exchange_a.next_child(root, agent_id=11)


def test_remainders_created_on_separate_markets_do_not_clash():
    roots = OwnedOrderIds(owner_id=42)
    root1, root2 = roots.next_root(), roots.next_root()
    exchange_a, exchange_b = OwnedOrderIds(), OwnedOrderIds()
    values = [exchange_a.next_child(root1), exchange_b.next_child(root2)]
    assert len(set(values)) == 2
    assert root_order_id(values[0]) == root1
    assert root_order_id(values[1]) == root2


def test_thread_safe_order_allocation():
    agent = OwnedOrderIds(owner_id=12)

    def allocate(_):
        return [agent.next_root() for _ in range(500)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        chunks = list(pool.map(allocate, range(8)))
    values = [value for chunk in chunks for value in chunk]
    assert len(values) == 4000
    assert len(set(values)) == 4000


def test_separate_process_agents_keep_disjoint_namespace():
    # With per-actor sources, *logical agent ownership*, not process ID,
    # determines the namespace. A worker can move without renumbering IDs.
    ctx = get_context("spawn")
    with ctx.Pool(2) as pool:
        left, right = pool.starmap(_separate_worker, [(40, 4), (41, 4)])
    assert len(set(left + right)) == 8
    assert {order_owner(x) for x in left} == {40}
    assert {order_owner(x) for x in right} == {41}


def test_checkpoint_state_rehydrates_without_reusing_ids():
    source = OwnedOrderIds(owner_id=8)
    root = source.next_root()
    source.next_root()
    child = source.next_child(root)
    restored = loads(dumps(source))
    assert restored.next_root() not in {root, child}
    assert restored.next_child(root) != child
    assert root_order_id(restored.next_child(child)) == root


def test_snapshot_validation_blocks_corrupt_restore():
    source = OwnedOrderIds(owner_id=8)
    root = source.next_root()
    source.next_child(root)
    corrupted = source.snapshot()
    corrupted["children"][root] = 0
    with pytest.raises(ValueError, match="remainder ordinal"):
        OwnedOrderIds.restore(corrupted)


def test_upper_limit_has_no_silent_wraparound():
    owner = OwnedOrderIds(owner_id=MAX_AGENT_ID)
    oid = owner.next_root()
    assert oid <= MAX_SIGNED_BIGINT
    assert order_owner(oid) == MAX_AGENT_ID
    with pytest.raises(ValueError):
        OwnedOrderIds(owner_id=MAX_AGENT_ID + 1)


def test_parallel_actor_orders_are_stable_as_worker_count_changes():
    actors = list(range(20))

    def produce(agent_id):
        source = OwnedOrderIds(owner_id=agent_id)
        return [source.next_root() for _ in range(10)]

    expected = {actor: produce(actor) for actor in actors}
    for workers in (1, 2, 8):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            actual = dict(zip(actors, pool.map(produce, actors)))
        assert actual == expected


def test_scenario_plan_preserves_input_dict_order():
    stock = {"instrument_class": "stock", "agent_groups": {"noise": {"number": 2}}}
    option = {
        "instrument_class": "option",
        "derivatives_config": {"strikes": [100, 120]},
        "agent_groups": {"mm": {"number": 1}},
    }
    plan1 = plan_from_scenario(
        markets={"stock": stock, "option": option}, agents={"global": {"number": 2}}
    )
    plan2 = plan_from_scenario(
        markets={"option": option, "stock": stock}, agents={"global": {"number": 2}}
    )
    assert plan1 != plan2
    assert plan1.id_for("market", market_actor_key("stock")) == 0
    assert len(plan1.markets) == 3
    assert len(plan1.agents) == 6
    assert plan1.id_for("market", market_actor_key("option", strike=120)) == 2
    assert (
        plan1.id_for(
            "agent", agent_actor_key("mm", 0, market_key=market_actor_key("option", strike=120))
        )
        == 3
    )
    assert plan1.id_for("agent", agent_actor_key("global", 1)) >= 0


def test_scenario_plan_rejects_bad_group_counts():
    with pytest.raises(ValueError, match="Invalid actor count"):
        plan_from_scenario(markets={"stock": {"agent_groups": {"noise": {"number": -1}}}})
