"""Counterfactual ID invariance and owner-local order allocation."""

import pickle
from concurrent.futures import ThreadPoolExecutor

import pytest

from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.order import Order
from marketsim.utils.distributed_ids import (
    CHILD_FLAG,
    MAX_AGENT_ID,
    MAX_MARKET_ID,
    MAX_ROOT_ORDINAL,
    OwnedOrderIds,
    child_order_parts,
    order_owner,
)
from marketsim.utils.id_generator import IdGenerator, use_id_generator
from marketsim.utils.seed import derive_seed


def make_order(agent_id, asset_id, *, order_id=None, quantity=10):
    return Order(
        price=100,
        order_type=1,
        quantity=quantity,
        agent_id=agent_id,
        day=0,
        time=1,
        asset_id=asset_id,
        order_id=order_id,
    )


def test_actor_namespaces_do_not_consume_each_other():
    baseline = IdGenerator()
    modified = IdGenerator()
    for i in range(100):
        assert baseline.next_agent() == modified.next_agent() == i
        modified.next_market()
    for i in range(100):
        assert baseline.next_market() == i
    assert baseline.next_market() == modified.next_market() == 100
    assert baseline.next_agent() == modified.next_agent() == 100
    assert derive_seed(17, "agent", 100) == derive_seed(17, "agent", modified.next_agent() - 1)


def test_late_market_id_is_independent_of_agents_and_orders():
    baseline = IdGenerator()
    modified = IdGenerator()
    assert baseline.next_market() == modified.next_market() == 0
    for _ in range(101):
        actor = modified.next_agent()
        for _ in range(7):
            modified.root_ids_for(actor).next_root()
    for _ in range(20):
        modified.child_ids_for(0).next_child()
    assert baseline.next_market() == modified.next_market() == 1
    assert baseline.next_market() == modified.next_market() == 2


def test_root_id_sequences_unchanged_with_additional_agent_and_interleaving():
    def run(extra):
        owner = IdGenerator()
        agents = [owner.root_ids_for(owner.next_agent()) for _ in range(100)]
        manipulator = owner.root_ids_for(owner.next_agent()) if extra else None
        result = {a.owner_id: [] for a in agents}
        for tick in range(10):
            if manipulator is not None:
                for _ in range(19):
                    manipulator.next_root()
            for agent in reversed(agents) if extra else agents:
                result[agent.owner_id].append(agent.next_root())
                if extra:
                    owner.child_ids_for(0).next_child()
        return result

    assert run(False) == run(True)


def test_explicit_agent_order_allocation_does_not_consult_active_context():
    first, second = IdGenerator(), IdGenerator()
    agent = first.root_ids_for(first.next_agent())
    with use_id_generator(second):
        other = second.root_ids_for(second.next_agent())
        assert make_order(0, 0, order_id=agent.next_root()).order_id == other.next_root()
        assert make_order(0, 0, order_id=agent.next_root()).order_id == other.next_root()
    assert first.snapshot()["roots"][0]["next_root"] == 2
    assert second.snapshot()["roots"][0]["next_root"] == 2


def test_direct_order_compatibility_is_also_owner_scoped():
    owner = IdGenerator()
    with use_id_generator(owner):
        first = make_order(0, 0)
        peer = make_order(1, 0)
        second = make_order(0, 1)
        assert order_owner(first.order_id) == 0
        assert order_owner(peer.order_id) == 1
        assert second.order_id == first.order_id + 1
        assert owner.root_ids_for(0).next_root() == second.order_id + 1
    assert owner.peek_next_id() == 0


def test_market_owned_children_never_advance_root_sequence():
    owner = IdGenerator()
    with use_id_generator(owner):
        root = make_order(8, 4)
        child = root.copy_and_decrease(3, child_ids=owner.child_ids_for(4))
        second_child = child.copy_and_decrease(2)
        next_root = make_order(8, 4)
    assert child.parent_id == root.order_id
    assert second_child.parent_id == child.order_id
    assert second_child.root_order_id == root.order_id
    assert child_order_parts(child.order_id) == (4, 0)
    assert child_order_parts(second_child.order_id) == (4, 1)
    assert root.order_id < CHILD_FLAG <= child.order_id
    assert next_root.order_id == root.order_id + 1


def test_checkpoint_preserves_counters_and_shared_allocator_identity():
    owner = IdGenerator()
    agent = owner.root_ids_for(owner.next_agent())
    market = owner.child_ids_for(owner.next_market())
    agent.next_root()
    market.next_child()
    restored, restored_agent, restored_market = pickle.loads(pickle.dumps((owner, agent, market)))
    assert restored.snapshot() == owner.snapshot()
    assert restored.root_ids_for(0) is restored_agent
    assert restored.child_ids_for(0) is restored_market
    assert restored_agent.next_root() == agent.next_root()
    assert restored_market.next_child() == market.next_child()
    assert restored.next_agent() == owner.next_agent()
    assert restored.next_market() == owner.next_market()


def test_fixture_snapshot_restore_continues_all_namespaces():
    owner = IdGenerator()
    owner.next_agent()
    owner.next_market()
    owner.root_ids_for(0).next_root()
    owner.child_ids_for(0).next_child()
    saved = owner.snapshot()
    expected_root = owner.root_ids_for(0).next_root()
    expected_child = owner.child_ids_for(0).next_child()
    owner.next_agent()
    owner.next_market()
    owner.restore_snapshot(saved)
    assert owner.snapshot() == saved
    assert owner.root_ids_for(0).next_root() == expected_root
    assert owner.child_ids_for(0).next_child() == expected_child
    assert owner.next_agent() == owner.next_market() == 1


def test_owner_allocator_thread_safety():
    owner = IdGenerator()
    agent = owner.root_ids_for(owner.next_agent())
    with ThreadPoolExecutor(max_workers=8) as pool:
        orders = list(pool.map(lambda _: agent.next_root(), range(1000)))
    assert sorted(orders) == list(range(min(orders), min(orders) + 1000))


@pytest.mark.parametrize(
    ("field", "method", "maximum"),
    [("next_agent", "next_agent", MAX_AGENT_ID), ("next_market", "next_market", MAX_MARKET_ID)],
)
def test_actor_counters_fail_before_namespace_overflow(field, method, maximum):
    owner = IdGenerator()
    state = owner.snapshot()
    state[field] = maximum
    owner.restore_snapshot(state)
    assert getattr(owner, method)() == maximum
    with pytest.raises(OverflowError):
        getattr(owner, method)()


def test_root_counter_fails_before_namespace_overflow():
    agent = OwnedOrderIds.restore({"owner_id": 0, "next_root": MAX_ROOT_ORDINAL, "children": {}})
    assert order_owner(agent.next_root()) == 0
    with pytest.raises(OverflowError):
        agent.next_root()


def test_event_queue_priorities_remain_stable_with_new_agent():
    def run(extra):
        owner = IdGenerator()
        agents = [owner.root_ids_for(owner.next_agent()) for _ in range(100)]
        if extra:
            agents.append(owner.root_ids_for(owner.next_agent()))
        queue = EventQueue(rand_seed=12345)
        for agent in reversed(agents) if extra else agents:
            order = make_order(agent.owner_id, 0, order_id=agent.next_root())
            queue.schedule_activity(order)
        return [order.order_id for order in queue.get_activities(1) if order.agent_id < 100]

    assert run(False) == run(True)
