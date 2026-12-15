"""Simulation-local ID allocator regressions; no database required."""

from concurrent.futures import ThreadPoolExecutor
from random import getstate
from types import SimpleNamespace

import pytest

from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.simulator import checkpoint
from marketsim.utils.id_generator import (
    IdGenerator,
    id_generator,
    initialize_simulation_ids,
    simulation_ids,
    use_id_generator,
)


def test_ids_are_independent_across_simulations_even_when_interleaved():
    a, b = IdGenerator(), IdGenerator()
    with use_id_generator(a):
        assert id_generator.next() == 0
        with use_id_generator(b):
            assert id_generator.next() == 0
            assert id_generator.next() == 1
        assert id_generator.next() == 1
    assert a.peek_next_id() == b.peek_next_id() == 2


def test_order_creation_uses_active_simulation_allocator():
    def make_order():
        return Order(
            price=Price(100),
            order_type=1,
            quantity=1,
            agent_id=0,
            day=0,
            time=0,
            asset_id=0,
        )

    a, b = IdGenerator(), IdGenerator()
    with use_id_generator(a):
        first = make_order()
        with use_id_generator(b):
            second = make_order()
        third = make_order()
    assert first.order_id == second.order_id
    assert third.order_id == first.order_id + 1


def test_context_is_restored_on_exception():
    a, b = IdGenerator(), IdGenerator()
    with use_id_generator(a):
        with pytest.raises(RuntimeError, match="test"):
            with use_id_generator(b):
                assert id_generator.next() == 0
                raise RuntimeError("test")
        assert id_generator.next() == 0


def test_threaded_simulations_own_disjoint_counters():
    def worker(count):
        owner = IdGenerator()
        with use_id_generator(owner):
            values = [id_generator.next() for _ in range(count)]
        return values, owner.peek_next_id()

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(worker, 250) for _ in range(3)]
    for result in futures:
        assert result.result() == (list(range(250)), 250)


def test_simulator_decorators_preserve_signatures_and_scope():
    class Dummy:
        @initialize_simulation_ids
        def __init__(self):
            self.initial = id_generator.next()

        @simulation_ids
        def add(self):
            return id_generator.next()

    a, b = Dummy(), Dummy()
    assert a.initial == b.initial == 0
    assert (a.add(), b.add(), a.add()) == (1, 1, 2)


def test_checkpoint_records_and_restores_only_owner_state():
    a = SimpleNamespace(id_generator=IdGenerator())
    a.id_generator.next()
    before_global = getstate()
    before_fallback = id_generator.peek_next_id()
    saved = checkpoint._save_random_state(a)
    assert saved == {"simulator_ids": a.id_generator.snapshot()}
    checkpoint._restore_random_state(saved, a)
    assert getstate() == before_global
    assert id_generator.peek_next_id() == before_fallback
    a.id_generator.next()
    with pytest.raises(checkpoint.CheckpointError, match="allocator"):
        checkpoint._restore_random_state(saved, a)
