"""Compatibility for tests invoking decorated Simulator methods without __init__."""

from types import SimpleNamespace

from marketsim.utils.id_generator import (
    IdGenerator,
    id_generator,
    simulation_ids,
    use_id_generator,
)


def test_uninitialized_simulator_fixture_can_call_wrapped_method():
    class Fixture:
        @simulation_ids
        def run(self):
            return "ok"

    assert Fixture().run() == "ok"
    assert Fixture().run() == "ok"


def test_simple_namespace_fixture_keeps_existing_active_allocator():
    @simulation_ids
    def allocate(self):
        return id_generator.next()

    owner = IdGenerator()
    with use_id_generator(owner):
        assert allocate(SimpleNamespace()) == 0
        assert allocate(SimpleNamespace()) == 1
    assert owner.peek_next_id() == 2


def test_owned_simulator_keeps_isolated_counter():
    @simulation_ids
    def allocate(self):
        return id_generator.next()

    a = SimpleNamespace(id_generator=IdGenerator())
    b = SimpleNamespace(id_generator=IdGenerator())
    assert (allocate(a), allocate(b), allocate(a)) == (0, 0, 1)
    assert a.id_generator.peek_next_id() == 2
    assert b.id_generator.peek_next_id() == 1


def test_owned_context_restored_after_exception():
    import pytest

    @simulation_ids
    def fail(self):
        assert id_generator.next() == 0
        raise RuntimeError("expected")

    outer = IdGenerator()
    with use_id_generator(outer):
        with pytest.raises(RuntimeError, match="expected"):
            fail(SimpleNamespace(id_generator=IdGenerator()))
        assert id_generator.next() == 0
