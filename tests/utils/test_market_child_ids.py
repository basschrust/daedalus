"""Distributed child-ID contract, no database or OS process assumptions."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pickle import dumps, loads

import pytest

from marketsim.utils.distributed_ids import (
    CHILD_FLAG,
    MAX_CHILD_SEQUENCE,
    MAX_MARKET_ID,
    MarketChildIds,
    child_order_parts,
    is_child_order_id,
)
from marketsim.utils.id_generator import IdGenerator


def test_child_ids_are_disjoint_from_root_and_other_markets():
    first = MarketChildIds(0)
    second = MarketChildIds(1)
    values = {first.next_child(), first.next_child(), second.next_child()}
    assert len(values) == 3
    assert all(value >= CHILD_FLAG for value in values)
    assert [child_order_parts(value) for value in sorted(values)] == [(0, 0), (0, 1), (1, 0)]
    assert not is_child_order_id(CHILD_FLAG - 1)


def test_shared_market_allocator_is_thread_safe():
    ids = MarketChildIds(19)

    def allocate(_):
        return [ids.next_child() for _ in range(500)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        batches = list(pool.map(allocate, range(8)))
    values = [value for batch in batches for value in batch]
    assert len(values) == len(set(values)) == 4000
    assert {child_order_parts(value)[1] for value in values} == set(range(4000))


def test_child_id_sequence_is_location_independent_and_checkpointed():
    ids = MarketChildIds(82)
    assert ids.next_child() == MarketChildIds(82).next_child()
    snapshot = ids.snapshot()
    restored = MarketChildIds.restore(snapshot)
    assert restored.next_child() == ids.next_child()
    assert loads(dumps(ids)).next_child() == ids.next_child()


def test_capacity_checks_prevent_silent_wrap_or_namespace_collision():
    with pytest.raises(ValueError):
        MarketChildIds(MAX_MARKET_ID + 1)
    ids = MarketChildIds(MAX_MARKET_ID, next_sequence=MAX_CHILD_SEQUENCE)
    last = ids.next_child()
    assert child_order_parts(last) == (MAX_MARKET_ID, MAX_CHILD_SEQUENCE)
    assert last == (1 << 63) - 1
    with pytest.raises(OverflowError, match="exhausted"):
        ids.next_child()
    with pytest.raises(ValueError):
        MarketChildIds.restore({"market_id": 2, "next_sequence": -1})


def test_legacy_root_allocator_cannot_enter_the_child_namespace():
    legacy = IdGenerator()
    legacy.restore_next_id(CHILD_FLAG - 1)
    assert legacy.next() == CHILD_FLAG - 1
    with pytest.raises(OverflowError):
        legacy.next()


def _process_generate(market_id: int) -> list[int]:
    owner = MarketChildIds(market_id)
    return [owner.next_child() for _ in range(20)]


def test_ids_are_independent_of_process_identity():
    with ProcessPoolExecutor(max_workers=2) as pool:
        a, b = list(pool.map(_process_generate, (7, 7)))
    assert a == b  # identical logical owner and restored initial state
    assert set(a).isdisjoint(_process_generate(8))
