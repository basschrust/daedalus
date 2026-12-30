"""Live exchange command targets must follow mutations, not barrier snapshots."""

from __future__ import annotations

import pickle
from copy import copy
from unittest.mock import patch

import pytest

from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.matching import MatchingBackend, PythonMatchingBackend
from marketsim.market.execution.native_matching import RustMatchingBackend, RustMatchingBook
from marketsim.market.fourheap.exchange_events import (
    CancelAllOrders,
    CancelOrder,
    ExchangeCommandExecutor,
    ModifyOrder,
)
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.native.numeric import NativeNumericBridge
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds


class CommandScenario:
    def __init__(self, backend: MatchingBackend) -> None:
        self.child_ids = MarketChildIds(7)
        self.audit = ExchangeAudit(7, 0)
        self.book = backend.create_book(asset_id=7, child_ids=self.child_ids, audit=self.audit)
        self.book.start_resting_replication()
        self.ids = {owner: OwnedOrderIds(owner_id=owner) for owner in range(1, 21)}

    def insert(
        self,
        owner: int,
        side: int,
        quantity: int = 10,
        tick: int = 0,
        price: int = 100,
        expiry: int | None = None,
    ) -> int:
        root = self.ids[owner].next_root()
        order = Order(
            asset_id=7,
            agent_id=owner,
            order_id=root,
            order_type=side,
            price=Price(price),
            day=0,
            time=tick,
            quantity=quantity,
            seq_num=1,
            valid_until=expiry,
        )
        self.audit.tick = tick
        self.audit.register_submission(order=order)
        self.book.current_arrival_seq = self.audit.record_arrival(order=order, tick=tick)
        self.book.insert(order)
        return root

    def command(self, cls, *, owner: int = 1, tick: int = 3, **kwargs):
        self.audit.tick = tick
        return ExchangeCommandExecutor.apply(
            book=self.book,
            records=self.audit.submitted_records,
            registered_ids=self.ids,
            asset_id=7,
            day=0,
            tick=tick,
            command=cls(
                asset_id=7,
                agent_id=owner,
                day=0,
                time=tick,
                request_id="test",
                **kwargs,
            ),
        )

    def targets(self, owner: int, roots: tuple[int, ...] | None = None):
        return tuple(self.book.resting_orders_for_owner(agent_id=owner, root_order_ids=roots))

    def assert_index(self) -> None:
        live = list(self.book.resting_orders())
        for owner in self.ids:
            expected = {order.order_id: order.quantity for order in live if order.agent_id == owner}
            actual = {order.order_id: order.quantity for order in self.targets(owner)}
            assert actual == expected
            for order in live:
                expected_root = {
                    entry.order_id: entry.quantity
                    for entry in live
                    if entry.agent_id == owner and entry.root_order_id == order.root_order_id
                }
                assert {
                    entry.order_id: entry.quantity
                    for entry in self.targets(owner, (order.root_order_id,))
                } == expected_root


@pytest.fixture(params=["python", "rust"])
def scenario(request) -> CommandScenario:
    if request.param == "rust":
        if NativeNumericBridge.load_optional() is None:
            pytest.skip("Optional native extension is not installed")
        return CommandScenario(RustMatchingBackend())
    return CommandScenario(PythonMatchingBackend())


@pytest.mark.parametrize("side", [1, -1])
def test_root_lookup_tracks_two_partial_fills_without_barrier(scenario, side: int) -> None:
    root = scenario.insert(1, side)
    for tick in (1, 2):
        scenario.insert(2, -side, quantity=2, tick=tick)
        (remainder,) = scenario.targets(1, (root,))
        assert remainder.order_id != root
        assert remainder.root_order_id == root
        assert remainder.quantity == 10 - tick * 2
        assert not scenario.targets(2)
        assert not scenario.targets(2, (root,))
        scenario.assert_index()
    # Matched legs have not yet cleared. Only the latest resting child is live.
    assert remainder.parent_id != root
    with patch.object(scenario.book, "resting_orders", side_effect=AssertionError("full scan")):
        wrong, _ = scenario.command(CancelOrder, owner=2, root_order_id=root)
        assert (wrong.status, wrong.reason) == ("REJECTED", "NO_LIVE_ROOT")
        replacement_root = scenario.ids[1].next_root()
        result, replacement = scenario.command(
            ModifyOrder,
            root_order_id=root,
            replacement_order_id=replacement_root,
            new_total_quantity=9,
        )
        assert (result.status, result.cancelled_order_ids, result.replacement_quantity) == (
            "APPLIED",
            (remainder.order_id,),
            5,
        )
        assert replacement.order_id == replacement_root
        assert not scenario.targets(1, (root,))
        # The replacement is a fresh root only after entering the book.
        assert not scenario.targets(1, (replacement_root,))
        replacement.seq_num = 1
        scenario.book.insert(replacement)
        (live,) = scenario.targets(1, (replacement_root,))
        assert live.quantity == 5
        result, _ = scenario.command(CancelOrder, root_order_id=replacement_root)
        assert result.cancelled_order_ids == (replacement_root,)
        assert not scenario.targets(1)
    scenario.assert_index()


def test_bulk_cancel_preserves_scope_clock_and_sorted_ids(scenario) -> None:
    first = scenario.insert(1, -1, price=102)
    second = scenario.insert(1, 1, price=98)
    excluded = scenario.insert(1, 1, price=97)
    other_root = scenario.insert(2, 1, price=96)
    expired = scenario.insert(1, -1, price=103, expiry=1)
    remaining = scenario.insert(1, -1, price=104, tick=2)
    scenario.book.cancel_outdated_orders(current_time=2)
    assert not scenario.targets(1, (expired,))
    scenario.assert_index()

    with patch.object(scenario.book, "resting_orders", side_effect=AssertionError("full scan")):
        empty, _ = scenario.command(CancelAllOrders, root_order_ids=())
        assert (empty.status, empty.reason) == ("NO_OP", "NO_LIVE_ORDERS")
        result, _ = scenario.command(
            CancelAllOrders,
            root_order_ids=(second, first, second, other_root, remaining),
            resting_before_tick=2,
        )
        assert result.cancelled_order_ids == (first, second)
        assert result.cancelled_quantity == 20
        assert tuple(scenario.audit.cancellations)[-2:] == (first, second)
        assert {order.order_id for order in scenario.targets(1)} == {excluded, remaining}
        assert scenario.targets(2)[0].order_id == other_root
        result, _ = scenario.command(CancelAllOrders)
        assert result.cancelled_order_ids == (excluded, remaining)
    scenario.assert_index()


class NonScanningDict(dict):
    """Fail if command resolution traverses the actual live-order storage."""

    def __iter__(self):
        raise AssertionError("full book iteration")

    def values(self):
        raise AssertionError("full book values scan")

    def items(self):
        raise AssertionError("full book items scan")

    def keys(self):
        raise AssertionError("full book keys scan")


def test_lookup_does_not_copy_unrelated_orders(scenario) -> None:
    for owner in range(2, 21):
        for _ in range(10):
            scenario.insert(owner, 1, price=95)
    root = scenario.insert(1, 1, price=98)
    scenario.insert(1, -1, price=102)
    scenario.insert(1, 1, price=97)
    # The first scoped lookup must not even materialize other roots of this owner.
    # Prohibit both the public scan API and direct traversal of the live dicts.
    native = isinstance(scenario.book, RustMatchingBook)
    if native:
        scenario.book._sides = {
            side: NonScanningDict(orders) for side, orders in scenario.book._sides.items()
        }
    else:
        for queue in (scenario.book.buy_unmatched, scenario.book.sell_unmatched):
            queue.order_dict = NonScanningDict(queue.order_dict)
    with (
        patch.object(scenario.book, "resting_orders", side_effect=AssertionError("full scan")),
        patch("marketsim.market.execution.native_matching.copy", wraps=copy) as copy_order,
    ):
        result, _ = scenario.command(CancelOrder, root_order_id=root)
        assert result.cancelled_order_ids == (root,)
        assert copy_order.call_count == (1 if native else 0)
        if copy_order.call_count:
            assert copy_order.call_args.args[0].order_id == root
        # A second lookup for the same root must not return a stale entry.
        assert not scenario.targets(1, (root,))
        assert len(scenario.targets(1)) == 2
        if native:
            # Mutating a returned value cannot mutate the native projection.
            scenario.targets(1)[0].quantity = 99
            assert all(order.quantity == 10 for order in scenario.targets(1))


def test_unmatched_queue_membership_merge_pop_remove_clear_and_pickle() -> None:
    scenario = CommandScenario(PythonMatchingBackend())
    root = scenario.insert(1, 1, quantity=3)
    queue = scenario.book.buy_unmatched
    order = queue.order_dict[root]
    additional = copy(order)
    additional.quantity = 2
    queue.add_order(additional)
    assert scenario.targets(1)[0].quantity == 5

    # A queue can be serialized independently; rebuild its derived index from
    # the authoritative entries, including the old (pre-index) state layout.
    restored = pickle.loads(pickle.dumps(queue))
    assert tuple(restored.resting_orders_for_owner(agent_id=1))[0].quantity == 5
    assert "_resting_index" not in queue.__getstate__()
    restored.pop_best_order()
    assert not tuple(restored.resting_orders_for_owner(agent_id=1))
    assert queue.contains(root)
    restored = pickle.loads(pickle.dumps(queue))
    restored.remove(root)
    restored.remove(root)
    assert not tuple(restored.resting_orders_for_owner(agent_id=1))
    queue.clear()
    assert not scenario.targets(1)
    scenario.insert(1, 1, price=98)
    assert len(scenario.targets(1)) == 1
    assert scenario.book.sell_matched._resting_index is None


@pytest.mark.parametrize("child_side", [1, -1])
def test_duplicate_live_root_is_not_silently_overwritten(child_side: int) -> None:
    scenario = CommandScenario(PythonMatchingBackend())
    root = scenario.insert(1, 1)
    order = scenario.book.buy_unmatched.order_dict[root]
    # Deliberately malformed fixture: multiple live IDs of one root, either
    # on the same side or across sides. Keep the existing assertion.
    child = order.copy_and_decrease(2, child_ids=scenario.child_ids)
    child.order_type = child_side
    queue = scenario.book.buy_unmatched if child_side == 1 else scenario.book.sell_unmatched
    queue.add_order(child)
    assert len(scenario.targets(1, (root,))) == 2
    with pytest.raises(AssertionError, match="Multiple live remainders"):
        scenario.command(CancelOrder, root_order_id=root)
    assert scenario.book.resting_order_count() == 2
    queue.remove(child.order_id)
    assert [entry.order_id for entry in scenario.targets(1, (root,))] == [root]
