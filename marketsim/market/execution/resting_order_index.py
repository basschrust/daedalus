"""Mutation-driven owner/root lookup for an exchange's live resting orders."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from marketsim.market.fourheap.order import Order


class RestingOrderIndex:
    """Derived membership only; the book remains the source of order values.

    One index per unmatched side. Usually a root has exactly one live ID;
    store that integer directly instead of allocating a container per order.
    Preserve all IDs if a malformed book contains multiple live remainders,
    so the command policy can still detect the violation.
    Unlike the observation journal, this index is current after EVERY mutation.
    """

    def __init__(self) -> None:
        self._owners: dict[int, dict[int, int | tuple[int, ...]]] = {}

    def add(self, order: Order) -> None:
        roots = self._owners.setdefault(order.agent_id, {})
        root, identity = order.root_order_id, order.order_id
        existing = roots.get(root)
        if existing is None:
            roots[root] = identity
        elif isinstance(existing, int):
            if existing != identity:
                roots[root] = (existing, identity)
        elif identity not in existing:
            roots[root] = (*existing, identity)

    def remove(self, order: Order) -> None:
        roots = self._owners[order.agent_id]
        root, identity = order.root_order_id, order.order_id
        existing = roots[root]
        if isinstance(existing, int):
            if existing != identity:
                raise AssertionError("Resting index membership disagrees")
            del roots[root]
        else:
            if identity not in existing:
                raise AssertionError("Resting index membership disagrees")
            remaining = tuple(item for item in existing if item != identity)
            roots[root] = remaining[0] if len(remaining) == 1 else remaining
        if not roots:
            del self._owners[order.agent_id]

    def clear(self) -> None:
        self._owners.clear()

    def order_ids(
        self, *, agent_id: int, root_order_ids: tuple[int, ...] | None = None
    ) -> Iterator[int]:
        """Resolve only requested roots, or all live roots of one owner.

        Traversal is not a priority sequence. The command policy explicitly
        sorts bulk cancellations by live ID before mutating the book.
        """
        roots = self._owners.get(agent_id)
        if roots is None:
            return
        selected = (
            roots.values()
            if root_order_ids is None
            else (roots.get(root) for root in root_order_ids)
        )
        for identities in selected:
            if isinstance(identities, int):
                yield identities
            elif identities is not None:
                yield from identities
