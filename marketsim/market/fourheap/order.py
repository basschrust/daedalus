from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from marketsim.utils.distributed_ids import CHILD_FLAG
from marketsim.utils.id_generator import id_generator

if TYPE_CHECKING:
    from marketsim.market.price import Price
    from marketsim.utils.distributed_ids import MarketChildIds


def validate_price(price: Price) -> None:
    if price <= 0:
        raise ValueError("Price must be greater than 0")


@dataclass
class Order:
    price: Price
    order_type: int
    quantity: int
    agent_id: int
    day: int
    time: int
    order_id: int
    asset_id: int
    executed_price: Price | None = None
    executed_mode: str | None = None
    parent_id: int | None = None
    root_order_id: int = 0
    matched_with: int | None = None
    valid_until: int | None = None
    # 1-based position in the market/day/tick *shuffled* incoming batch.
    # Child remainders inherit the originating arrival position.
    seq_num: int | None = None

    def __init__(
        self,
        *,
        price: Price,
        order_type: int,
        quantity: int,
        agent_id: int,
        day: int,
        time: int,
        asset_id: int,
        parent_id: int | None = None,
        root_order_id: int | None = None,
        order_id: int | None = None,
        matched_with: int | None = None,
        valid_until: int | None = None,
        seq_num: int | None = None,
    ) -> None:
        validate_price(price)
        if order_id is None:
            # Direct construction in standalone fixtures remains supported,
            # but uses the corresponding owner, never a shared order counter.
            # Production agents and matching engines pass IDs explicitly.
            if parent_id is None:
                order_id = id_generator.root_ids_for(agent_id).next_root()
            else:
                order_id = id_generator.child_ids_for(asset_id).next_child()
        if type(order_id) is not int or not 0 <= order_id < 1 << 63:
            raise ValueError("order_id must be a positive signed BIGINT-compatible integer")
        if parent_id is None:
            if order_id >= CHILD_FLAG:
                raise ValueError("A child-namespace ID requires parent_id")
            if root_order_id is not None and root_order_id != order_id:
                raise ValueError("Root order must reference its own order_id")
            root_order_id = order_id
        else:
            if type(parent_id) is not int or parent_id < 0:
                raise ValueError("Invalid parent_id")
            if root_order_id is None:
                # Compatibility for standalone tests manually constructing a
                # first-generation remainder with parent_id alone. Matching
                # always supplies the true root explicitly, including depth>1.
                root_order_id = parent_id
            if type(root_order_id) is not int or not 0 <= root_order_id < CHILD_FLAG:
                raise ValueError("Invalid root_order_id")
            if order_id == parent_id or order_id == root_order_id:
                raise ValueError("Child order ID must differ from parent and root")
        if seq_num is not None and (type(seq_num) is not int or seq_num < 1):
            raise ValueError("seq_num must be a positive queue position")
        self.price = price
        self.order_type = order_type
        self.quantity = quantity
        self.agent_id = agent_id
        self.day = day
        self.time = time
        self.asset_id = asset_id
        self.order_id = order_id
        self.parent_id = parent_id
        self.root_order_id = root_order_id
        self.matched_with = matched_with
        self.valid_until = valid_until
        self.seq_num = seq_num
        self.executed_price = None
        self.executed_mode = None

    def update_quantity_filled(self, quantity: int) -> None:
        self.quantity -= quantity

    def merge_order(self, q_additional: int) -> None:
        self.quantity += q_additional

    def copy_and_decrease(
        self, transact_quantity: int, *, child_ids: MarketChildIds | None = None
    ) -> Order:
        """Split into executed portion (self) and an independently named remainder.

        The production exchange passes its MarketChildIds. Standalone legacy
        fixtures without a matching engine can still call the old signature.
        """
        if not 0 < transact_quantity < self.quantity:
            raise ValueError("Partial fill must be smaller than the order's quantity")
        owner = child_ids if child_ids is not None else id_generator.child_ids_for(self.asset_id)
        child_id = owner.next_child()
        new_order = Order(
            price=self.price,
            order_type=self.order_type,
            quantity=self.quantity - transact_quantity,
            agent_id=self.agent_id,
            day=self.day,
            time=self.time,
            parent_id=self.order_id,
            root_order_id=self.root_order_id,
            order_id=child_id,
            asset_id=self.asset_id,
            valid_until=self.valid_until,
            seq_num=self.seq_num,
        )
        self.update_quantity_filled(self.quantity - transact_quantity)
        return new_order

    def __eq__(self, other: object) -> bool:
        # Mixed exchange batches contain control commands as well as orders.
        # Preserve identity-based equality for legacy order-like objects.
        return self.order_id == getattr(other, "order_id", None)

    def __gt__(self, other: Order) -> bool:
        if self.order_type == -1 and other.order_type == -1:
            return (self.price, self.time) < (other.price, other.time)
        elif self.order_type == 1 and other.order_type == 1:
            return (self.price, -self.time) > (other.price, -other.time)
        elif self.order_type == -1:
            return self.price < other.price
        elif self.order_type == 1:
            return self.price > other.price


@dataclass
class MatchedOrder:
    price: Price
    day: int
    time: int
    order: Order
    volume: int
    cash: Price
    phase: str | None = None
