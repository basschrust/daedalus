"""Keep the actor-ID foundation compatible with market-owned child IDs."""

import pytest

from marketsim.utils.distributed_ids import (
    CHILD_FLAG,
    MAX_AGENT_ID,
    MAX_ROOT_ORDER_ID,
    MAX_SIGNED_BIGINT,
    MarketChildIds,
    OwnedOrderIds,
    StableIdPlan,
    child_order_parts,
    is_child_order_id,
    order_owner,
    root_order_id,
)


def test_old_and_new_allocation_apis_coexist_without_id_overlap():
    plan = StableIdPlan.build(markets=["stock"], agents=["noise"])
    assert plan.id_for("agent", "noise") == 0
    assert plan.id_for("market", "stock") == 0

    agent = OwnedOrderIds(owner_id=MAX_AGENT_ID)
    root = agent.next_root()
    legacy_child = agent.next_child(root)
    exchange_child = MarketChildIds(0).next_child()

    assert len({root, legacy_child, exchange_child}) == 3
    assert root <= MAX_ROOT_ORDER_ID
    assert legacy_child <= MAX_ROOT_ORDER_ID
    assert exchange_child >= CHILD_FLAG
    assert exchange_child <= MAX_SIGNED_BIGINT
    assert root_order_id(legacy_child) == root
    assert order_owner(legacy_child) == MAX_AGENT_ID
    assert is_child_order_id(exchange_child)
    assert child_order_parts(exchange_child) == (0, 0)


def test_legacy_lineage_decoder_rejects_market_child_ids():
    market_child = MarketChildIds(8).next_child()
    with pytest.raises(ValueError, match="structured"):
        root_order_id(market_child)
    with pytest.raises(ValueError, match="structured"):
        order_owner(market_child)


def test_reserved_child_namespace_rejects_oversize_actor_ids():
    with pytest.raises(ValueError, match="supported agent ID"):
        OwnedOrderIds(owner_id=MAX_AGENT_ID + 1)
