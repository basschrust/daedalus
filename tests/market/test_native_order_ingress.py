"""Fixed-layout ingress and snapshot checks, with no Rust installation required."""

from __future__ import annotations

import random
from decimal import Context, Decimal, localcontext

import pytest

from marketsim.market.execution.native_matching import NativeOrderCodec, _OrderSnapshot
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.native.numeric import NumericBatch
from marketsim.utils.distributed_ids import CHILD_FLAG, MAX_SIGNED_BIGINT


class IntSubclass(int):
    pass


class UnexpectedEquality:
    def __eq__(self, other: object) -> bool:
        raise AssertionError("Unvalidated objects must not participate in wire equality")


@pytest.fixture
def order() -> Order:
    return Order(
        asset_id=7,
        agent_id=1,
        order_id=(1 << 53) + 1,
        order_type=1,
        quantity=1,
        price=Price(Decimal("100.01")),
        day=0,
        time=0,
        seq_num=1,
    )


def test_ingress_does_not_construct_generic_numeric_batch(
    order: Order, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(self: NumericBatch) -> None:
        raise AssertionError("Redundant generic scalar encoding")

    monkeypatch.setattr(NumericBatch, "to_wire", forbidden)
    assert NativeOrderCodec.encode(order) == (
        7,
        1,
        (1 << 53) + 1,
        (1 << 53) + 1,
        None,
        1,
        1,
        10001,
        0,
        0,
        None,
        1,
    )


def test_exact_wire_against_independent_scalar_contract() -> None:
    rng = random.Random(645)  # Test data only; never a simulation RNG stream.
    for index in range(512):
        root = rng.randrange(CHILD_FLAG)
        child = bool(index % 2)
        identity = rng.randrange(CHILD_FLAG, MAX_SIGNED_BIGINT + 1) if child else root
        # The extreme cents and quantity values are representable without float.
        cents = (1, 10_000_000_000)[index] if index < 2 else rng.randrange(1, 10_000_000_001)
        quantity = MAX_SIGNED_BIGINT if index == 0 else rng.randrange(1, MAX_SIGNED_BIGINT)
        price = Price(Decimal(f"{cents // 100}.{cents % 100:02d}"))
        order = Order(
            asset_id=rng.randrange(MAX_SIGNED_BIGINT + 1),
            agent_id=rng.randrange(MAX_SIGNED_BIGINT + 1),
            order_id=identity,
            root_order_id=root,
            parent_id=root if child else None,
            order_type=rng.choice((-1, 1)),
            quantity=quantity,
            price=price,
            day=rng.randrange(MAX_SIGNED_BIGINT + 1),
            time=rng.randrange(MAX_SIGNED_BIGINT + 1),
            valid_until=None if index % 3 else MAX_SIGNED_BIGINT,
            seq_num=None if index % 5 else MAX_SIGNED_BIGINT,
        )
        ids, integers, _, _ = NumericBatch(
            ids=(
                order.asset_id,
                order.agent_id,
                identity,
                root,
                order.parent_id,
                order.day,
                order.time,
                order.valid_until,
                order.seq_num,
            ),
            integers=(order.order_type, quantity, cents),
        ).to_wire()
        expected = (*ids[:5], *integers, *ids[5:])
        # Verify the codec itself does not depend on the ambient context. Book
        # creation still enforces the unchanged, stricter context guard.
        with localcontext(Context(prec=2, Emin=-2, Emax=2)) as context:
            assert NativeOrderCodec.encode(order) == expected
            assert not any(context.flags.values())


@pytest.mark.parametrize(
    "field",
    [
        "asset_id",
        "agent_id",
        "order_id",
        "root_order_id",
        "day",
        "time",
        "parent_id",
        "valid_until",
        "seq_num",
    ],
)
@pytest.mark.parametrize(
    ("value", "error"),
    [
        (True, TypeError),
        (1.0, TypeError),
        (IntSubclass(1), TypeError),
        (-1, OverflowError),
        (1 << 63, OverflowError),
    ],
)
def test_identifier_validation(
    order: Order, field: str, value: object, error: type[Exception]
) -> None:
    setattr(order, field, value)
    with pytest.raises(error):
        NativeOrderCodec.encode(order)


@pytest.mark.parametrize(
    "field", ["asset_id", "agent_id", "order_id", "root_order_id", "day", "time"]
)
def test_required_identity(order: Order, field: str) -> None:
    setattr(order, field, None)
    with pytest.raises(ValueError, match="complete order identity"):
        NativeOrderCodec.encode(order)


@pytest.mark.parametrize("field", ["order_type", "quantity"])
@pytest.mark.parametrize(
    ("value", "error"),
    [
        (True, TypeError),
        (1.0, TypeError),
        (IntSubclass(1), TypeError),
        (None, TypeError),
        (-(1 << 63) - 1, OverflowError),
        (1 << 63, OverflowError),
        (0, ValueError),
    ],
)
def test_signed_field_validation(
    order: Order, field: str, value: object, error: type[Exception]
) -> None:
    setattr(order, field, value)
    with pytest.raises(error):
        NativeOrderCodec.encode(order)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("root_order_id", CHILD_FLAG),
        ("root_order_id", 9),
        ("parent_id", (1 << 53) + 1),
        ("seq_num", 0),
        ("order_type", 2),
        ("quantity", -1),
    ],
)
def test_invalid_order_semantics(order: Order, field: str, value: int) -> None:
    setattr(order, field, value)
    with pytest.raises(ValueError):
        NativeOrderCodec.encode(order)


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ("0.00", ValueError),
        ("-0.00", ValueError),
        ("-0.01", ValueError),
        ("1.001", ValueError),
        ("1", ValueError),
        ("NaN", ValueError),
        ("Infinity", ValueError),
        ("100000000.01", ValueError),
        ("92233720368547758.08", OverflowError),
        ("1" + "0" * 25 + ".00", OverflowError),
    ],
)
def test_invalid_price_coefficient(order: Order, raw: str, error: type[Exception]) -> None:
    # Bypass Price.__new__ deliberately to simulate corrupt ingress. The
    # native codec must not round, coerce or silently repair these prices.
    order.price = Decimal.__new__(Price, raw)
    with pytest.raises(error):
        NativeOrderCodec.encode(order)


@pytest.mark.parametrize("field", ["executed_price", "matched_with"])
def test_previously_matched_order_rejected(order: Order, field: str) -> None:
    snapshot = _OrderSnapshot.capture(order)
    setattr(order, field, 1)
    with pytest.raises(AssertionError, match="Previously matched"):
        NativeOrderCodec.encode(order)
    with pytest.raises(AssertionError, match="Previously matched"):
        snapshot.require_current(order)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("asset_id", 8),
        ("agent_id", True),
        ("order_id", (1 << 53) + 2),
        ("root_order_id", (1 << 53) + 2),
        ("parent_id", 0),
        ("order_type", 1.0),
        ("quantity", IntSubclass(1)),
        ("day", False),
        ("time", 1),
        ("valid_until", 0),
        ("seq_num", None),
        ("quantity", UnexpectedEquality()),
    ],
)
def test_snapshot_rejects_all_changed_scalar_fields(
    order: Order, field: str, value: object
) -> None:
    snapshot = _OrderSnapshot.capture(order)
    setattr(order, field, value)
    with pytest.raises(RuntimeError, match="fields changed"):
        snapshot.require_current(order)


def test_snapshot_allows_separately_constructed_equal_values(order: Order) -> None:
    snapshot = _OrderSnapshot.capture(order)
    order.order_id = int(str(order.order_id))
    order.root_order_id = int(str(order.root_order_id))
    order.price = Price(Decimal("100.01"))
    assert order.order_id is not snapshot.wire[2]
    assert order.price is not snapshot.price
    snapshot.require_current(order)


@pytest.mark.parametrize(
    "price", [Decimal("100.01"), Price(Decimal("100.02")), Decimal.__new__(Price, "100.010")]
)
def test_snapshot_rejects_changed_price_or_representation(order: Order, price: Decimal) -> None:
    snapshot = _OrderSnapshot.capture(order)
    order.price = price
    with pytest.raises(RuntimeError, match="price changed"):
        snapshot.require_current(order)
