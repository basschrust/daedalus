"""Public and private observation serialization must remain exactly lossless."""

import copyreg
import pickle
from dataclasses import replace
from decimal import Decimal
from operator import attrgetter
from random import Random

import pytest

from marketsim.agent.helpers.hbl_belief import HistoricalBelief
from marketsim.market.market_data.market_view import IndexComponentView
from marketsim.market.market_data.order_book_view import OrderBookView, PriceLevel
from marketsim.market.market_data.order_flow_view import HBLBeliefView
from marketsim.simulator.decision_private_transport import (
    PrivateObservationTransport,
    RecordDelta,
    SequenceDelta,
)
from marketsim.simulator.decision_public_transport import (
    PublicObservationTransport,
    RetainedLevels,
)
from marketsim.simulator.decision_request_codec import DecisionRequestCodec
from tests.agent.test_hbl_belief_optimization import make_flow
from tests.simulator.test_decision_private_transport import (
    ReferenceComparison,
    participant,
)
from tests.simulator.test_decision_public_transport import bar, trade, view


def test_compact_public_records_preserve_exact_values_and_pickle_scope() -> None:
    initial = view(asset_id=7, tick=20)
    initial = replace(
        initial,
        instrument=replace(
            initial.instrument,
            multiplier=Decimal("10.00"),
            components=(IndexComponentView(9, Decimal("0.5000")),),
        ),
        order_book=OrderBookView(
            bids=(PriceLevel(Decimal("9.00"), 10, 1),),
            asks=(PriceLevel(Decimal("10.000"), 2, 1),),
        ),
        reference_price=Decimal("-0.00"),
        theoretical_price=Decimal("NaN17"),
        recent_bars=(bar(tick=19, price="10.00"),),
        recent_trades=(trade(tick=19, price="10.000"),),
    )
    flow = make_flow(2)
    belief = HistoricalBelief(flow, grace_period=2.5)
    catalog = (HBLBeliefView(7, 0, 20, 0, 25, 25, 2.5, belief),)
    encoder = PublicObservationTransport()
    registered = copyreg.dispatch_table.copy()
    payload = encoder.encode(public={7: initial}, day=0, tick=20, shared_inputs=catalog)
    frame = pickle.loads(payload)
    # The same public frame is decoded from pipe bytes or a shared-memory
    # view; standard pickle restores the original record classes.
    for source in (payload, memoryview(payload), pickle.dumps(frame, protocol=5)):
        actual, shared = PublicObservationTransport().decode_with_shared(
            payload=source, day=0, tick=20
        )
        assert ReferenceComparison._exact_equal(actual[7], initial)
        assert ReferenceComparison._exact_equal(shared, catalog)
    assert copyreg.dispatch_table == registered


def test_retained_depth_runs_compress_and_preserve_rank_and_exact_values() -> None:
    encoder, decoder = PublicObservationTransport(), PublicObservationTransport()
    levels = tuple(PriceLevel(Decimal(f"{200 - i}.00"), 1, 1) for i in range(120))
    initial = replace(view(asset_id=7, tick=0), order_book=OrderBookView(bids=levels))
    old = decoder.decode(payload=encoder.encode(public={7: initial}, day=0, tick=0), day=0, tick=0)[
        7
    ]
    changed = replace(
        initial,
        tick=1,
        order_book=OrderBookView(
            bids=(
                *levels[12:80],
                replace(levels[80], price=Decimal("120.0")),
                *levels[81:],
                levels[2],
                *levels[3:9],
            )
        ),
    )
    payload = encoder.encode(public={7: changed}, day=0, tick=1)
    frame = pickle.loads(payload)
    bits = frame.markets[0].bids
    assert bits is not None
    assert RetainedLevels(12, 68) in bits
    assert RetainedLevels(81, 39) in bits
    # Compare against the previous individual-reference representation
    # with the same market delta and ordinary pickle, not a full snapshot.
    expanded = tuple(
        index
        for part in bits
        for index in (
            range(part.start, part.start + part.count) if type(part) is RetainedLevels else (part,)
        )
    )
    legacy = replace(frame, markets=(replace(frame.markets[0], bids=expanded),))
    assert len(payload) < len(pickle.dumps(legacy, protocol=5))
    actual = decoder.decode(payload=payload, day=0, tick=1)[7]
    assert ReferenceComparison._exact_equal(actual, changed)
    assert actual.order_book.bids[0] is old.order_book.bids[12]
    assert actual.order_book.bids[69] is old.order_book.bids[81]
    assert actual.order_book.bids[68].price.as_tuple() == Decimal("120.0").as_tuple()


@pytest.mark.parametrize(
    "parts",
    [
        (RetainedLevels(-1, 1),),
        (RetainedLevels(0, 0),),
        (RetainedLevels(0, -1),),
        (RetainedLevels(0, 4),),
        (RetainedLevels(True, 1),),
        (RetainedLevels(0, True),),
        (RetainedLevels(0, 1.0),),
        (RetainedLevels(0, 2), RetainedLevels(1, 2)),
        (1, RetainedLevels(0, 2)),
        (RetainedLevels(0, 2), 1),
    ],
)
def test_malformed_depth_range_does_not_advance_clock(parts: tuple) -> None:
    encoder, decoder = PublicObservationTransport(), PublicObservationTransport()
    base = replace(
        view(asset_id=7, tick=0),
        order_book=OrderBookView(bids=tuple(PriceLevel(Decimal(i), 1, 1) for i in (3, 2, 1))),
    )
    decoder.decode(payload=encoder.encode(public={7: base}, day=0, tick=0), day=0, tick=0)
    second = replace(base, tick=1)
    payload = encoder.encode(public={7: second}, day=0, tick=1)
    frame = pickle.loads(payload)
    bad = replace(frame, markets=(replace(frame.markets[0], bids=parts),))
    with pytest.raises(ValueError, match="[Pp]ublic price level"):
        decoder.decode(payload=pickle.dumps(bad, protocol=5), day=0, tick=1)
    assert decoder.decode(payload=payload, day=0, tick=1) == {7: second}


def test_range_requires_preceding_side_and_never_references_other_market() -> None:
    first = view(asset_id=7, tick=0)
    payload = PublicObservationTransport().encode(public={7: first}, day=0, tick=0)
    frame = pickle.loads(payload)
    bad = replace(frame, markets=(replace(frame.markets[0], bids=(RetainedLevels(0, 1),)),))
    decoder = PublicObservationTransport()
    with pytest.raises(ValueError, match="Invalid public price level range"):
        decoder.decode(payload=pickle.dumps(bad, protocol=5), day=0, tick=0)
    assert decoder.decode(payload=payload, day=0, tick=0) == {7: first}
    # A new asset in the next frame may not borrow market 7's prior levels.
    encoder = PublicObservationTransport()
    encoder.encode(public={7: first}, day=0, tick=0)
    other = view(asset_id=8, tick=1)
    payload = encoder.encode(public={8: other}, day=0, tick=1)
    frame = pickle.loads(payload)
    bad = replace(frame, markets=(replace(frame.markets[0], bids=(RetainedLevels(0, 1),)),))
    with pytest.raises(ValueError, match="Invalid public price level range"):
        decoder.decode(payload=pickle.dumps(bad, protocol=5), day=0, tick=1)
    assert decoder.decode(payload=payload, day=0, tick=1) == {8: other}


@pytest.mark.parametrize("seed", range(6))
def test_public_depth_ranges_match_literal_book_for_changes_reordering_and_duplicates(seed: int):
    rng = Random(seed)
    old = tuple(PriceLevel(Decimal(f"{100 - i}.00"), 1, 1) for i in range(20))
    for _ in range(80):
        new = list(old)
        if new:
            index = rng.randrange(len(new))
            new[index] = replace(
                new[index],
                price=Decimal(rng.choice(("10.0", "10.00", "-0.00", "0.00"))),
            )
        if new and rng.randrange(3) == 0:
            new.append(rng.choice(new))
        if new and rng.randrange(3) == 0:
            del new[rng.randrange(len(new))]
        if rng.randrange(4) == 0:
            rng.shuffle(new)
        if rng.randrange(2) == 0:
            new.append(PriceLevel(Decimal("20.00"), 3, 1))
        expected = tuple(new)
        parts = PublicObservationTransport._side_delta(old=old, new=expected)
        actual = PublicObservationTransport._restore_side(old=old, parts=parts)
        assert ReferenceComparison._exact_equal(actual, expected)
        old = expected


@pytest.mark.parametrize("seed", range(8))
def test_private_aligned_prefix_and_keyed_fallback_match_literal_sequence(seed: int) -> None:
    rng = Random(seed)
    base = participant(owner=7).positions[0]
    old = tuple(replace(base, asset_id=i, quantity=i) for i in range(20))
    for _ in range(100):
        new = list(old)
        if new:
            # Materialize equal records, then change an exact representation
            # or quantity in the middle/end of an otherwise aligned prefix.
            new = [replace(record) for record in new]
            index = rng.randrange(len(new))
            new[index] = replace(
                new[index],
                collateral=Decimal(rng.choice(("0.00", "-0.00", "0", "1.00"))),
                quantity=rng.randrange(50),
            )
        if new and rng.randrange(4) == 0:
            new.append(rng.choice(new))  # Duplicate logical key: full replacement.
        if new and rng.randrange(3) == 0:
            del new[rng.randrange(len(new))]
        if rng.randrange(4) == 0:
            rng.shuffle(new)
        if rng.randrange(3) == 0:
            new.append(replace(base, asset_id=rng.randrange(25)))
        expected = tuple(new)
        changed, delta = PrivateObservationTransport._sequence_delta(
            old=old, new=expected, key=attrgetter("asset_id")
        )
        actual = (
            PrivateObservationTransport._apply_sequence(old=old, delta=delta)
            if isinstance(delta, SequenceDelta)
            else delta
        )
        assert ReferenceComparison._exact_equal(actual, expected)
        assert changed is not ReferenceComparison._exact_equal(old, expected)
        old = expected


@pytest.mark.parametrize("name", ["agent_id", "day", "tick", "unknown"])
def test_private_single_reconstruction_preserves_authenticated_clock(name: str) -> None:
    encoder = PrivateObservationTransport(agent_id=7)
    decoder = PrivateObservationTransport(agent_id=7)
    initial = participant(owner=7)
    first = encoder.encode(view=initial, day=0, tick=0)
    decoder.decode(frame=pickle.loads(DecisionRequestCodec.encode(request=first)), day=0, tick=0)
    changed = replace(
        initial,
        tick=1,
        positions=(replace(initial.positions[0], collateral=Decimal("-0.00")),),
        cash_balances=(),
    )
    second = encoder.encode(view=changed, day=0, tick=1)
    invalid = replace(second, delta=RecordDelta(((name, 99),)))
    with pytest.raises(ValueError, match="Invalid or duplicate private observation field"):
        decoder.decode(
            frame=pickle.loads(DecisionRequestCodec.encode(request=invalid)), day=0, tick=1
        )
    actual = decoder.decode(
        frame=pickle.loads(DecisionRequestCodec.encode(request=second)), day=0, tick=1
    )
    assert ReferenceComparison._exact_equal(actual, changed)
