"""Lossless public observation IPC, including rolling/duplicate history."""

from dataclasses import fields, replace
from decimal import Decimal
from pickle import dumps, loads
from random import Random

import pytest

from marketsim.market.market_data.market_view import (
    BarView,
    IndexComponentView,
    InstrumentView,
    MarketView,
    TradeView,
)
from marketsim.market.market_data.order_book_view import OrderBookView, PriceLevel
from marketsim.simulator.decision_public_transport import PublicObservationTransport, TapeDelta
from marketsim.simulator.shared_public_frame import SharedPublicFrameReader, SharedPublicFrameWriter


def bar(*, tick: int, price: str = "10.00") -> BarView:
    value = Decimal(price)
    return BarView(tick, value, value, value, value, tick)


def trade(*, tick: int, price: str = "10.00") -> TradeView:
    return TradeView(0, tick, Decimal(price), 1)


def view(*, asset_id: int, tick: int, day: int = 0) -> MarketView:
    return MarketView(
        instrument=InstrumentView(asset_id, "stock", "test", "T", "PLN", True),
        day=day,
        tick=tick,
        status="active",
        last_traded_price=Decimal("10.00"),
        reference_price=Decimal("10.00"),
        order_book=OrderBookView(bids=(PriceLevel(Decimal("9.00"), 10, 1),)),
    )


def test_public_frames_roundtrip_multiple_workers_and_rolling_tapes() -> None:
    encoder = PublicObservationTransport()
    decoders = [PublicObservationTransport() for _ in range(4)]
    frames = [
        {
            0: replace(
                view(asset_id=0, tick=3),
                recent_bars=(bar(tick=0), bar(tick=1)),
                recent_trades=(trade(tick=1), trade(tick=1), trade(tick=2)),
            ),
            1: view(asset_id=1, tick=3),
        },
        {
            1: view(asset_id=1, tick=4),
            0: replace(
                view(asset_id=0, tick=4),
                recent_bars=(bar(tick=1), bar(tick=2)),
                recent_trades=(trade(tick=1), trade(tick=2), trade(tick=3)),
            ),
        },
        {
            0: replace(
                view(asset_id=0, tick=5),
                recent_bars=(bar(tick=2, price="10.0"),),
                recent_trades=(trade(tick=3, price="10.0"),),
            )
        },
        {0: view(asset_id=0, tick=6), 2: view(asset_id=2, tick=6)},
        {0: view(asset_id=0, tick=0, day=1)},
    ]
    for expected in frames:
        first = next(iter(expected.values()))
        payload = encoder.encode(public=expected, day=first.day, tick=first.tick)
        for decoder in decoders:
            actual = decoder.decode(payload=payload, day=first.day, tick=first.tick)
            assert tuple(actual) == tuple(expected)
            assert actual == expected
            for key, snapshot in actual.items():
                assert repr(snapshot) == repr(expected[key])
            actual.clear()  # Returned mapping does not own the transport cache.


def test_public_delta_reduces_rolling_history_payload() -> None:
    encoder, decoder = PublicObservationTransport(), PublicObservationTransport()
    for tick in (64, 65):
        public = {
            i: replace(
                view(asset_id=i, tick=tick),
                recent_bars=tuple(bar(tick=t) for t in range(tick - 64, tick)),
                recent_trades=tuple(trade(tick=t) for t in range(tick - 64, tick)),
            )
            for i in range(120)
        }
        payload = encoder.encode(public=public, day=0, tick=tick)
        assert decoder.decode(payload=payload, day=0, tick=tick) == public
        if tick == 65:
            # One encoded delta instead of one full pickle per worker.
            assert len(payload) < len(dumps(public, protocol=5)) / 3


def test_public_transport_rejects_missing_frame() -> None:
    encoder, decoder = PublicObservationTransport(), PublicObservationTransport()
    encoder.encode(public={0: view(asset_id=0, tick=0)}, day=0, tick=0)
    payload = encoder.encode(public={0: view(asset_id=0, tick=1)}, day=0, tick=1)
    with pytest.raises(ValueError, match="worker clock"):
        decoder.decode(payload=payload, day=0, tick=1)


def test_shared_and_pipe_decode_identical_values() -> None:
    writer, reader = SharedPublicFrameWriter(), SharedPublicFrameReader()
    encoder = PublicObservationTransport()
    pipe, shared = PublicObservationTransport(), PublicObservationTransport()
    try:
        for tick in range(4):
            expected = {
                0: replace(
                    view(asset_id=0, tick=tick),
                    last_traded_price=Decimal("-0.0000"),
                    recent_bars=(bar(tick=tick, price="10.000"),),
                    recent_trades=tuple(trade(tick=t) for t in range(tick + 1)),
                ),
                1: view(asset_id=1, tick=tick),
            }
            payload = encoder.encode(public=expected, day=0, tick=tick)
            frame = writer.publish(payload=payload, day=0, tick=tick)
            with reader.read(frame=frame, day=0, tick=tick) as borrowed:
                actual = shared.decode(payload=borrowed, day=0, tick=tick)
            reference = pipe.decode(payload=payload, day=0, tick=tick)
            assert repr(actual) == repr(reference) == repr(expected)
            writer.complete(frame=frame)
    finally:
        reader.close()
        writer.close()


def test_tape_alignment_matches_reference_for_duplicates_gaps_and_corrections() -> None:
    random = Random(31)
    for record in (bar, trade):
        examples = tuple(
            record(tick=tick, price=price)
            for tick in range(5)
            for price in ("10.0", "10.00", "-0.00", "0.00")
        )
        for _ in range(200):
            old = tuple(random.choices(examples, k=random.randrange(20)))
            if random.randrange(2):
                new = old[random.randrange(len(old) + 1) :] + tuple(
                    random.choices(examples, k=random.randrange(12))
                )
            else:
                new = tuple(random.choices(examples, k=random.randrange(20)))
            # Independent longest exact suffix/prefix oracle: repr of these
            # finite Decimal DTOs preserves scale, sign and all other fields.
            expected = 0
            for size in range(min(len(old), len(new)), 0, -1):
                if repr(old[-size:]) == repr(new[:size]):
                    expected = size
                    break
            delta = PublicObservationTransport._delta(old=old, new=new)
            assert delta.retained == expected
            assert repr(delta.appended) == repr(new[expected:])


def test_compact_frame_retains_metadata_and_depth_and_sends_exact_changes() -> None:
    encoder, decoder = PublicObservationTransport(), PublicObservationTransport()
    initial = view(asset_id=0, tick=0)
    levels = tuple(PriceLevel(Decimal(i), 10, 1) for i in range(100, 0, -1))
    initial = replace(
        initial,
        instrument=replace(
            initial.instrument,
            multiplier=Decimal("10.00"),
            components=(IndexComponentView(2, Decimal("0.50")),),
        ),
        order_book=OrderBookView(bids=levels, asks=(PriceLevel(Decimal("101"), 5, 1),)),
    )
    first = decoder.decode(
        payload=encoder.encode(public={0: initial}, day=0, tick=0), day=0, tick=0
    )
    # Shift rank, change quantity and precision, remove levels and clear ask.
    changed = replace(
        initial,
        tick=1,
        order_book=OrderBookView(
            bids=(
                PriceLevel(Decimal("101"), 3, 1),
                *levels[:20],
                replace(levels[20], quantity=11),
                replace(levels[21], price=Decimal("79.00")),
                *levels[22:99],
            ),
        ),
        theoretical_price=Decimal("-0.00"),
    )
    payload = encoder.encode(public={0: changed}, day=0, tick=1)
    delta = loads(payload).markets[0]
    assert delta.instrument is None
    assert delta.asks == ()
    assert len(payload) < len(dumps({0: changed}, protocol=5)) / 3
    reconstructed = decoder.decode(payload=payload, day=0, tick=1)
    actual = reconstructed[0]
    assert repr(actual) == repr(changed)
    assert actual.instrument is first[0].instrument
    assert actual.order_book.bids[1] is first[0].order_book.bids[0]
    assert actual.order_book.bids[21].quantity == 11
    assert actual.order_book.bids[22].price.as_tuple() == Decimal("79.00").as_tuple()
    assert actual.theoretical_price.as_tuple() == Decimal("-0.00").as_tuple()

    next_view = replace(
        changed,
        tick=2,
        instrument=replace(changed.instrument, components=(IndexComponentView(2, Decimal("0.5")),)),
        theoretical_price=None,
    )
    payload = encoder.encode(public={0: next_view}, day=0, tick=2)
    delta = loads(payload).markets[0]
    assert delta.instrument is not None
    assert delta.bids is None and delta.asks is None
    actual = decoder.decode(payload=payload, day=0, tick=2)[0]
    assert repr(actual) == repr(next_view)
    assert actual.order_book is reconstructed[0].order_book


@pytest.mark.parametrize(
    "changes",
    [
        {"instrument": None},
        {"bids": None},
        {"asks": (0,)},
        {"bids": (-1,)},
        {"bids": (True,)},
        {"bars": TapeDelta(1, ())},
        {"trades": TapeDelta(False, ())},
    ],
)
def test_initial_frame_cannot_reference_unpublished_values(changes: dict) -> None:
    encoder, decoder = PublicObservationTransport(), PublicObservationTransport()
    expected = view(asset_id=0, tick=0)
    payload = encoder.encode(public={0: expected}, day=0, tick=0)
    frame = loads(payload)
    bad = replace(frame, markets=(replace(frame.markets[0], **changes),))
    with pytest.raises(ValueError):
        decoder.decode(payload=dumps(bad, protocol=5), day=0, tick=0)
    assert decoder.decode(payload=payload, day=0, tick=0) == {0: expected}


def test_invalid_depth_reference_fails_without_advancing_cache() -> None:
    encoder, decoder = PublicObservationTransport(), PublicObservationTransport()
    initial = view(asset_id=0, tick=0)
    decoder.decode(payload=encoder.encode(public={0: initial}, day=0, tick=0), day=0, tick=0)
    second = replace(initial, tick=1)
    payload = encoder.encode(public={0: second}, day=0, tick=1)
    frame = loads(payload)
    for updates in ({"bids": (0, 0)}, {"asks": (7,)}, {"bids": (True,)}, {"asset_id": 2}):
        bad = replace(frame, markets=(replace(frame.markets[0], **updates),))
        with pytest.raises(ValueError):
            decoder.decode(payload=dumps(bad, protocol=5), day=0, tick=1)
    with pytest.raises(ValueError):
        decoder.decode(payload=dumps(replace(frame, markets=frame.markets * 2)), day=0, tick=1)
    assert decoder.decode(payload=payload, day=0, tick=1) == {0: second}


def test_new_session_and_reappearing_market_publish_full_state() -> None:
    encoder, decoder = PublicObservationTransport(), PublicObservationTransport()
    initial = view(asset_id=0, tick=0)
    inputs = (
        {0: initial, 1: view(asset_id=1, tick=0)},
        {1: view(asset_id=1, tick=1)},
        {0: replace(initial, tick=2)},
        {0: replace(initial, day=1, tick=0)},
    )
    for index, expected in enumerate(inputs):
        snapshot = next(iter(expected.values()))
        payload = encoder.encode(public=expected, day=snapshot.day, tick=snapshot.tick)
        if index != 1:
            for entry in loads(payload).markets:
                assert entry.instrument is not None
                assert entry.bids is not None and entry.asks is not None
                assert all(type(part) is PriceLevel for part in (*entry.bids, *entry.asks))
        assert repr(decoder.decode(payload=payload, day=snapshot.day, tick=snapshot.tick)) == repr(
            expected
        )


def test_public_codec_reconstructs_every_market_field() -> None:
    # Keep the explicit internal wire schema in step with the public DTO.
    # Adding a new MarketView field must require an explicit codec decision.
    assert {field.name for field in fields(MarketView)} == {
        "instrument",
        "day",
        "tick",
        "status",
        "last_traded_price",
        "reference_price",
        "order_book",
        "recent_trades",
        "recent_bars",
        "theoretical_price",
    }
    encoder, decoder = PublicObservationTransport(), PublicObservationTransport()
    initial = view(asset_id=0, tick=0)
    decoder.decode(payload=encoder.encode(public={0: initial}, day=0, tick=0), day=0, tick=0)
    second = replace(
        initial,
        tick=1,
        status="expired",
        last_traded_price=Decimal("10.0"),
        reference_price=Decimal("-0.00"),
        order_book=OrderBookView(),
        recent_trades=(trade(tick=0, price="10.000"),),
        recent_bars=(bar(tick=0, price="10.000"),),
        theoretical_price=Decimal("11.000"),
    )
    payload = encoder.encode(public={0: second}, day=0, tick=1)
    assert repr(decoder.decode(payload=payload, day=0, tick=1)) == repr({0: second})
    opened = replace(initial, day=1, tick=0)
    payload = encoder.encode(public={0: opened}, day=1, tick=0)
    frame = loads(payload)
    bad = replace(frame, markets=(replace(frame.markets[0], bids=None),))
    with pytest.raises(ValueError, match="full initial side"):
        decoder.decode(payload=dumps(bad, protocol=5), day=1, tick=0)
    assert repr(decoder.decode(payload=payload, day=1, tick=0)) == repr({0: opened})
