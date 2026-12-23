"""Lossless public observation IPC, including rolling/duplicate history."""

from dataclasses import replace
from decimal import Decimal
from pickle import dumps

import pytest

from marketsim.market.market_data.market_view import BarView, InstrumentView, MarketView, TradeView
from marketsim.market.market_data.order_book_view import OrderBookView, PriceLevel
from marketsim.simulator.decision_public_transport import PublicObservationTransport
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
