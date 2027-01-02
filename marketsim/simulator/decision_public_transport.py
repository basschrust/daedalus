"""Lossless session-local transport for detached public market observations.

The rolling tapes are immutable and bounded. A single encoded frame is reused
for every worker; each worker reconstructs its own full MarketView mapping.
No mutable market or private participant information enters this cache.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from decimal import Decimal
from typing import Generic, TypeVar

from marketsim.market.market_data.market_view import (
    BarView,
    IndexComponentView,
    InstrumentView,
    MarketView,
    TradeView,
)
from marketsim.market.market_data.order_book_view import OrderBookView, PriceLevel
from marketsim.market.market_data.order_flow_view import HBLBeliefView
from marketsim.simulator.decision_shared_inputs import SharedAssetInput, SharedDecisionInputs
from marketsim.simulator.observation_pickle import ObservationPickle

Record = TypeVar("Record", BarView, TradeView)


@dataclass(frozen=True, slots=True)
class TapeDelta(Generic[Record]):
    retained: int
    appended: tuple[Record, ...]


@dataclass(frozen=True, slots=True)
class RetainedLevels:
    """One contiguous range of immutable levels in the preceding side."""

    start: int
    count: int


@dataclass(frozen=True, slots=True)
class MarketDelta:
    """One market's public state, relative to the preceding session-local frame.

    The frame carries the clock once. None for instrument or a book side
    means retain the previous value. An empty side explicitly clears it.
    Integer and range entries refer to exact immutable levels in the old
    side; all others are newly published levels, in current price priority order.
    """

    asset_id: int
    instrument: InstrumentView | None
    status: str
    last_traded_price: Decimal
    reference_price: Decimal
    theoretical_price: Decimal | None
    bids: tuple[int | RetainedLevels | PriceLevel, ...] | None
    asks: tuple[int | RetainedLevels | PriceLevel, ...] | None
    trades: TapeDelta[TradeView]
    bars: TapeDelta[BarView]


@dataclass(frozen=True, slots=True)
class PublicFrame:
    day: int
    tick: int
    previous: tuple[int, int] | None
    markets: tuple[MarketDelta, ...]
    # Current tick only; never part of the rolling market-view delta cache.
    shared_inputs: tuple[SharedAssetInput, ...] = ()


class PublicObservationTransport:
    """One bounded cache per coordinator/worker, discarded with the session."""

    # Only public DTOs and wire records are registered here. Strategy-specific
    # value internals (e.g. HBL belief indexes) retain standard pickle semantics;
    # importing the transport must not import any agent implementation.
    _CODEC = ObservationPickle(
        record_types=(
            PublicFrame,
            MarketDelta,
            TapeDelta,
            RetainedLevels,
            InstrumentView,
            IndexComponentView,
            PriceLevel,
            TradeView,
            BarView,
            HBLBeliefView,
        )
    )

    def __init__(self) -> None:
        self._previous: dict[int, MarketView] = {}
        self._clock: tuple[int, int] | None = None

    @classmethod
    def _same_value(cls, left: object, right: object) -> bool:
        # Metadata is small, but includes exact Decimal values and index
        # component records. Inspect every field without numeric coercion.
        if left is right:
            return True
        kind = type(left)
        if kind is not type(right):
            return False
        if isinstance(left, Decimal):
            return left.compare_total(right) == 0
        if kind is tuple:
            return len(left) == len(right) and all(
                cls._same_value(a, b) for a, b in zip(left, right, strict=True)
            )
        if kind in (InstrumentView, IndexComponentView):
            return all(
                cls._same_value(getattr(left, name), getattr(right, name))
                for name in kind.__match_args__
            )
        return left == right

    @classmethod
    def _same_record(cls, left: BarView | TradeView, right: BarView | TradeView) -> bool:
        if left is right:
            return True
        if type(left) is not type(right):
            return False
        if isinstance(left, TradeView) and isinstance(right, TradeView):
            return (
                cls._same_value(left.day, right.day)
                and cls._same_value(left.tick, right.tick)
                and cls._same_value(left.quantity, right.quantity)
                and cls._same_value(left.price, right.price)
            )
        if isinstance(left, BarView) and isinstance(right, BarView):
            return (
                cls._same_value(left.tick, right.tick)
                and cls._same_value(left.volume, right.volume)
                and cls._same_value(left.open, right.open)
                and cls._same_value(left.high, right.high)
                and cls._same_value(left.low, right.low)
                and cls._same_value(left.close, right.close)
            )
        return False

    @classmethod
    def _delta(cls, *, old: tuple[Record, ...], new: tuple[Record, ...]) -> TapeDelta[Record]:
        # Retain only an exact old suffix/new prefix. Try the longest first,
        # without repeatedly slicing and comparing whole candidate tuples.
        # Duplicate prints, corrections and discontinuous windows are valid.
        if old is new:
            return TapeDelta(retained=len(old), appended=())
        if not old or not new:
            return TapeDelta(retained=0, appended=new)
        for size in range(min(len(old), len(new)), 0, -1):
            start = len(old) - size
            if old[start].tick != new[0].tick or not cls._same_record(old[start], new[0]):
                continue
            for offset in range(1, size):
                before, after = old[start + offset], new[offset]
                if before is not after and not cls._same_record(before, after):
                    break
            else:
                return TapeDelta(retained=size, appended=new[size:])
        return TapeDelta(retained=0, appended=new)

    @staticmethod
    def _side_delta(
        *, old: tuple[PriceLevel, ...] | None, new: tuple[PriceLevel, ...]
    ) -> tuple[int | RetainedLevels | PriceLevel, ...] | None:
        if old is None:
            return new
        if old is new:
            return None
        if not old or not new:
            return new
        # The publisher has already proved that reused records match the
        # current aggregate depth exactly. Identity is sufficient here, even
        # after a level changes rank; new objects are always sent literally.
        # Consume a reference at most once (also safe for standalone DTOs).
        indices = {id(level): index for index, level in enumerate(old)}
        parts: list[int | RetainedLevels | PriceLevel] = []
        start, count = 0, 0
        for level in new:
            index = indices.pop(id(level), None)
            if index is not None and count and index == start + count:
                count += 1
                continue
            if count:
                # Short runs use individual indices: the extra range record
                # would cost more to pickle. Long runs avoid per-level references.
                if count < 5:
                    parts.extend(range(start, start + count))
                else:
                    parts.append(RetainedLevels(start, count))
                count = 0
            if index is None:
                parts.append(level)
            else:
                start, count = index, 1
        if count < 5:
            parts.extend(range(start, start + count))
        else:
            parts.append(RetainedLevels(start, count))
        return tuple(parts)

    def _check_clock(self, *, day: int, tick: int) -> None:
        if self._clock is not None and (day, tick) <= self._clock:
            raise ValueError("Public observation frame clock must advance")

    def encode(
        self,
        *,
        public: dict[int, MarketView],
        day: int,
        tick: int,
        shared_inputs: tuple[SharedAssetInput, ...] = (),
    ) -> bytes:
        self._check_clock(day=day, tick=tick)
        SharedDecisionInputs.require_catalog(shared_inputs, public=public, day=day, tick=tick)
        entries = []
        same_session = self._clock is not None and self._clock[0] == day
        for identity, view in public.items():
            if (identity, day, tick) != (view.asset_id, view.day, view.tick):
                raise ValueError("Public observation disagrees with frame identity or clock")
            old = self._previous.get(identity) if same_session else None
            entries.append(
                MarketDelta(
                    asset_id=identity,
                    instrument=(
                        None
                        if old is not None and self._same_value(old.instrument, view.instrument)
                        else view.instrument
                    ),
                    status=view.status,
                    last_traded_price=view.last_traded_price,
                    reference_price=view.reference_price,
                    theoretical_price=view.theoretical_price,
                    bids=self._side_delta(
                        old=old.order_book.bids if old is not None else None,
                        new=view.order_book.bids,
                    ),
                    asks=self._side_delta(
                        old=old.order_book.asks if old is not None else None,
                        new=view.order_book.asks,
                    ),
                    trades=self._delta(
                        old=old.recent_trades if old else (), new=view.recent_trades
                    ),
                    bars=self._delta(old=old.recent_bars if old else (), new=view.recent_bars),
                )
            )
        frame = PublicFrame(
            day=day,
            tick=tick,
            previous=self._clock,
            markets=tuple(entries),
            shared_inputs=shared_inputs,
        )
        payload = self._CODEC.encode(value=frame)
        self._previous = public.copy()
        self._clock = (day, tick)
        return payload

    @staticmethod
    def _restore(
        *, old: tuple[Record, ...], delta: TapeDelta[Record], record_type: type[Record]
    ) -> tuple[Record, ...]:
        if (
            type(delta) is not TapeDelta
            or type(delta.retained) is not int
            or not 0 <= delta.retained <= len(old)
        ):
            raise ValueError("Invalid public tape retention")
        if type(delta.appended) is not tuple or any(
            type(record) is not record_type for record in delta.appended
        ):
            raise ValueError("Invalid public tape record")
        if delta.retained == len(old) and not delta.appended:
            return old
        retained = old[-delta.retained :] if delta.retained else ()
        return retained + delta.appended

    @staticmethod
    def _restore_side(
        *,
        old: tuple[PriceLevel, ...] | None,
        parts: tuple[int | RetainedLevels | PriceLevel, ...] | None,
    ) -> tuple[PriceLevel, ...]:
        if parts is None:
            if old is None:
                raise ValueError("Public book requires a full initial side")
            return old
        if type(parts) is not tuple:
            raise ValueError("Invalid public book side")
        result = []
        used = set()
        for part in parts:
            if type(part) is PriceLevel:
                result.append(part)
            elif (
                type(part) is int and old is not None and 0 <= part < len(old) and part not in used
            ):
                used.add(part)
                result.append(old[part])
            elif type(part) is RetainedLevels:
                if (
                    old is None
                    or type(part.start) is not int
                    or type(part.count) is not int
                    or part.start < 0
                    or part.count <= 0
                    or part.start + part.count > len(old)
                ):
                    raise ValueError("Invalid public price level range")
                indices = range(part.start, part.start + part.count)
                if used.intersection(indices):
                    raise ValueError("Duplicate public price level reference")
                used.update(indices)
                result.extend(old[part.start : part.start + part.count])
            else:
                raise ValueError("Invalid or duplicate public price level reference")
        return tuple(result) if used else parts

    def decode(self, *, payload: bytes | memoryview, day: int, tick: int) -> dict[int, MarketView]:
        public, _ = self.decode_with_shared(payload=payload, day=day, tick=tick)
        return public

    def decode_with_shared(
        self, *, payload: bytes | memoryview, day: int, tick: int
    ) -> tuple[dict[int, MarketView], tuple[SharedAssetInput, ...]]:
        """Return the public market mapping and this tick's separate input catalog."""
        self._check_clock(day=day, tick=tick)
        frame = pickle.loads(payload)
        if (
            type(frame) is not PublicFrame
            or (frame.day, frame.tick) != (day, tick)
            or frame.previous != self._clock
            or type(frame.markets) is not tuple
        ):
            raise ValueError("Public observation frame disagrees with worker clock")
        same_session = self._clock is not None and self._clock[0] == day
        public = {}
        for entry in frame.markets:
            if type(entry) is not MarketDelta or type(entry.asset_id) is not int:
                raise ValueError("Invalid public observation frame market")
            identity = entry.asset_id
            if identity in public:
                raise ValueError("Invalid public observation frame market")
            old = self._previous.get(identity) if same_session else None
            instrument = (
                entry.instrument
                if entry.instrument is not None
                else (old.instrument if old is not None else None)
            )
            if type(instrument) is not InstrumentView or instrument.asset_id != identity:
                raise ValueError("Invalid public instrument reference")
            bids = self._restore_side(
                old=old.order_book.bids if old is not None else None, parts=entry.bids
            )
            asks = self._restore_side(
                old=old.order_book.asks if old is not None else None, parts=entry.asks
            )
            book = (
                old.order_book
                if old is not None and bids is old.order_book.bids and asks is old.order_book.asks
                else OrderBookView(bids=bids, asks=asks)
            )
            public[identity] = MarketView(
                instrument=instrument,
                day=day,
                tick=tick,
                status=entry.status,
                last_traded_price=entry.last_traded_price,
                reference_price=entry.reference_price,
                order_book=book,
                recent_trades=self._restore(
                    old=old.recent_trades if old else (), delta=entry.trades, record_type=TradeView
                ),
                recent_bars=self._restore(
                    old=old.recent_bars if old else (), delta=entry.bars, record_type=BarView
                ),
                theoretical_price=entry.theoretical_price,
            )
        SharedDecisionInputs.require_catalog(frame.shared_inputs, public=public, day=day, tick=tick)
        self._previous = public.copy()
        self._clock = (day, tick)
        return public, frame.shared_inputs
