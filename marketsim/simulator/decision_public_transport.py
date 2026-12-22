"""Lossless session-local transport for detached public market observations.

The rolling tapes are immutable and bounded. A single encoded frame is reused
for every worker; each worker reconstructs its own full MarketView mapping.
No mutable market or private participant information enters this cache.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, replace
from typing import Generic, TypeVar

from marketsim.market.market_data.market_view import BarView, MarketView, TradeView

Record = TypeVar("Record", BarView, TradeView)


@dataclass(frozen=True, slots=True)
class TapeDelta(Generic[Record]):
    retained: int
    appended: tuple[Record, ...]


@dataclass(frozen=True, slots=True)
class MarketDelta:
    market: MarketView
    trades: TapeDelta[TradeView]
    bars: TapeDelta[BarView]


@dataclass(frozen=True, slots=True)
class PublicFrame:
    day: int
    tick: int
    previous: tuple[int, int] | None
    markets: tuple[MarketDelta, ...]


class PublicObservationTransport:
    """One bounded cache per coordinator/worker, discarded with the session."""

    def __init__(self) -> None:
        self._previous: dict[int, MarketView] = {}
        self._clock: tuple[int, int] | None = None

    @staticmethod
    def _same_record(left: BarView | TradeView, right: BarView | TradeView) -> bool:
        # Decimal equality alone is insufficient: preserve exponent and signed
        # zero too, so no change in values or their representations is hidden.
        if left is right:
            return True
        if type(left) is not type(right) or left != right:
            return False
        if isinstance(left, TradeView) and isinstance(right, TradeView):
            return left.price.compare_total(right.price) == 0
        if isinstance(left, BarView) and isinstance(right, BarView):
            return (
                left.open.compare_total(right.open) == 0
                and left.high.compare_total(right.high) == 0
                and left.low.compare_total(right.low) == 0
                and left.close.compare_total(right.close) == 0
            )
        return False

    @classmethod
    def _delta(cls, *, old: tuple[Record, ...], new: tuple[Record, ...]) -> TapeDelta[Record]:
        # Retain only an exact old suffix/new prefix. Duplicated trade prints,
        # empty windows, discontinuities and corrections all remain lossless.
        for size in range(min(len(old), len(new)), 0, -1):
            if old[-size:] != new[:size]:
                continue
            if all(cls._same_record(a, b) for a, b in zip(old[-size:], new[:size], strict=True)):
                return TapeDelta(retained=size, appended=new[size:])
        return TapeDelta(retained=0, appended=new)

    def _check_clock(self, *, day: int, tick: int) -> None:
        if self._clock is not None and (day, tick) <= self._clock:
            raise ValueError("Public observation frame clock must advance")

    def encode(self, *, public: dict[int, MarketView], day: int, tick: int) -> bytes:
        self._check_clock(day=day, tick=tick)
        entries = []
        same_session = self._clock is not None and self._clock[0] == day
        for identity, view in public.items():
            if (identity, day, tick) != (view.asset_id, view.day, view.tick):
                raise ValueError("Public observation disagrees with frame identity or clock")
            old = self._previous.get(identity) if same_session else None
            entries.append(
                MarketDelta(
                    market=replace(view, recent_trades=(), recent_bars=()),
                    trades=self._delta(
                        old=old.recent_trades if old else (), new=view.recent_trades
                    ),
                    bars=self._delta(old=old.recent_bars if old else (), new=view.recent_bars),
                )
            )
        frame = PublicFrame(day=day, tick=tick, previous=self._clock, markets=tuple(entries))
        payload = pickle.dumps(frame, protocol=5)
        self._previous = public.copy()
        self._clock = (day, tick)
        return payload

    @staticmethod
    def _restore(
        *, old: tuple[Record, ...], delta: TapeDelta[Record], record_type: type[Record]
    ) -> tuple[Record, ...]:
        if not 0 <= delta.retained <= len(old):
            raise ValueError("Invalid public tape retention")
        if any(type(record) is not record_type for record in delta.appended):
            raise ValueError("Invalid public tape record")
        retained = old[-delta.retained :] if delta.retained else ()
        return retained + delta.appended

    def decode(self, *, payload: bytes | memoryview, day: int, tick: int) -> dict[int, MarketView]:
        self._check_clock(day=day, tick=tick)
        frame = pickle.loads(payload)
        if (
            type(frame) is not PublicFrame
            or (frame.day, frame.tick) != (day, tick)
            or frame.previous != self._clock
        ):
            raise ValueError("Public observation frame disagrees with worker clock")
        same_session = self._clock is not None and self._clock[0] == day
        public = {}
        for entry in frame.markets:
            view = entry.market
            identity = view.asset_id
            if (
                identity in public
                or (view.day, view.tick) != (day, tick)
                or view.recent_trades
                or view.recent_bars
            ):
                raise ValueError("Invalid public observation frame market")
            old = self._previous.get(identity) if same_session else None
            public[identity] = replace(
                view,
                recent_trades=self._restore(
                    old=old.recent_trades if old else (), delta=entry.trades, record_type=TradeView
                ),
                recent_bars=self._restore(
                    old=old.recent_bars if old else (), delta=entry.bars, record_type=BarView
                ),
            )
        self._previous = public.copy()
        self._clock = (day, tick)
        return public
