"""Exchange-side snapshot construction. Not part of the agent read interface."""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal
from typing import TYPE_CHECKING

from marketsim.market.market_data.market_view import (
    BarView,
    IndexComponentView,
    InstrumentView,
    MarketView,
    TradeView,
)
from marketsim.market.market_data.order_book_view import OrderBookView, PriceLevel
from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from marketsim.market.fourheap.order import Order
    from marketsim.market.instruments.security import Security


class MarketViewPublisher:
    """Capture one detached view per market, after preparation and before decisions.

    History is bounded independently of session length. The full resting book
    is aggregated by price; the EventQueue is deliberately never inspected.
    """

    RECENT_TRADE_LIMIT = 64
    RECENT_BAR_LIMIT = 64

    @classmethod
    def capture(
        cls, market: Security, *, day: int, tick: int, previous: MarketView | None = None
    ) -> MarketView:
        context = TickContext.require(TickPhase.PREPARATION, asset_id=market.asset_id, tick=tick)
        if context is not None and context.day != day:
            raise RuntimeError("Snapshot day disagrees with the managed tick")
        active = market.status == "active"
        if active and market.current_day != day:
            raise RuntimeError("Snapshot day disagrees with the market session")
        # A previous published snapshot is only a source of immutable values,
        # never an authority on current market state. Recheck every reused value.
        if previous is not None and (
            previous.asset_id != market.asset_id or previous.day != day or previous.tick >= tick
        ):
            previous = None
        instrument = cls._instrument(market)
        book = market.order_book if active and instrument.is_tradable else None
        depth = (
            OrderBookView(
                bids=cls._levels(
                    book.resting_orders(side=1),
                    reverse=True,
                    previous=previous.order_book.bids if previous is not None else (),
                ),
                asks=cls._levels(
                    book.resting_orders(side=-1),
                    reverse=False,
                    previous=previous.order_book.asks if previous is not None else (),
                ),
            )
            if book is not None
            else OrderBookView()
        )
        return MarketView(
            instrument=instrument,
            day=day,
            tick=tick,
            status=str(market.status),
            last_traded_price=cls._decimal(market.last_traded_price),
            reference_price=cls._decimal(market.reference_price),
            order_book=depth,
            recent_trades=(
                cls._trades(market, day=day, tick=tick, previous=previous) if active else ()
            ),
            recent_bars=(
                cls._bars(market, tick=tick, previous=previous.recent_bars if previous else ())
                if active
                else ()
            ),
            theoretical_price=(
                cls._theoretical_price(market, tick=tick)
                if active and instrument.is_tradable
                else None
            ),
        )

    @staticmethod
    def _decimal(value) -> Decimal:
        # Decimal itself is immutable. Do not retain Price subclass instances
        # (which can carry attributes), numpy scalars or binary-float artifacts.
        return Decimal(value) if isinstance(value, Decimal) else Decimal(str(value))

    @classmethod
    def _same_price(cls, *, previous: Decimal, value: object) -> bool:
        # Decimal subclasses from the authoritative market are compared but
        # not retained. The non-Decimal path uses the original normalization.
        return (
            type(previous) is Decimal
            and previous.compare_total(value if isinstance(value, Decimal) else cls._decimal(value))
            == 0
        )

    @classmethod
    def _theoretical_price(cls, market: Security, *, tick: int) -> Decimal | None:
        """Read the opening or last completed derived mark, not unfinished events."""
        if market.instrument_class not in ("future", "option", "etf"):
            return None
        mark = (market.traded_prices or {}).get(max(0, tick - 1), {}).get("theoretical")
        if mark is not None:
            return cls._decimal(mark)
        # Existing isolated fixtures without full session/publication orchestration.
        # Production derivatives always publish a mark before the first decision
        # and after every completed tick.
        if market.instrument_class == "future":
            model = getattr(market, "calculate_theoretical_value", None)
        elif market.instrument_class == "option":
            model = getattr(market, "get_theoretical_price", None)
        elif market.instrument_class == "etf":
            model = getattr(market, "calculate_theoretical_price", None)
        else:
            return None
        # Standalone metadata-only market fixtures have no valuation model.
        if not callable(model):
            return None
        return cls._decimal(model())

    @classmethod
    def _instrument(cls, market: Security) -> InstrumentView:
        kind = str(market.instrument_class)
        underlying = getattr(market, "underlying", None)
        components = ()
        if kind == "index":
            components = tuple(
                IndexComponentView(int(asset_id), cls._decimal(component["weight"]))
                for asset_id, component in sorted(market.components.items())
            )
        return InstrumentView(
            asset_id=int(market.asset_id),
            instrument_class=kind,
            name=None if market.name is None else str(market.name),
            short_name=str(market.short_name),
            currency=str(market.currency),
            is_tradable=bool(market.is_tradable),
            underlying_asset_id=None if underlying is None else int(underlying.asset_id),
            expiration_day=int(market.expiration) if kind in ("future", "option") else None,
            multiplier=cls._decimal(market.multiplier) if kind in ("future", "option") else None,
            strike=cls._decimal(market.strike) if kind == "option" else None,
            option_side=str(market.option_side) if kind == "option" else None,
            option_type=str(market.option_type) if kind == "option" else None,
            components=components,
        )

    @classmethod
    def _levels(
        cls, orders: Iterable[Order], *, reverse: bool, previous: tuple[PriceLevel, ...] = ()
    ) -> tuple[PriceLevel, ...]:
        totals: dict[Decimal, tuple[int, int]] = {}
        # The backend supplies live resting orders, never lazy heap tombstones.
        for order in orders:
            if order.quantity <= 0:
                continue
            price = cls._decimal(order.price)
            quantity, count = totals.get(price, (0, 0))
            totals[price] = (quantity + int(order.quantity), count + 1)
        # Aggregate the current book exactly as before. An unchanged level
        # can retain its detached record, even if its rank has shifted.
        old_levels = {level.price: level for level in previous}
        levels = []
        for price in sorted(totals, reverse=reverse):
            quantity, count = totals[price]
            old = old_levels.get(price)
            if (
                old is not None
                and old.quantity == quantity
                and old.order_count == count
                and old.price.compare_total(price) == 0
            ):
                levels.append(old)
            else:
                levels.append(PriceLevel(price, quantity, count))
        if len(levels) == len(previous) and all(
            a is b for a, b in zip(previous, levels, strict=True)
        ):
            return previous
        return tuple(levels)

    @classmethod
    def _trades(
        cls, market: Security, *, day: int, tick: int, previous: MarketView | None = None
    ) -> tuple[TradeView, ...]:
        if tick == 0:
            return ()
        # One row per execution, unlike matched_orders (two settlement legs).
        # The exchange audit is chronological; only completed ticks are public.
        rows = [
            row
            for row in market._executions[-cls.RECENT_TRADE_LIMIT :]
            if row["day"] == day and row["time_tick"] < tick
        ]
        if previous is None or not previous.recent_trades:
            return tuple(
                TradeView(
                    day, int(row["time_tick"]), cls._decimal(row["price"]), int(row["quantity"])
                )
                for row in rows
            )
        # The completed prints normally overlap the previous bounded window.
        # Alignment is only a hint: validate each candidate, so a correction,
        # duplicate print, gap or out-of-order row cannot hide a change.
        old = previous.recent_trades
        earlier = sum(row["time_tick"] < previous.tick for row in rows)
        overlap = min(earlier, len(old))
        start = earlier - overlap
        result = []
        for index, row in enumerate(rows):
            time, quantity = int(row["time_tick"]), int(row["quantity"])
            price = cls._decimal(row["price"])
            if start <= index < earlier:
                candidate = old[len(old) - overlap + index - start]
                if (
                    candidate.day == day
                    and candidate.tick == time
                    and candidate.quantity == quantity
                    and candidate.price.compare_total(price) == 0
                ):
                    result.append(candidate)
                    continue
            result.append(TradeView(day, time, price, quantity))
        if len(result) == len(old) and all(a is b for a, b in zip(old, result, strict=True)):
            return old
        return tuple(result)

    @classmethod
    def _bars(
        cls, market: Security, *, tick: int, previous: tuple[BarView, ...] = ()
    ) -> tuple[BarView, ...]:
        bars = market.traded_prices or {}
        old_bars = {bar.tick: bar for bar in previous}
        result = []
        for time in range(max(0, tick - cls.RECENT_BAR_LIMIT), tick):
            row = bars.get(time)
            if row is None:
                continue
            old = old_bars.get(time)
            volume = int(row["volume"])
            if (
                old is not None
                and old.volume == volume
                and cls._same_price(previous=old.open, value=row["open"])
                and cls._same_price(previous=old.high, value=row["high"])
                and cls._same_price(previous=old.low, value=row["low"])
                and cls._same_price(previous=old.close, value=row["close"])
            ):
                result.append(old)
            else:
                result.append(
                    BarView(
                        time,
                        cls._decimal(row["open"]),
                        cls._decimal(row["high"]),
                        cls._decimal(row["low"]),
                        cls._decimal(row["close"]),
                        volume,
                    )
                )
        return tuple(result)
