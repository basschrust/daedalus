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
    def capture(cls, market: Security, *, day: int, tick: int) -> MarketView:
        context = TickContext.require(TickPhase.PREPARATION, asset_id=market.asset_id, tick=tick)
        if context is not None and context.day != day:
            raise RuntimeError("Snapshot day disagrees with the managed tick")
        active = market.status == "active"
        if active and market.current_day != day:
            raise RuntimeError("Snapshot day disagrees with the market session")
        instrument = cls._instrument(market)
        book = market.order_book if active and instrument.is_tradable else None
        depth = (
            OrderBookView(
                bids=cls._levels(book.resting_orders(side=1), reverse=True),
                asks=cls._levels(book.resting_orders(side=-1), reverse=False),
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
            recent_trades=cls._trades(market, day=day, tick=tick) if active else (),
            recent_bars=cls._bars(market, tick=tick) if active else (),
            theoretical_price=cls._theoretical_price(market, tick=tick)
            if active and instrument.is_tradable
            else None,
        )

    @staticmethod
    def _decimal(value) -> Decimal:
        # Decimal itself is immutable. Do not retain Price subclass instances
        # (which can carry attributes), numpy scalars or binary-float artifacts.
        return Decimal(value) if isinstance(value, Decimal) else Decimal(str(value))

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
    def _levels(cls, orders: Iterable[Order], *, reverse: bool) -> tuple[PriceLevel, ...]:
        totals: dict[Decimal, tuple[int, int]] = {}
        # The backend supplies live resting orders, never lazy heap tombstones.
        for order in orders:
            if order.quantity <= 0:
                continue
            price = cls._decimal(order.price)
            quantity, count = totals.get(price, (0, 0))
            totals[price] = (quantity + int(order.quantity), count + 1)
        return tuple(PriceLevel(price, *totals[price]) for price in sorted(totals, reverse=reverse))

    @classmethod
    def _trades(cls, market: Security, *, day: int, tick: int) -> tuple[TradeView, ...]:
        if tick == 0:
            return ()
        # One row per execution, unlike matched_orders (two settlement legs).
        # The exchange audit is chronological; only completed ticks are public.
        return tuple(
            TradeView(day, int(row["time_tick"]), cls._decimal(row["price"]), int(row["quantity"]))
            for row in market._executions[-cls.RECENT_TRADE_LIMIT :]
            if row["day"] == day and row["time_tick"] < tick
        )

    @classmethod
    def _bars(cls, market: Security, *, tick: int) -> tuple[BarView, ...]:
        bars = market.traded_prices or {}
        return tuple(
            BarView(
                time,
                cls._decimal(row["open"]),
                cls._decimal(row["high"]),
                cls._decimal(row["low"]),
                cls._decimal(row["close"]),
                int(row["volume"]),
            )
            for time in range(max(0, tick - cls.RECENT_BAR_LIMIT), tick)
            if (row := bars.get(time)) is not None
        )
