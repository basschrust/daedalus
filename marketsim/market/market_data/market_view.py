"""Detached, serializable public market observations for a decision tick.

The snapshot contains only immutable scalar values and nested immutable records.
No Security, Order, Agent, pandas object, callback or queue may be retained.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from marketsim.market.market_data.order_book_view import OrderBookView


@dataclass(frozen=True, slots=True)
class IndexComponentView:
    asset_id: int
    weight: Decimal


@dataclass(frozen=True, slots=True)
class InstrumentView:
    asset_id: int
    instrument_class: str
    name: str | None
    short_name: str
    currency: str
    is_tradable: bool
    underlying_asset_id: int | None = None
    expiration_day: int | None = None
    multiplier: Decimal | None = None
    strike: Decimal | None = None
    option_side: str | None = None
    option_type: str | None = None
    components: tuple[IndexComponentView, ...] = ()


@dataclass(frozen=True, slots=True)
class TradeView:
    """One public print per execution, without agent IDs or order lineage."""

    day: int
    tick: int
    price: Decimal
    quantity: int


@dataclass(frozen=True, slots=True)
class BarView:
    """A completed intraday tick's public OHLCV record."""

    tick: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int


@dataclass(frozen=True, slots=True)
class MarketView:
    """Information published before any agent can act in (day, tick)."""

    instrument: InstrumentView
    day: int
    tick: int
    status: str
    last_traded_price: Decimal
    reference_price: Decimal
    order_book: OrderBookView
    recent_trades: tuple[TradeView, ...] = ()
    recent_bars: tuple[BarView, ...] = ()
    # Model mark derived from prepared market inputs, not an execution price.
    theoretical_price: Decimal | None = None

    @property
    def asset_id(self) -> int:
        return self.instrument.asset_id

    @property
    def instrument_class(self) -> str:
        return self.instrument.instrument_class

    @property
    def is_tradable(self) -> bool:
        return self.status == "active" and self.instrument.is_tradable

    @property
    def best_bid(self) -> Decimal | None:
        return self.order_book.best_bid

    @property
    def best_ask(self) -> Decimal | None:
        return self.order_book.best_ask
