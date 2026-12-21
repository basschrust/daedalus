"""Coordinator-only price publication, after matching every sealed venue."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from types import MappingProxyType
from typing import TYPE_CHECKING

from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from marketsim.market.instruments.security import Security


class MarketPricePublisher:
    @staticmethod
    def require_completed(*, markets: Mapping[int, Security], day: int, tick: int) -> None:
        """Fail closed if a derived input is missing or belongs to the wrong tick.

        A completed opening mark has tick -1. Expired instruments retain their
        old clocks and are not part of this session's active observations.
        """
        for market in markets.values():
            kind = market.instrument_class
            if market.status != "active" or kind not in ("index", "future", "option", "etf"):
                continue
            if getattr(market, "_published_mark_clock", None) != (day, tick):
                raise RuntimeError(
                    f"Missing completed mark for asset {market.asset_id} at {day}:{tick}"
                )
            row = market.traded_prices.get(max(0, tick), {})
            if kind == "index":
                if row.get("close") != market.last_traded_price:
                    raise RuntimeError(
                        f"Index close disagrees with published value for asset {market.asset_id} at {day}:{tick}"
                    )
            elif row.get("theoretical") is None:
                raise RuntimeError(
                    f"Missing theoretical value for asset {market.asset_id} at {day}:{tick}"
                )

    @staticmethod
    def publish(*, markets: Mapping[int, Security], order: Sequence[int], tick: int) -> None:
        """Publish derived values in dependency order, never in worker reply order.

        Only an index changes the shared price mapping. Derivative models see a
        read-only mapping and write only their own theoretical history; they
        cannot alter the traded prices of this or any other instrument.
        """
        TickContext.require(TickPhase.PUBLICATION, tick=tick)
        prices = {
            asset_id: Decimal(str(market.last_traded_price)) for asset_id, market in markets.items()
        }
        view = MappingProxyType(prices)
        for asset_id in order:
            market = markets[asset_id]
            if market.status != "active":
                continue
            market.publish_tick_mark(prices=view, tick=tick)
            if market.instrument_class == "index":
                prices[asset_id] = Decimal(str(market.last_traded_price))
