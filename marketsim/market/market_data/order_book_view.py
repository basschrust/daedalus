"""Immutable public depth; no matching-engine or participant references."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class PriceLevel:
    price: Decimal
    quantity: int
    order_count: int


@dataclass(frozen=True, slots=True)
class OrderBookView:
    """Aggregated resting liquidity, best price first on each side."""

    bids: tuple[PriceLevel, ...] = ()
    asks: tuple[PriceLevel, ...] = ()

    @property
    def best_bid(self) -> Decimal | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return self.asks[0].price if self.asks else None

    @property
    def midprice(self) -> Decimal | None:
        bid, ask = self.best_bid, self.best_ask
        return None if bid is None or ask is None else (bid + ask) / 2

    @property
    def spread(self) -> Decimal | None:
        bid, ask = self.best_bid, self.best_ask
        return None if bid is None or ask is None else ask - bid

    def get_best_bid(self) -> Decimal | float:
        """FourHeap-compatible empty-side sentinel for future agent migration."""
        return self.best_bid if self.bids else -math.inf

    def get_best_ask(self) -> Decimal | float:
        return self.best_ask if self.asks else math.inf

    @staticmethod
    def _price_at_volume(levels: tuple[PriceLevel, ...], volume: int) -> Decimal | None:
        if volume <= 0:
            raise ValueError("Requested volume must be positive")
        remaining = volume
        for level in levels:
            remaining -= level.quantity
            if remaining <= 0:
                return level.price
        return None

    def get_bid_at_volume(self, volume: int) -> Decimal | float:
        price = self._price_at_volume(self.bids, volume)
        return -math.inf if price is None else price

    def get_ask_at_volume(self, volume: int) -> Decimal | float:
        price = self._price_at_volume(self.asks, volume)
        return math.inf if price is None else price
