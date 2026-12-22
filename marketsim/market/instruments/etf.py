from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from marketsim.market.instruments.security import Security
from marketsim.market.price import Price

if TYPE_CHECKING:
    from marketsim.database.repositories.interface import RepositoryInterface
    from marketsim.market.instruments.index import Index


class ETF(Security):
    def __init__(
        self,
        *,
        underlying: Index,
        repository: RepositoryInterface,
        tracking_ratio: float = 1.0,
        market_type: str = "continuous",
        name: str | None = None,
        short_name: str | None = None,
        output_dir: Path | str = "tmp",
    ) -> None:
        if underlying.instrument_class != "index":
            raise ValueError("ETF underlying must be an Index")
        if tracking_ratio <= 0:
            raise ValueError("tracking_ratio must be positive")

        self.underlying = underlying
        self.tracking_ratio = tracking_ratio
        initial_price = self.calculate_theoretical_price()

        super().__init__(
            repository=repository,
            instrument_class="etf",
            market_type=market_type,
            name=name,
            short_name=short_name,
            output_dir=output_dir,
            currency=underlying.currency,
            reference_price=initial_price,
        )

    def calculate_theoretical_price(self, *, spot_override: Decimal | None = None) -> Price:
        spot = self.underlying.last_traded_price if spot_override is None else spot_override
        return Price(Decimal(str(spot)) * Decimal(str(self.tracking_ratio)))

    def sod(self) -> None:
        super().sod()
        self.prepare_session_reference_data()

    def prepare_session_reference_data(self) -> None:
        super().prepare_session_reference_data()
        if self.status == "active" and self.eod_status == "open":
            self._store_theoretical_mark(value=self.calculate_theoretical_price(), tick=-1)

    def publish_tick_mark(self, *, prices: Mapping[int, Decimal], tick: int) -> None:
        super().publish_tick_mark(prices=prices, tick=tick)
        self._store_theoretical_mark(
            value=self.calculate_theoretical_price(spot_override=prices[self.underlying.asset_id]),
            tick=tick,
        )

    def calculate_premium(self) -> float:
        theoretical = float(self.calculate_theoretical_price())
        if theoretical == 0:
            return 0.0

        market_price = float(self.last_traded_price)

        return (market_price / theoretical - 1.0) * 100
