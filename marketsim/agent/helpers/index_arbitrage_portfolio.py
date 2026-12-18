from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from marketsim.market.instruments.future import Future


class FuturesHedgePortfolio:
    """Replication math independent of the exchange and trading strategy."""

    @staticmethod
    def index_coefficients(index) -> tuple[tuple[int, Decimal], ...]:
        """Trusted extraction of the index's valuation coefficients."""
        components = index.components
        weight_sum = sum(Decimal(str(c["weight"])) for c in components.values())
        if weight_sum <= 0:
            raise ValueError("Invalid index component weights")
        result = []
        for asset_id, component in components.items():
            weight = Decimal(str(component["weight"]))
            if index.base_index_level is None:
                coefficient = weight
            else:
                base_price = Decimal(str(component["base_price"]))
                if base_price <= 0:
                    raise ValueError("Invalid component base price")
                coefficient = index.base_index_level * weight / (base_price * weight_sum)
            result.append((asset_id, Decimal(coefficient)))
        return tuple(result)

    @staticmethod
    def quantities(
        *, contracts: int, multiplier: Decimal, coefficients: tuple[tuple[int, Decimal], ...]
    ) -> dict[int, int]:
        """Signed whole-share targets for one futures position.

        Preserve the original rounding per contract series before netting
        across maturities. A positive futures position needs a short basket.
        """
        if not multiplier.is_finite() or multiplier <= 0:
            raise ValueError("Invalid futures multiplier")
        return {
            asset_id: int(
                (-Decimal(contracts) * multiplier * coefficient).to_integral_value(
                    rounding=ROUND_HALF_UP
                )
            )
            for asset_id, coefficient in coefficients
        }


def index_hedge_quantities(future: Future, contracts: int) -> dict[int, int]:
    """Legacy exchange-object adapter; managed decisions use detached coefficients."""
    return FuturesHedgePortfolio.quantities(
        contracts=contracts,
        multiplier=Decimal(str(future.multiplier)),
        coefficients=FuturesHedgePortfolio.index_coefficients(future.underlying),
    )
