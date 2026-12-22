"""Detached instrument marks shared by valuation and settlement."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True, slots=True, kw_only=True)
class PortfolioMark:
    """One detached valuation mark, in the instrument's native currency."""

    asset_id: int
    instrument_class: str
    currency: str
    price: Decimal
    multiplier: Decimal = Decimal(1)
