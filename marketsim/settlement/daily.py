"""End-of-day contract instructions; no synthetic exchange executions."""

from dataclasses import dataclass
from decimal import Decimal

from marketsim.portfolio.marks import PortfolioMark
from marketsim.settlement.execution import SettlementTerms


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpiryBatch:
    """One expiring contract and its registered recipients, including zero holdings.

    Futures release the stored collateral and unsettled variation. Options
    pay the captured intrinsic premium (including zero). Exercise price is
    the finalized underlying mark used for the existing expiry audit.
    """

    day: int
    terms: SettlementTerms
    participant_ids: tuple[int, ...]
    premium: Decimal | None = None
    exercise_price: Decimal | None = None

    def __post_init__(self) -> None:
        if type(self.day) is not int or self.day < 0:
            raise ValueError("Invalid expiry day")
        if type(self.terms) is not SettlementTerms or self.terms.instrument_class not in (
            "future",
            "option",
        ):
            raise ValueError("Expiry requires derivative settlement terms")
        if type(self.participant_ids) is not tuple or any(
            type(identity) is not int or identity < 0 for identity in self.participant_ids
        ):
            raise ValueError("Expiry requires detached participant identities")
        if len(set(self.participant_ids)) != len(self.participant_ids):
            raise ValueError("Duplicate expiry participant")
        if self.terms.instrument_class == "future":
            if self.premium is not None or self.exercise_price is not None:
                raise ValueError("Futures expiry uses accrued variation, not an option payoff")
        elif (
            type(self.premium) is not Decimal
            or not self.premium.is_finite()
            or self.premium < 0
            or type(self.exercise_price) is not Decimal
            or not self.exercise_price.is_finite()
        ):
            raise ValueError(
                "Option expiry requires a finite nonnegative payoff and underlying mark"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class VariationMarginBatch:
    """Closing futures marks for one account, after all contract expirations."""

    day: int
    agent_id: int
    marks: tuple[PortfolioMark, ...]

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in (self.day, self.agent_id)):
            raise ValueError("Invalid variation margin identity")
        if type(self.marks) is not tuple:
            raise TypeError("Variation margin requires a tuple of detached marks")
        seen: set[int] = set()
        for mark in self.marks:
            if (
                type(mark) is not PortfolioMark
                or type(mark.asset_id) is not int
                or mark.asset_id < 0
                or mark.instrument_class != "future"
                or type(mark.currency) is not str
                or not mark.currency
                or type(mark.price) is not Decimal
                or not mark.price.is_finite()
                or type(mark.multiplier) is not Decimal
                or not mark.multiplier.is_finite()
                or mark.multiplier <= 0
            ):
                raise ValueError("Invalid futures variation margin mark")
            if mark.asset_id in seen:
                raise ValueError("Duplicate variation margin mark")
            seen.add(mark.asset_id)
