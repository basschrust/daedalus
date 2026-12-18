"""Independent financial identities used to reconcile the production settlement engine.

This is not a second lot-accounting engine. Check position deltas, cash movements
and the futures cost-basis conservation identity without implementing lot matching.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING

from marketsim.settlement.daily import ExpiryBatch, VariationMarginBatch
from marketsim.settlement.execution import ExecutionLeg, SettlementBatch

if TYPE_CHECKING:
    from marketsim.market.fx_rate_provider import FXRateProvider
    from marketsim.portfolio.account import Portfolio
    from marketsim.portfolio.marks import PortfolioMark


class AccountingMismatch(RuntimeError):
    """The run must stop; the next valid recovery point is a completed checkpoint."""


@dataclass(frozen=True, slots=True)
class AccountState:
    agent_id: int
    day: int
    tick: int
    base_currency: str
    cash: dict[str, Decimal]
    position: dict[int, int]
    futures_position: dict[int, int]
    futures_value: dict[int, dict[str, Decimal]]
    equity: Decimal

    @classmethod
    def capture(cls, *, portfolio: Portfolio) -> AccountState:
        return cls(
            agent_id=portfolio.agent_id,
            day=portfolio.current_day,
            tick=portfolio.current_time,
            base_currency=portfolio.base_currency,
            cash=dict(portfolio.cash),
            position=dict(portfolio.position),
            futures_position=dict(portfolio.futures_position),
            futures_value={asset: dict(value) for asset, value in portfolio.futures_value.items()},
            equity=portfolio.portfolio_value,
        )

    def require_equal(self, *, expected: AccountState, context: str) -> None:
        for field in fields(self):
            actual_value = getattr(self, field.name)
            expected_value = getattr(expected, field.name)
            if actual_value != expected_value:
                raise AccountingMismatch(
                    f"{context} agent={self.agent_id} {field.name}: "
                    f"actual={actual_value!r}; expected={expected_value!r}"
                )


class AccountingChecks:
    CENT = Decimal("0.01")
    # Decimal cost-basis divisions can introduce tiny rounding residues. This
    # allowance is far below the smallest posted cash movement.
    BASIS_EPSILON = Decimal("0.000000000001")

    @classmethod
    def money(cls, amount: Decimal) -> Decimal:
        return Decimal(amount).quantize(cls.CENT, rounding=ROUND_HALF_UP)

    @staticmethod
    def require(condition: bool, *, context: str, message: str) -> None:
        if not condition:
            raise AccountingMismatch(f"{context}: {message}")

    @classmethod
    def _cash_delta(cls, *, cash: dict[str, Decimal], currency: str, delta: Decimal) -> None:
        cash[currency] = Decimal(cash.get(currency, 0)) + cls.money(delta)

    @classmethod
    def execution(
        cls,
        *,
        batch: SettlementBatch,
        legs: Sequence[ExecutionLeg],
        before: AccountState,
        after: AccountState,
    ) -> None:
        terms = batch.terms
        asset = terms.asset_id
        context = (
            f"execution day={batch.day} tick={batch.tick} asset={asset} agent={before.agent_id}"
        )
        cls.require(bool(legs), context=context, message="Missing participant execution legs")
        quantity = sum(leg.side * leg.quantity for leg in legs)
        position = before.position.copy()
        futures = before.futures_position.copy()
        values = {a: v.copy() for a, v in before.futures_value.items()}
        cash = before.cash.copy()
        if terms.instrument_class != "future":
            position[asset] += quantity
            # Round each actual cash posting, not the net batch notional.
            for leg in legs:
                cls._cash_delta(
                    cash=cash,
                    currency=terms.currency,
                    delta=-Decimal(leg.side * leg.quantity) * leg.price * terms.multiplier,
                )
            cls.require(
                after.cash == cash,
                context=context,
                message=f"Cash notional mismatch: expected {cash}, actual {after.cash}",
            )
        else:
            old = values.pop(asset)
            new = after.futures_value[asset]
            old_quantity = futures[asset]
            futures[asset] += quantity
            new_quantity = futures[asset]
            traded_notional = sum(
                (Decimal(leg.side * leg.quantity) * leg.price for leg in legs), Decimal(0)
            )
            # Delta(cash + collateral) = m*(q1*r1 - q0*r0 - sum(dq*p)).
            # It is valid for opening, increasing, reducing, closing and reversal.
            expected = terms.multiplier * (
                Decimal(new_quantity) * new["settlement_price"]
                - Decimal(old_quantity) * old["settlement_price"]
                - traded_notional
            )
            actual = (
                Decimal(after.cash.get(terms.currency, 0))
                - Decimal(cash.get(terms.currency, 0))
                + new["collateral"]
                - old["collateral"]
            )
            # At most two cent-rounded cash postings per fill (realized P&L,
            # collateral adjustment), each with error <= half a cent.
            tolerance = cls.CENT * len(legs) + cls.BASIS_EPSILON
            cls.require(
                abs(actual - expected) <= tolerance,
                context=context,
                message=f"Futures cash/collateral conservation: actual={actual} expected={expected} tolerance={tolerance}",
            )
            last_price = legs[-1].price
            cls.require(
                new["collateral"]
                == Decimal(abs(new_quantity)) * last_price * terms.multiplier * terms.margin_rate,
                context=context,
                message="Incorrect futures collateral at last participant fill",
            )
            cls.require(
                new["unsettled_pnl"]
                == Decimal(new_quantity)
                * terms.multiplier
                * (last_price - new["settlement_price"]),
                context=context,
                message="Incorrect futures unsettled variation",
            )
            if not new_quantity:
                cls.require(
                    new["settlement_price"] == 0 and new["avg_initial_price"] == 0,
                    context=context,
                    message="Closed futures position retains a cost basis",
                )
            values[asset] = new
            cls.require(
                {k: v for k, v in after.cash.items() if k != terms.currency}
                == {k: v for k, v in cash.items() if k != terms.currency},
                context=context,
                message="Futures fill changed another currency",
            )
        cls.require(
            after.position == position,
            context=context,
            message="Cash-instrument position delta mismatch",
        )
        cls.require(
            after.futures_position == futures,
            context=context,
            message="Futures position delta mismatch",
        )
        cls.require(
            after.futures_value == values,
            context=context,
            message="Unexpected futures accounting mutation",
        )
        cls.require(
            after.equity == before.equity,
            context=context,
            message="Execution changed equity before valuation",
        )

    @classmethod
    def expiry(cls, *, batch: ExpiryBatch, before: AccountState, after: AccountState) -> None:
        terms = batch.terms
        asset = terms.asset_id
        context = f"expiry day={batch.day} asset={asset} agent={before.agent_id}"
        position, futures = before.position.copy(), before.futures_position.copy()
        values = {a: v.copy() for a, v in before.futures_value.items()}
        cash = before.cash.copy()
        equity = before.equity
        if terms.instrument_class == "future":
            expired = values.pop(asset)
            futures[asset] = 0
            cls._cash_delta(
                cash=cash,
                currency=terms.currency,
                delta=expired["collateral"] + expired["unsettled_pnl"],
            )
        else:
            quantity = position[asset]
            position[asset] = 0
            if quantity:
                assert batch.premium is not None
                # The existing Price convention rounds the intrinsic premium
                # and the final signed payoff to cents (including multipliers).
                payoff = cls.money(cls.money(batch.premium) * quantity * terms.multiplier)
                cls._cash_delta(cash=cash, currency=terms.currency, delta=payoff)
                equity += payoff
        cls.require(
            after.cash == cash,
            context=context,
            message=f"Expiry cash mismatch: expected {cash}, actual {after.cash}",
        )
        cls.require(
            after.position == position and after.futures_position == futures,
            context=context,
            message="Expiry did not extinguish exactly the contract position",
        )
        cls.require(
            after.futures_value == values, context=context, message="Expiry futures-value mismatch"
        )
        cls.require(
            after.equity == equity, context=context, message="Expiry interim equity mismatch"
        )

    @classmethod
    def margin(
        cls, *, batch: VariationMarginBatch, before: AccountState, after: AccountState
    ) -> None:
        context = f"variation margin day={batch.day} agent={batch.agent_id}"
        cash = before.cash.copy()
        values = {a: v.copy() for a, v in before.futures_value.items()}
        marks = {mark.asset_id: mark for mark in batch.marks}
        # Preserve the production account traversal, with independent signed
        # cash postings and reference-price checks for every open contract.
        for asset, quantity in before.futures_position.items():
            if not quantity:
                continue
            mark = marks[asset]
            value = values[asset]
            payment = Decimal(quantity) * mark.multiplier * (mark.price - value["settlement_price"])
            cls._cash_delta(cash=cash, currency=mark.currency, delta=payment)
            value["settlement_price"] = mark.price
            value["unsettled_pnl"] = Decimal(0)
        cls.require(
            after.cash == cash,
            context=context,
            message=f"Variation margin cash mismatch: expected {cash}, actual {after.cash}",
        )
        cls.require(
            after.position == before.position and after.futures_position == before.futures_position,
            context=context,
            message="Variation margin changed positions",
        )
        cls.require(
            after.futures_value == values,
            context=context,
            message="Variation margin reference/collateral mismatch",
        )
        cls.require(
            after.equity == before.equity,
            context=context,
            message="Variation margin changed equity before valuation",
        )

    @classmethod
    def valuation(
        cls,
        *,
        state: AccountState,
        marks: Mapping[int, PortfolioMark],
        fx_rate_provider: FXRateProvider,
        day: int,
        intraday: bool,
    ) -> None:
        context = f"valuation day={day} tick={state.tick} agent={state.agent_id}"
        # Independently express equity as native balances and marked holdings.
        # Use the same FX input convention and the same final cent quantization.
        total = Decimal(0)
        for currency, balance in state.cash.items():
            if balance:
                total += fx_rate_provider.convert(
                    balance, day=day, base=currency, quote=state.base_currency
                )
        for asset, quantity in state.position.items():
            if not quantity:
                continue
            mark = marks[asset]
            if mark.instrument_class != "future":
                value = Decimal(quantity) * mark.price
                if mark.instrument_class == "option":
                    value *= mark.multiplier
                total += fx_rate_provider.convert(
                    value, day=day, base=mark.currency, quote=state.base_currency
                )
        for asset, values in state.futures_value.items():
            if intraday and state.futures_position.get(asset, 0) and asset in marks:
                mark = marks[asset]
                expected = (
                    Decimal(state.futures_position[asset])
                    * mark.multiplier
                    * (mark.price - values["settlement_price"])
                )
                cls.require(
                    values["unsettled_pnl"] == expected,
                    context=context,
                    message=f"Asset {asset} unsettled variation differs from mark",
                )
            native = values["collateral"] + values["unsettled_pnl"]
            if native:
                total += fx_rate_provider.convert(
                    native, day=day, base=marks[asset].currency, quote=state.base_currency
                )
        cls.require(
            state.equity == total.quantize(cls.CENT),
            context=context,
            message=f"Equity mismatch: actual={state.equity} expected={total.quantize(cls.CENT)}",
        )
