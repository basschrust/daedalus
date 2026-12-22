"""Authoritative financial state for one simulation participant.

No references to strategies, live instruments, exchange queues or repositories
are stored here. Prices and contract terms arrive as detached values.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from collections.abc import Mapping
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING

from marketsim.market.price import Price
from marketsim.portfolio.marks import PortfolioMark as PortfolioMark
from marketsim.settlement.execution import ExecutionLeg, SettlementTerms
from marketsim.utils.session_phases import SessionContext, SessionPhase
from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from marketsim.market.fx_rate_provider import FXRateProvider


class Portfolio:
    """One financial account. The strategy and persistence layers use adapters."""

    def __init__(
        self, *, agent_id: int, instrument_classes: Mapping[int, str], base_currency: str = "PLN"
    ) -> None:
        self.agent_id = agent_id
        self.base_currency = base_currency.upper()
        self.current_day = 0
        self.current_time = 0
        self.cash: dict[str, Decimal] = {ccy: Price(0) for ccy in ("USD", "EUR", "PLN")}
        self.position: dict[int, int] = dict.fromkeys(instrument_classes, 0)
        self.futures_position: dict[int, int] = {
            asset_id: 0 for asset_id, kind in instrument_classes.items() if kind == "future"
        }
        self.futures_value: dict[int, dict[str, Decimal]] = {
            asset_id: {
                "avg_initial_price": Price(0),
                "settlement_price": Price(0),
                "collateral": Price(0),
                "unsettled_pnl": Price(0),
            }
            for asset_id in self.futures_position
        }
        self.portfolio_value: Decimal = Price(0)
        self.portfolio_value_history: dict[int, Decimal] = defaultdict(Price)
        self.cash_history: dict[int, dict[str, Decimal]] = defaultdict(dict)
        self.position_history: dict[int, dict[int, int]] = defaultdict(dict)
        self.position_history[0] = dict.fromkeys(instrument_classes, 0)
        self.futures_position_history: dict[int, dict[int, int]] = defaultdict(dict)
        self.futures_position_history[0] = dict.fromkeys(self.futures_position, 0)
        self.futures_value_history: dict[int, dict[int, dict[str, Decimal]]] = defaultdict(dict)
        self.trade_history: dict[int, dict[int, dict[str, int]]] = {}
        self.position_history_df = None
        self.futures_position_history_df = None

    def initialize_session(self, *, instrument_classes: Mapping[int, str]) -> None:
        """Preserve the existing opening-history convention and carried holdings."""
        self.current_time = 0
        self.portfolio_value_history = defaultdict(Price)
        self.cash_history = defaultdict(dict)
        self.position_history = defaultdict(dict)
        self.position_history[0] = dict.fromkeys(instrument_classes, 0)
        self.futures_position_history[0] = {
            asset_id: 0 for asset_id, kind in instrument_classes.items() if kind == "future"
        }
        self.futures_value_history[0] = {}

    @staticmethod
    def _to_money(value: Decimal) -> Decimal:
        amount = Decimal(str(value))

        if not amount.is_finite():
            raise ValueError("Cash amount must be finite")

        return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    @staticmethod
    def _validate_update(*, quantity: int, cash: Decimal) -> None:
        if not math.isfinite(cash):
            raise ValueError(f"cash must be finite (not NaN or ±inf) as here: {cash}")

        if quantity <= 0:
            if cash < 0:
                raise ValueError("Cash cannot be negative if quantity is negative!")

        if quantity >= 0:
            if cash > 0:
                raise ValueError("Cash cannot be positive if quantity is positive!")

    def get_cash_balance(self, *, currency: str | None = None) -> Decimal:
        currency = currency or self.base_currency
        return Decimal(str(self.cash.get(currency, 0)))

    def credit_cash(self, *, amount: Decimal, currency: str = "PLN") -> None:
        TickContext.require(TickPhase.SETTLEMENT)
        amount = self._to_money(amount)

        if amount < 0:
            raise ValueError("Credit amount cannot be negative")

        self.cash[currency] = self.get_cash_balance(currency=currency) + amount

    def debit_cash(
        self,
        *,
        amount: Decimal,
        currency: str = "PLN",
        allow_negative: bool = True,
    ) -> None:
        TickContext.require(TickPhase.SETTLEMENT)
        amount = self._to_money(amount)

        if amount < 0:
            raise ValueError("Debit amount cannot be negative")

        balance = self.get_cash_balance(currency=currency)

        if not allow_negative and balance < amount:
            raise ValueError(
                f"Insufficient {currency} cash: available={balance}, required={amount}"
            )

        self.cash[currency] = balance - amount

    def get_cash_balance_all_currencies(self) -> dict:
        return self.cash

    def update_position(
        self, *, quantity: int, cash: Decimal, asset_id: int, currency: str = "PLN"
    ) -> None:
        TickContext.require(TickPhase.SETTLEMENT, asset_id=asset_id)
        self._validate_update(quantity=quantity, cash=cash)
        if asset_id not in self.position:
            raise ValueError(f"Position:  {self.position}. {asset_id} not in position")
        self.position[asset_id] += quantity
        if cash > 0:
            self.credit_cash(currency=currency, amount=cash)
        else:
            self.debit_cash(currency=currency, amount=-cash)

    def apply_futures_fill(
        self,
        *,
        asset_id: int,
        quantity: int,
        execution_price: Decimal,
        multiplier: Decimal,
        rate: Decimal,
        currency: str,
    ) -> None:
        TickContext.require(TickPhase.SETTLEMENT, asset_id=asset_id)
        old_position = int(self.futures_position[asset_id])
        new_position = old_position + int(quantity)
        old = self.futures_value[asset_id]
        old_reference = Decimal(str(old["settlement_price"]))
        old_average = Decimal(str(old["avg_initial_price"]))

        # When a trade offsets an existing position, settle its P&L exactly
        # once at the execution price (before modifying its reference).
        closing = (
            min(abs(old_position), abs(quantity))
            if old_position and quantity and (old_position > 0) != (quantity > 0)
            else 0
        )
        if closing:
            sign = 1 if old_position > 0 else -1
            realized = Decimal(sign * closing) * (execution_price - old_reference) * multiplier
            if realized > 0:
                self.credit_cash(currency=currency, amount=realized)
            elif realized < 0:
                self.debit_cash(currency=currency, amount=-realized)

        if new_position == 0:
            reference = Decimal("0")
            average = Decimal("0")
        elif old_position == 0 or (old_position > 0) != (new_position > 0):
            # New position or reversal after fully closing old contracts.
            reference = execution_price
            average = execution_price
        elif abs(new_position) > abs(old_position):
            # Add new lots, retaining the already accrued gains on old lots.
            reference = (
                Decimal(abs(old_position)) * old_reference
                + Decimal(abs(quantity)) * execution_price
            ) / Decimal(abs(new_position))
            average = (
                Decimal(abs(old_position)) * old_average + Decimal(abs(quantity)) * execution_price
            ) / Decimal(abs(new_position))
        else:
            # Reduction retains the reference of the remaining lots.
            reference = old_reference
            average = old_average

        collateral = Decimal(abs(new_position)) * execution_price * multiplier * rate
        old_collateral = Decimal(str(old["collateral"]))
        difference = collateral - old_collateral
        if difference > 0:
            self.debit_cash(currency=currency, amount=difference)
        elif difference < 0:
            self.credit_cash(currency=currency, amount=-difference)

        self.futures_position[asset_id] = new_position
        self.futures_value[asset_id] = {
            "avg_initial_price": average,
            "settlement_price": reference,
            "collateral": collateral,
            "unsettled_pnl": (Decimal(new_position) * multiplier * (execution_price - reference)),
        }
        self.futures_value_history[self.current_time] = copy.deepcopy(self.futures_value)

    def record_cash_fill(
        self,
        *,
        asset_id: int,
        tick: int,
        quantity: int,
        price: Decimal,
        multiplier: Decimal,
        currency: str,
    ) -> None:
        TickContext.require(TickPhase.SETTLEMENT, asset_id=asset_id, tick=tick)
        self.current_time = tick
        cash = -(price * quantity) * multiplier
        self.update_position(quantity=quantity, cash=cash, asset_id=asset_id, currency=currency)
        self._record_fill_history(asset_id=asset_id, tick=tick, quantity=quantity, futures=False)

    def _record_fill_history(
        self, *, asset_id: int, tick: int, quantity: int, futures: bool
    ) -> None:
        history = self.futures_position_history if futures else self.position_history
        history[tick][asset_id] = history.get(tick, {}).get(asset_id, 0) + quantity
        trades = self.trade_history.setdefault(tick, {})
        old = trades.get(asset_id, {})
        trades[asset_id] = {
            "trades": old.get("trades", 0) + 1,
            "volume": old.get("volume", 0) + abs(quantity),
        }

    def apply_execution(self, *, execution: ExecutionLeg, terms: SettlementTerms) -> None:
        """Apply a financially settled fill without consulting any live market."""
        if SessionContext.current() is not None:
            raise RuntimeError("Exchange fills cannot settle during the daily lifecycle")
        context = TickContext.require(
            TickPhase.SETTLEMENT, asset_id=execution.asset_id, tick=execution.tick
        )
        if execution.agent_id != self.agent_id or execution.asset_id != terms.asset_id:
            raise ValueError("Execution does not belong to this participant or instrument")
        if execution.day != self.current_day or (
            context is not None and execution.day != context.day
        ):
            raise ValueError("Execution belongs to another session")
        quantity = execution.side * execution.quantity
        if terms.instrument_class == "future":
            self.record_futures_fill(
                asset_id=execution.asset_id,
                tick=execution.tick,
                quantity=quantity,
                execution_price=execution.price,
                multiplier=terms.multiplier,
                rate=terms.margin_rate,
                currency=terms.currency,
            )
        else:
            self.record_cash_fill(
                asset_id=execution.asset_id,
                tick=execution.tick,
                quantity=quantity,
                price=execution.price,
                multiplier=terms.multiplier,
                currency=terms.currency,
            )

    def record_futures_fill(
        self,
        *,
        asset_id: int,
        tick: int,
        quantity: int,
        execution_price: Decimal,
        multiplier: Decimal,
        rate: Decimal,
        currency: str,
    ) -> None:
        TickContext.require(TickPhase.SETTLEMENT, asset_id=asset_id, tick=tick)
        self.current_time = tick
        self.apply_futures_fill(
            asset_id=asset_id,
            quantity=quantity,
            execution_price=execution_price,
            multiplier=multiplier,
            rate=rate,
            currency=currency,
        )
        self._record_fill_history(asset_id=asset_id, tick=tick, quantity=quantity, futures=True)

    def transfer_cash(
        self,
        *,
        recipient: Portfolio,
        currency: str,
        amount: Decimal,
        allow_negative: bool = True,
    ) -> None:
        amount = self._to_money(amount)
        if amount < 0:
            raise ValueError("Transfer amount cannot be negative")
        self.debit_cash(currency=currency, amount=amount, allow_negative=allow_negative)
        recipient.credit_cash(currency=currency, amount=amount)

    def calculate_value(
        self,
        *,
        marks: Mapping[int, PortfolioMark],
        fx_rate_provider: FXRateProvider,
        day: int | None = None,
    ) -> Decimal:
        # returns valuation of current portfolio as of given day.
        # but currently works reliably for the current day
        if day is None:
            day = self.current_day
        if fx_rate_provider is None:
            raise ValueError("FXRateProvider is required for portfolio valuation")

        total = Decimal("0")

        # Cash balances
        for currency, balance in self.cash.items():
            if balance == 0:
                continue
            # Convert nonzero balance
            total += fx_rate_provider.convert(
                Decimal(str(balance)),
                day=day,
                base=currency,
                quote=self.base_currency,
            )

        # Security positions
        for asset_id, quantity in self.position.items():
            # Zero positions do not contribute to portfolio value.
            if quantity == 0:
                continue

            market = marks[asset_id]

            # Futures are valued separately through collateral and unsettled P&L.
            if market.instrument_class == "future":
                continue

            native_value = Decimal(quantity) * Decimal(str(market.price))
            if market.instrument_class == "option":
                native_value *= Decimal(str(market.multiplier))

            total += fx_rate_provider.convert(
                native_value,
                day=day,
                base=market.currency,
                quote=self.base_currency,
            )

        # Futures: collateral + unsettled P&L
        for asset_id, values in self.futures_value.items():
            native_value = Decimal(str(values["collateral"])) + Decimal(
                str(values["unsettled_pnl"])
            )

            # Zero-value contracts contribute nothing to portfolio value.
            # No market lookup or FX conversion is necessary.
            if native_value == 0:
                continue

            market = marks[asset_id]

            total += fx_rate_provider.convert(
                native_value,
                day=day,
                base=market.currency,
                quote=self.base_currency,
            )

        return total.quantize(Decimal("0.01"))

    def record_valuation(
        self,
        *,
        current_time: int,
        marks: Mapping[int, PortfolioMark],
        fx_rate_provider: FXRateProvider,
    ) -> None:
        TickContext.require(TickPhase.VALUATION, tick=current_time)
        self.current_time = current_time
        # Refresh unsettled variation as the futures market price changes.
        for asset_id, position in self.futures_position.items():
            if not position or asset_id not in marks:
                continue
            contract = marks[asset_id]
            values = self.futures_value[asset_id]
            values["unsettled_pnl"] = (
                Decimal(position)
                * Decimal(str(contract.multiplier))
                * (Decimal(str(contract.price)) - Decimal(str(values["settlement_price"])))
            )
        # saving value of agents portfolio
        self.portfolio_value = self.calculate_value(marks=marks, fx_rate_provider=fx_rate_provider)

        self.portfolio_value_history[current_time] = self.portfolio_value
        self.position_history[current_time] = copy.deepcopy(self.position)
        self.futures_position_history[current_time] = copy.deepcopy(self.futures_position)
        self.cash_history[current_time] = copy.deepcopy(self.cash)

    def settle_futures_mtm(self, *, marks: Mapping[int, PortfolioMark]) -> None:
        """
        Settle daily variation margin for all active futures.

        Each contract is settled against its previous
        settlement reference price.
        """
        SessionContext.require(SessionPhase.CONTRACT_SETTLEMENT, day=self.current_day)
        for asset_id, position in self.futures_position.items():
            if position == 0:
                continue

            contract = marks[asset_id]
            values = self.futures_value[asset_id]

            previous_price = values["settlement_price"]
            current_price = contract.price

            vm = (
                Decimal(position)
                * Decimal(str(contract.multiplier))
                * (Decimal(str(current_price)) - Decimal(str(previous_price)))
            )

            # Daily cash settlement
            if vm > 0:
                self.credit_cash(amount=vm, currency=contract.currency)
            else:
                self.debit_cash(amount=-vm, currency=contract.currency)

            # Roll the reference price forward
            values["settlement_price"] = current_price

            # Variation margin has been paid
            values["unsettled_pnl"] = Price(0)

    def expire_future(self, *, asset_id: int, currency: str) -> None:
        SessionContext.require(SessionPhase.CONTRACT_SETTLEMENT, day=self.current_day)
        # final day settlement
        ft_val = self.futures_value[asset_id]
        freed_cash = ft_val["collateral"] + ft_val["unsettled_pnl"]
        if freed_cash > 0:
            self.credit_cash(currency=currency, amount=freed_cash)
        else:
            self.debit_cash(currency=currency, amount=-freed_cash)
        # what about settlement_price?
        self.futures_position[asset_id] = 0
        self.futures_value.pop(asset_id)  # delete the contract from analysis

    def expire_option(
        self, *, asset_id: int, premium: Decimal, multiplier: Decimal, currency: str
    ) -> None:
        """Cash exercise using the original Price rounding and position convention."""
        SessionContext.require(SessionPhase.CONTRACT_SETTLEMENT, day=self.current_day)
        position = self.position[asset_id]
        if position:
            payoff = Price(premium) * position * multiplier
            self.update_position(
                quantity=-position, cash=payoff, asset_id=asset_id, currency=currency
            )
            # Preserve the interim equity adjustment until final EoD valuation.
            self.portfolio_value += payoff
