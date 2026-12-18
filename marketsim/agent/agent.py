from __future__ import annotations

import copy
import json
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from marketsim.agent.helpers.rng import poisson
from marketsim.agent.helpers.stock_volume_calibration import calibrated_mean_order_size
from marketsim.database.agent_execution_activity import load_agent_daily_trade_value
from marketsim.loggers.basic import setup_agent_logger
from marketsim.market import FXRateProvider
from marketsim.market.knowledge.market_knowledge import MarketKnowledge
from marketsim.market.market_data.observation_requirements import ObservationRequest
from marketsim.market.price import Price
from marketsim.plot.agent_portfolio_report import (
    plot_agent_history_multicurrency,
)
from marketsim.settlement.execution import ExecutionLeg, SettlementTerms
from marketsim.utils.id_generator import id_generator
from marketsim.utils.session_phases import SessionContext, SessionPhase
from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from collections.abc import Mapping

    from database.connectors.duckdb_storage import Repository

    from marketsim.market import Future, Security
    from marketsim.market.fourheap import MatchedOrder
    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.market_data.market_view import MarketView
    from marketsim.market.market_data.participant_view import ParticipantView


def to_money(value) -> Decimal:
    amount = Decimal(str(value))

    if not amount.is_finite():
        raise ValueError("Cash amount must be finite")

    return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def validate_update(quantity: int, cash: Price) -> None:
    if not math.isfinite(cash):
        raise ValueError(f"cash must be finite (not NaN or ±inf) as here: {cash}")

    if quantity <= 0:
        if cash < 0:
            raise ValueError("Cash cannot be negative if quantity is negative!")

    if quantity >= 0:
        if cash > 0:
            raise ValueError("Cash cannot be positive if quantity is positive!")


class Agent(ABC):
    # An agent is an investor operating on single market (investing in single security against their cash)

    def __init__(
        self,
        *,
        markets: list[Security],
        repository: Repository,
        group: str | None = None,
        name: str | None = None,
        configuration: dict | None,
        output_dir: Path | str = "tmp",
        base_currency: str = "PLN",
        fx_rate_provider: FXRateProvider | None = None,
        market_knowledge: dict[int, MarketKnowledge] | None = None,
        sim_time: int | None = None,
    ):
        # TODO: looks stupid, but we'll check later:
        # if self.sim_time is None or self.sim_time <= 0:
        #     raise ValueError(
        #         "Agent sim_time must be initialized by Simulator"
        #     )
        self.sim_time = sim_time
        self.agent_id = id_generator.next_agent()
        self.order_ids = id_generator.root_ids_for(self.agent_id)
        self.rng: np.random.Generator | None = None  # injected by Simulator.add_agents

        self.group = group  # previously group_name
        self.name = name if name is not None else f"{self.agent_id}_{self.group}"
        self.configuration = configuration

        self.markets = {market.asset_id: market for market in markets}  # converting to dict
        self.abandoned_markets = {}

        self.trade_history = {}  # dict of lists/dicts {time: [trades over that day, volume bought, volume sold]}

        self.portfolio_value = Price(0)
        self.portfolio_value_history = defaultdict(Price)

        self.position = {m_id: 0 for m_id in self.markets}  # TODO: stocks or all instruments?
        # for the MtM daily contracts:
        self.futures_position = {
            m_id: 0 for m_id, m in self.markets.items() if m.instrument_class == "future"
        }
        self.futures_value = {
            m_id: {
                "avg_initial_price": Price(0),
                "settlement_price": Price(0),
                "collateral": Price(0),
                "unsettled_pnl": Price(0),
            }
            for m_id in self.futures_position
        }

        # all assets:
        self.position_history = defaultdict(dict)
        self.position_history[0] = {
            m_id: 0 for m_id in self.markets
        }  # valid one day! {time: {asset_id: number_of_shares}}
        # at the end of tick
        self.position_history_df = None  # TODO: is needed as attribute - local var suffices?
        # futures (or derivatives):
        self.futures_position_history = defaultdict(dict)
        self.futures_position_history[0] = {
            m_id: 0 for m_id, m in self.markets.items() if m.instrument_class == "future"
        }
        self.futures_value_history = defaultdict(dict)

        # cash - multicurrency
        self.cash = {
            "USD": Price(0),
            "EUR": Price(0),
            "PLN": Price(0),
        }
        self.cash_history = defaultdict(dict)

        self.repository = repository

        self.eod_status = "open"  # open/closed  to make eod procedure idempotent
        # TODO: start with closed - no trading before sod() is finished !
        self.current_day = 0
        self.current_time = 0

        self.output_dir = output_dir
        self.base_currency = base_currency.upper()
        self.fx_rate_provider = fx_rate_provider

        self.market_knowledge = market_knowledge or {}

        self.logger = setup_agent_logger(agent=self, output_dir=self.output_dir)

        self.repository.save_agent(self)

    ####### init ends here  ###########

    @property
    def cash(self) -> dict:
        # raise
        return self._cash

    @cash.setter
    def cash(self, value: dict) -> None:
        # print(f"Agent {id(self)} cash: {self._cash} -> {value}")
        # traceback.print_stack(limit=2)
        self._cash = value

    @abstractmethod
    def get_id(self) -> int:
        return self.agent_id

    def next_order_id(self) -> int:
        """Allocate a root ID from this agent's lifetime-local sequence."""
        if not hasattr(self, "order_ids"):
            # Standalone fixtures may bypass Agent.__init__.
            self.order_ids = id_generator.root_ids_for(self.agent_id)
        return self.order_ids.next_root()

    def information_requirements(self) -> tuple[ObservationRequest, ...]:
        """Optional observation channels; public and own-account views are standard."""
        return ()

    @abstractmethod
    def take_action(
        self,
        *,
        market_views: Mapping[int, MarketView],
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        """Decide from detached observations and submit instructions via the gateway."""
        raise NotImplementedError

    @abstractmethod
    def get_pos_value(self) -> float:
        pass

    ##################################################################################
    ##              cash manipulation methods
    ##################################################################################

    def get_cash_balance(self, *, currency: str | None = None) -> Decimal:
        currency = currency or self.base_currency
        return Decimal(str(self.cash.get(currency, 0)))

    def credit_cash(self, *, amount: Decimal, currency: str = "PLN") -> None:
        amount = to_money(amount)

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
        amount = to_money(amount)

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

    def transfer_cash(
        self,
        *,
        recipient: "Agent",
        currency: str,
        amount: Price,
        allow_negative: bool = True,
    ) -> None:
        """Transfer cash between two agents."""
        amount = to_money(amount)

        if amount < 0:
            raise ValueError("Transfer amount cannot be negative")

        self.debit_cash(
            currency=currency,
            amount=amount,
            allow_negative=allow_negative,
        )

        recipient.credit_cash(
            currency=currency,
            amount=amount,
        )

    #### position manipulation

    def update_position(
        self, *, quantity: int, cash: Price, asset_id: int, currency: str = "PLN"
    ) -> None:
        validate_update(quantity=quantity, cash=cash)
        if asset_id not in self.position:
            raise ValueError(f"Position:  {self.position}. {asset_id} not in position")
        self.position[asset_id] += quantity
        # self.cash += cash
        if cash > 0:
            self.credit_cash(currency=currency, amount=cash)
        else:
            self.debit_cash(currency=currency, amount=-cash)

    def update_futures_position(
        self,
        *,
        quantity: int,
        contract: Future,
    ) -> None:
        """Apply a futures fill without losing P&L on partial/full closes.

        The settlement reference is the weighted opening reference for
        outstanding lots. Closing lots realize variation against that reference.
        New lots carry the execution price as their reference.
        """
        Agent._apply_futures_fill(
            self,
            asset_id=contract.asset_id,
            quantity=quantity,
            execution_price=Decimal(str(contract.last_traded_price)),
            multiplier=Decimal(str(contract.multiplier)),
            rate=Decimal(str(contract.margin_rate)),
            currency=contract.currency,
        )

    def _apply_futures_fill(
        self,
        *,
        asset_id: int,
        quantity: int,
        execution_price: Decimal,
        multiplier: Decimal,
        rate: Decimal,
        currency: str,
    ) -> None:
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

    def reset(self) -> None:
        self.position = {m_id: 0 for m_id in self.markets}
        # self.cash = Price(0) # TODO: is it ever needed?

    def is_market_maker(self) -> bool:
        raise  # this is utterly deprecated
        return False

    def record_valuation(self, current_time: int) -> None:
        self.current_time = current_time
        # Refresh unsettled variation as the futures market price changes.
        for asset_id, position in self.futures_position.items():
            if not position or asset_id not in self.markets:
                continue
            contract = self.markets[asset_id]
            values = self.futures_value[asset_id]
            values["unsettled_pnl"] = (
                Decimal(position)
                * Decimal(str(contract.multiplier))
                * (
                    Decimal(str(contract.last_traded_price))
                    - Decimal(str(values["settlement_price"]))
                )
            )
        # saving value of agents portfolio
        self.portfolio_value = self.calculate_portfolio_value()

        self.portfolio_value_history[current_time] = self.portfolio_value
        self.position_history[current_time] = copy.deepcopy(self.position)
        self.futures_position_history[current_time] = copy.deepcopy(self.futures_position)
        self.cash_history[current_time] = copy.deepcopy(self.cash)

    def record_trade(self, matched_order: MatchedOrder) -> None:
        """Standalone cash-instrument fill, using the existing market registry."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed trades must use apply_execution")
        market = self.markets[matched_order.order.asset_id]
        self._record_cash_fill(
            asset_id=matched_order.order.asset_id,
            tick=matched_order.time,
            quantity=matched_order.order.order_type * matched_order.order.quantity,
            price=Decimal(matched_order.price),
            multiplier=(
                Decimal(str(market.multiplier))
                if market.instrument_class == "option"
                else Decimal(1)
            ),
            currency=market.currency,
        )

    def record_futures_trade(self, matched_order: MatchedOrder) -> None:
        """Standalone futures fill; preserve the direct accounting fixture API."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed trades must use apply_execution")
        self.current_time = matched_order.time
        self.logger.info(f"Recording futures trade on futures {matched_order}")
        quantity = matched_order.order.order_type * matched_order.order.quantity
        asset_id = matched_order.order.asset_id
        self.update_futures_position(quantity=quantity, contract=self.markets[asset_id])
        self._record_fill_history(
            asset_id=asset_id, tick=matched_order.time, quantity=quantity, futures=True
        )

    def apply_execution(self, *, execution: ExecutionLeg, terms: SettlementTerms) -> None:
        """Apply a financially settled fill without consulting any live market."""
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
            self.current_time = execution.tick
            self.logger.info(f"Recording futures execution {execution}")
            self._apply_futures_fill(
                asset_id=execution.asset_id,
                quantity=quantity,
                execution_price=execution.price,
                multiplier=terms.multiplier,
                rate=terms.margin_rate,
                currency=terms.currency,
            )
            self._record_fill_history(
                asset_id=execution.asset_id, tick=execution.tick, quantity=quantity, futures=True
            )
        else:
            self._record_cash_fill(
                asset_id=execution.asset_id,
                tick=execution.tick,
                quantity=quantity,
                price=execution.price,
                multiplier=terms.multiplier,
                currency=terms.currency,
            )

    def _record_cash_fill(
        self,
        *,
        asset_id: int,
        tick: int,
        quantity: int,
        price: Decimal,
        multiplier: Decimal,
        currency: str,
    ) -> None:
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

    ######### accounting and eod/sod valuations

    def calculate_portfolio_value(self, *, day: int | None = None) -> Decimal:
        # returns valuation of current portfolio as of given day.
        # but currently works reliably for the current day
        if day is None:
            day = self.current_day
        if self.fx_rate_provider is None:
            raise ValueError("FXRateProvider is required for portfolio valuation")

        total = Decimal("0")

        # Cash balances
        for currency, balance in self.cash.items():
            if balance == 0:
                continue
            # Convert nonzero balance
            total += self.fx_rate_provider.convert(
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

            market = self.markets[asset_id]

            # Futures are valued separately through collateral and unsettled P&L.
            if market.instrument_class == "future":
                continue

            native_value = Decimal(quantity) * Decimal(str(market.last_traded_price))
            if market.instrument_class == "option":
                native_value *= Decimal(str(market.multiplier))

            total += self.fx_rate_provider.convert(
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

            market = self.markets[asset_id]

            total += self.fx_rate_provider.convert(
                native_value,
                day=day,
                base=market.currency,
                quote=self.base_currency,
            )

        if total < Decimal("-1000000"):
            self.logger.warning(
                "Large negative portfolio value: "
                f"agent={self.agent_id}, "
                f"day={day}, "
                f"equity={total}, "
                f"cash={self.cash}, "
                f"futures_positions={self.futures_position}, "
                f"futures_values={self.futures_value}"
            )
        return total.quantize(Decimal("0.01"))

    def settle(self, contract: Future) -> None:
        # final day settlement
        ft_val = self.futures_value[contract.asset_id]
        freed_cash = ft_val["collateral"] + ft_val["unsettled_pnl"]
        if freed_cash > 0:
            self.credit_cash(currency=contract.currency, amount=freed_cash)
        else:
            self.debit_cash(currency=contract.currency, amount=-freed_cash)
        # what about settlement_price?
        self.futures_position[contract.asset_id] = 0
        self.futures_value.pop(contract.asset_id)  # delete the contract from analysis
        self.abandoned_markets[contract.asset_id] = contract
        self.markets.pop(contract.asset_id)
        # TODO: porftolio value

    def settle_futures_mtm(self) -> None:
        """
        Settle daily variation margin for all active futures.

        Each contract is settled against its previous
        settlement reference price.
        """
        for asset_id, position in self.futures_position.items():
            if position == 0:
                continue

            contract = self.markets[asset_id]
            values = self.futures_value[asset_id]

            previous_price = values["settlement_price"]
            current_price = contract.last_traded_price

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

    def sod(self) -> None:
        SessionContext.require(SessionPhase.PARTICIPANT_INITIALIZATION, day=self.current_day)
        self.logger.info(
            f"Starting agent {self.agent_id} Start-of-Day procedure of day: {self.current_day}"
        )
        self.current_time = 0

        self.portfolio_value_history = defaultdict(Price)
        self.cash_history = defaultdict(dict)

        # drop expired securities from portfolio
        expired_securities = {
            m_id: market for m_id, market in self.markets.items() if market.status == "expired"
        }
        # or not "active" ?
        for m_id, market in expired_securities.items():
            self.markets.pop(m_id)
            self.abandoned_markets[m_id] = market

        self.logger.info(
            "After removing expired securities agent will be active on the following markets:"
        )
        self.logger.info(self.markets)

        self.position_history = defaultdict(dict)
        self.position_history[0] = {m_id: 0 for m_id in self.markets}

        self.futures_position_history[0] = {
            m_id: 0 for m_id, market in self.markets.items() if market.instrument_class == "future"
        }
        self.futures_value_history[0] = {}

        self.eod_status = "open"
        self.logger.info(
            f"Start-of-Day agent {self.agent_id} procedure of day: {self.current_day} completed."
        )

    def eod(self) -> None:
        """Standalone closing; Simulator executes the hooks across all participants."""
        SessionContext.require_unmanaged()
        if self.eod_status == "closed":
            return
        self.settle_eod()
        self.value_eod()
        self.persist_eod()

    def settle_eod(self) -> None:
        if self.eod_status == "closed":
            return
        SessionContext.require(SessionPhase.CONTRACT_SETTLEMENT, day=self.current_day)
        if self.eod_status != "open":
            raise RuntimeError(f"Cannot settle participant in state {self.eod_status}")
        self.eod_status = "closing"
        self.settle_futures_mtm()

    def capture_eod_history(self) -> None:
        """Optional strategy history hook, after market histories are finalized."""

    def value_eod(self) -> None:
        if self.eod_status == "closed":
            return
        SessionContext.require(SessionPhase.PORTFOLIO_VALUATION, day=self.current_day)
        if self.eod_status != "closing":
            raise RuntimeError(f"Cannot value participant in state {self.eod_status}")
        self.capture_eod_history()
        self.portfolio_value = self.calculate_portfolio_value(day=self.current_day)
        self.current_day += 1
        self.eod_status = "valued"

    def persist_eod(self) -> None:
        if self.eod_status == "closed":
            return
        SessionContext.require(SessionPhase.PARTICIPANT_PERSISTENCE, day=self.current_day - 1)
        if self.eod_status == "valued":
            self.logger.info(
                f"Starting agent {self.agent_id} EoD persistence of day: {self.current_day - 1}"
            )
            self.eod_status = "closed"

            # make position history a DF to enable quick filtering
            self.position_history_df = (
                pd.DataFrame.from_dict(self.position_history, orient="index")
                .rename_axis("time_tick")
                .reset_index()
                .melt(
                    id_vars="time_tick",
                    var_name="asset_id",
                    value_name="position",
                )
            )

            self.position_history_df["agent_id"] = self.agent_id
            self.position_history_df["day"] = self.current_day - 1

            self.logger.info(f"Position_history_df: {self.position_history_df.head()}")
            self.repository.save_position_history(position_history_df=self.position_history_df)

            # and futures history
            self.futures_position_history_df = (
                pd.DataFrame.from_dict(self.futures_position_history, orient="index")
                .rename_axis("time_tick")
                .reset_index()
                .melt(
                    id_vars="time_tick",
                    var_name="asset_id",
                    value_name="position",
                )
            )

            self.futures_position_history_df["agent_id"] = self.agent_id
            self.futures_position_history_df["day"] = self.current_day - 1

            self.logger.info(
                f"futures_position_history_df: {self.futures_position_history_df.head()}"
            )
            self.repository.save_futures_position_history(
                position_history_df=self.futures_position_history_df
            )

            futures_position_df = pd.DataFrame(
                self.futures_position.items(),
                columns=["asset_id", "position"],
            )
            futures_position_df["agent_id"] = self.agent_id
            futures_position_df["day"] = self.current_day - 1
            self.logger.info("")
            self.repository.save_eod_futures_position(eod_position_df=futures_position_df)

            # saving the values of futures
            rows = []
            for time_tick, contracts in self.futures_value_history.items():
                for asset_id, values in contracts.items():
                    rows.append(
                        {
                            "day": self.current_day - 1,
                            "time_tick": time_tick,
                            "agent_id": self.agent_id,
                            "asset_id": asset_id,
                            "position": self.futures_position_history.get(time_tick, {}).get(
                                asset_id, 0
                            ),
                            **values,
                        }
                    )
            if rows:
                # unbelievable - can this happen for agents not trading futures?
                futures_value_history_df = pd.DataFrame(rows)
                self.repository.save_futures_value_history(
                    futures_value_df=futures_value_history_df
                )

            eod_futures_value_df = pd.DataFrame(
                [
                    {
                        "day": self.current_day - 1,
                        "agent_id": self.agent_id,
                        "asset_id": asset_id,
                        "position": self.futures_position.get(asset_id, 0),
                        **values,
                    }
                    for asset_id, values in self.futures_value.items()
                ]
            )
            if not eod_futures_value_df.empty:
                self.logger.info(f"Save eod_futures_value_df: {eod_futures_value_df}")
                self.repository.save_eod_futures_value(eod_futures_value_df=eod_futures_value_df)

            eod_position_df = pd.DataFrame(
                self.position.items(),
                columns=["asset_id", "position"],
            )
            eod_position_df["agent_id"] = self.agent_id
            eod_position_df["day"] = self.current_day - 1
            self.repository.save_eod_position(eod_position_df=eod_position_df)

            # portfolio_value_history:
            # by SQL or in Python?

            value_history_df = pd.DataFrame.from_dict(
                self.portfolio_value_history, orient="index", columns=["portfolio_value"]
            )
            value_history_df["time_tick"] = value_history_df.index
            value_history_df["day"] = self.current_day - 1
            value_history_df["agent_id"] = self.agent_id
            self.logger.info(f"Portfolio value history: {value_history_df.head()}")

            self.repository.save_portfolio_value_history(
                portfolio_value_history_df=value_history_df
            )

            # cash history
            cash_history_df = pd.DataFrame.from_dict(
                self.cash_history, orient="index", columns=["cash", "currency"]
            )
            cash_history_df["time_tick"] = cash_history_df.index
            cash_history_df["day"] = self.current_day - 1
            cash_history_df["agent_id"] = self.agent_id

            self.logger.info(f"Cash history: {cash_history_df.head()}")

            self.repository.save_cash_history(cash_history_df=cash_history_df)

            # save eod_cash and eod_portfolio_value
            rows = []
            for ccy, amount in self.get_cash_balance_all_currencies().items():
                rows.append(
                    {
                        "day": self.current_day - 1,
                        "agent_id": self.agent_id,
                        "cash": amount,
                        "currency": ccy,
                    }
                )
            eod_cash_df = pd.DataFrame(rows)
            self.logger.info(f"eod_cash_df: {eod_cash_df.head()}")
            self.repository.save_eod_cash(eod_cash_df=eod_cash_df)

            # Persist the value computed at the portfolio valuation barrier.
            eod_portfolio_value_df = pd.DataFrame(
                [
                    {
                        "day": self.current_day - 1,
                        "agent_id": self.agent_id,
                        "portfolio_value": self.portfolio_value,
                    }
                ]
            )
            self.logger.info(f"eod_portfolio_value_df: {eod_portfolio_value_df.head()}")
            self.repository.save_eod_portfolio_value(eod_portfolio_value_df=eod_portfolio_value_df)

            # Persist performance only after EoD equity and positions are committed.
            from marketsim.database.risk.performance_store import record_performance

            record_performance(self, day=self.current_day - 1)

            self.logger.info(
                f"EoD agent {self.agent_id} procedure of day: {self.current_day - 1} completed."
            )
        else:
            raise ValueError(f"Unknown eod status: {self.eod_status}")

    def _infer_calendar_dates(self, n_steps: int) -> list[str] | None:
        if n_steps <= 0:
            return None

        output_dir = Path(self.output_dir)
        candidate_paths = [
            output_dir / "run_snapshot.json",
            output_dir / "saved_config.json",
            output_dir / "run_config.json",
            output_dir.parent / "run_snapshot.json",
            output_dir.parent / "saved_config.json",
            output_dir.parent / "run_config.json",
        ]

        for path in candidate_paths:
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text())
            except Exception:
                continue

            date_list = None
            for key in ("simulation_dates", "trading_dates", "dates"):
                values = data.get(key)
                if isinstance(values, list) and values:
                    date_list = [str(value) for value in values[:n_steps]]
                    break
            if date_list:
                return date_list

            start_value = None
            for key in ("simulation_start_date", "start_date", "first_simulation_date"):
                if key in data and data[key]:
                    start_value = data[key]
                    break
            if start_value is not None:
                try:
                    start = datetime.fromisoformat(str(start_value)).date()
                except ValueError:
                    continue
                dates = []
                current = start
                while len(dates) < n_steps:
                    if current.weekday() < 5:
                        dates.append(current.isoformat())
                    current += timedelta(days=1)
                return dates

        return None

    def show_summary(self) -> None:
        agent_output_file = f"{self.output_dir}/agents_multimarket/{self.agent_id}_{str(self)}.png"

        positions_df = self.repository.get_eod_positions(agent_id=self.agent_id)
        positions_df.rename(columns={"day": "time_step"}, inplace=True)

        futures_positions_df = self.repository.get_eod_futures_positions(agent_id=self.agent_id)
        futures_positions_df.rename(columns={"day": "time_step"}, inplace=True)

        positions_df = (
            pd.concat([futures_positions_df, positions_df], ignore_index=True)
            .drop_duplicates(subset=["time_step", "asset_id"], keep="first")
            .sort_values(["time_step", "asset_id"])
            .reset_index(drop=True)
        )

        self.logger.info(f"Plotting eod positions for {self.agent_id} ...")
        eod_cash_df = self.repository.get_eod_cash(agent_id=self.agent_id)
        eod_cash_df.rename(columns={"day": "time_step"}, inplace=True)

        eod_portfolio_values_df = self.repository.get_eod_portfolio_values(agent_id=self.agent_id)
        eod_portfolio_values_df.rename(columns={"day": "time_step"}, inplace=True)

        labels_map = {asset_id: security.short_name for asset_id, security in self.markets.items()}
        for m_id, market in self.abandoned_markets.items():
            labels_map[m_id] = market.short_name

        market_map = dict(self.markets)
        market_map.update(self.abandoned_markets)
        trade_activity = load_agent_daily_trade_value(
            repository=self.repository, agent_id=self.agent_id
        )
        n_steps = 0
        if not eod_portfolio_values_df.empty:
            n_steps = int(eod_portfolio_values_df["time_step"].nunique())
        elif not positions_df.empty:
            n_steps = int(positions_df["time_step"].nunique())
        calendar_dates = self._infer_calendar_dates(n_steps=n_steps)

        plot_agent_history_multicurrency(
            position_history=positions_df,
            cash_history=eod_cash_df,
            value_history=eod_portfolio_values_df,
            output_file=agent_output_file,
            title=f"Agent {self.agent_id} {str(self)} summary",
            labels_map=labels_map,
            time_label="Simulation day",
            markets_map=market_map,
            calendar_dates=calendar_dates,
            trade_activity=trade_activity,
            reporting_currency=self.base_currency,
            fx_rate_provider=self.fx_rate_provider,
        )

    def __str__(self) -> str:
        return f"{self.agent_id}_{self.group}"

    def get_market_knowledge(self, asset_id: int) -> MarketKnowledge:
        return self.market_knowledge.get(asset_id)

    def get_order_mean_volume(
        self,
        asset_id: int,
        fallback: float,
    ) -> float:
        """Calculate an agent's mean order size for one asset.

        volume_fraction: share of historical daily volume targeted
                         per agent across its expected daily orders.
        sim_time: ticks per simulation day.
        """
        cfg = self.configuration or {}
        fraction = cfg.get("volume_fraction")

        if fraction is None:
            return float(fallback)

        fraction = float(fraction)
        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("volume_fraction must be in (0, 1]")

        market = self.markets[asset_id]
        if market.instrument_class == "stock":
            regime = getattr(self, "volume_regime", None)
            regime_factor = regime.factor(self.current_day, asset_id) if regime is not None else 1.0

            return calibrated_mean_order_size(
                historical_ohlcv=getattr(market, "historical_ohlcv", None),
                fraction=fraction,
                ticks_per_day=int(self.sim_time),
                arrival_probability=float(cfg.get("lam", 1.0)),
                fallback=float(fallback),
                regime_factor=float(regime_factor),
            )

        market = self.markets[asset_id]
        history = getattr(market, "historical_ohlcv", None)
        if history is None or history.empty or "volume" not in history:
            return float(fallback)

        volumes = pd.to_numeric(history["volume"], errors="coerce")
        volumes = volumes.dropna()
        volumes = volumes[(volumes >= 0) & volumes.map(math.isfinite)]
        if volumes.empty:
            return float(fallback)

        knowledge = self.get_market_knowledge(asset_id)
        if knowledge is None:
            return float(fallback)

        daily_volume = float(knowledge.expected_volume())

        if not math.isfinite(daily_volume) or daily_volume <= 0:
            return float(fallback)
        sim_time = int(self.sim_time)
        activity = float(cfg.get("lam", 1.0))

        if sim_time <= 0 or not 0 < activity <= 1:
            raise ValueError("Invalid sim_time or lam")

        expected_orders = sim_time * activity

        mean_volume = daily_volume * fraction / expected_orders

        regime = getattr(self, "volume_regime", None)

        if regime is not None and market.instrument_class == "stock":
            mean_volume *= regime.factor(
                day=self.current_day,
                asset_id=asset_id,
            )

        return max(0.0, mean_volume)

    def get_order_price_std(
        self,
        asset_id: int,
        fallback: float,
    ) -> float:
        """Absolute price dispersion derived from daily volatility."""
        knowledge = self.get_market_knowledge(asset_id)

        if knowledge is None:
            return float(fallback)

        volatility = float(knowledge.expected_volatility())
        last_price = float(self.markets[asset_id].last_traded_price)

        scale = float(self.configuration.get("historical_volatility_scale", 0.1))

        if (
            not math.isfinite(volatility)
            or not math.isfinite(last_price)
            or not math.isfinite(scale)
            or volatility <= 0
            or last_price <= 0
            or scale <= 0
        ):
            return float(fallback)

        return last_price * volatility * scale

    def get_order_quantity(
        self,
        asset_id: int,
        fallback: float,
        max_quantity: int | None = None,
    ) -> int:
        market = self.markets[asset_id]

        mean = self.get_order_mean_volume(
            asset_id,
            fallback=fallback,
        )

        if not math.isfinite(mean) or mean <= 0:
            mean = float(fallback)

        # Instrument-specific adjustments are delegated to subclasses.
        mean *= self.get_order_volume_multiplier(asset_id)

        if (
            market.instrument_class == "future"
            and self.configuration.get("volume_basis", "historical") == "notional"
        ):
            multiplier = float(market.multiplier)
            if not math.isfinite(multiplier) or multiplier <= 0:
                raise ValueError("Invalid futures contract multiplier")
            mean /= multiplier

        if mean <= 0:
            return 0

        quantity = int(poisson(self, mean, purpose="order_quantity", asset_id=asset_id))

        if max_quantity is not None:
            quantity = min(quantity, int(max_quantity))

        return max(0, quantity)

    def get_order_volume_multiplier(self, asset_id: int) -> float:
        return 1.0
