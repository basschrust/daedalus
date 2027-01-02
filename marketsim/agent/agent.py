from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from marketsim.agent.helpers.rng import poisson
from marketsim.agent.helpers.stock_volume_calibration import calibrated_mean_order_size
from marketsim.database.agent_execution_activity import load_agent_daily_trade_value
from marketsim.database.risk import performance_store
from marketsim.loggers.basic import setup_agent_logger
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.market.knowledge.market_knowledge import MarketKnowledge
from marketsim.market.market_data.lifecycle_view import InstrumentLifecycleView
from marketsim.market.market_data.observation_requirements import ObservationRequest
from marketsim.market.price import Price
from marketsim.plot.agent_portfolio_report import (
    plot_agent_history_multicurrency,
)
from marketsim.plot.report_session import ReportSession
from marketsim.portfolio.account import Portfolio, PortfolioMark
from marketsim.portfolio.persistence import PortfolioPersistence
from marketsim.settlement.daily import ExpiryBatch, VariationMarginBatch
from marketsim.settlement.engine import SettlementEngine
from marketsim.settlement.execution import ExecutionLeg, SettlementTerms
from marketsim.utils.id_generator import id_generator
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.session_phases import SessionContext, SessionPhase

if TYPE_CHECKING:
    from collections.abc import Mapping

    from database.connectors.duckdb_storage import Repository

    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.instruments.future import Future
    from marketsim.market.instruments.security import Security
    from marketsim.market.market_data.market_view import MarketView
    from marketsim.market.market_data.participant_view import ParticipantView


class Agent(ABC):
    # An agent is an investor operating on single market (investing in single security against their cash)

    # Explicit process-decision projection: no repositories, instrument
    # subscriptions, portfolio histories or shared calibration objects.
    decision_configuration_fields = ("configuration", "group", "sim_time")
    decision_state_fields = ("order_ids", "rng", "rng_streams")
    decision_feedback_fields: tuple[str, ...] = ()

    # Relative bootstrap cost for the scheduler, not a strategy parameter.
    # Measured per-agent workloads supersede this hint after a session.
    decision_workload_hint: int = 10

    def __init__(
        self,
        *,
        markets: list[Security | InstrumentLifecycleView],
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
        self.markets = {market.asset_id: market for market in markets}
        self.portfolio = Portfolio(
            agent_id=id_generator.next_agent(),
            instrument_classes={
                asset_id: market.instrument_class for asset_id, market in self.markets.items()
            },
            base_currency=base_currency,
        )
        self.order_ids = id_generator.root_ids_for(self.agent_id)
        self.rng: np.random.Generator | None = None  # injected by Simulator.add_agents

        self.group = group  # previously group_name
        self.name = name if name is not None else f"{self.agent_id}_{self.group}"
        self.configuration = configuration

        self.abandoned_markets = {}

        self.repository = repository

        self.eod_status = "open"  # open/closed  to make eod procedure idempotent
        # TODO: start with closed - no trading before sod() is finished !

        self.output_dir = output_dir
        self.fx_rate_provider = fx_rate_provider

        self.market_knowledge = market_knowledge or {}

        self.logger = setup_agent_logger(agent=self, output_dir=self.output_dir)

        self.repository.save_agent(self)

    def bind_market_lifecycle(self, *, views: Mapping[int, InstrumentLifecycleView]) -> None:
        """Replace constructor subscriptions and aliases with detached records.

        The coordinator calls this before registration completes and at explicit
        valuation/session barriers. The local dictionaries preserve order.
        """
        updates: dict[str, dict[int, InstrumentLifecycleView]] = {}
        for name in (
            "markets",
            "abandoned_markets",
            "option_markets",
            "underlying_markets",
            "hedge_futures",
        ):
            subscriptions = getattr(self, name, None)
            if subscriptions is not None:
                detached = {asset_id: views[asset_id] for asset_id in subscriptions}
                if any(type(view) is not InstrumentLifecycleView for view in detached.values()):
                    raise TypeError(
                        "Lifecycle publication must contain detached instrument records"
                    )
                updates[name] = detached
        for name, detached in updates.items():
            setattr(self, name, detached)

    ####### init ends here  ###########

    # Transitional lifecycle/reporting accessors: there is only one financial state.
    @property
    def agent_id(self) -> int:
        return self.portfolio.agent_id

    @agent_id.setter
    def agent_id(self, value: int) -> None:
        self.portfolio.agent_id = value

    @property
    def base_currency(self) -> str:
        return self.portfolio.base_currency

    @base_currency.setter
    def base_currency(self, value: str) -> None:
        self.portfolio.base_currency = value

    @property
    def current_day(self) -> int:
        return self.portfolio.current_day

    @current_day.setter
    def current_day(self, value: int) -> None:
        self.portfolio.current_day = value

    @property
    def current_time(self) -> int:
        return self.portfolio.current_time

    @current_time.setter
    def current_time(self, value: int) -> None:
        self.portfolio.current_time = value

    @property
    def cash(self) -> dict[str, Decimal]:
        return self.portfolio.cash

    @cash.setter
    def cash(self, value: dict[str, Decimal]) -> None:
        self.portfolio.cash = value

    @property
    def position(self) -> dict[int, int]:
        return self.portfolio.position

    @position.setter
    def position(self, value: dict[int, int]) -> None:
        self.portfolio.position = value

    @property
    def futures_position(self) -> dict[int, int]:
        return self.portfolio.futures_position

    @futures_position.setter
    def futures_position(self, value: dict[int, int]) -> None:
        self.portfolio.futures_position = value

    @property
    def futures_value(self) -> dict[int, dict[str, Decimal]]:
        return self.portfolio.futures_value

    @futures_value.setter
    def futures_value(self, value: dict[int, dict[str, Decimal]]) -> None:
        self.portfolio.futures_value = value

    @property
    def portfolio_value(self) -> Decimal:
        return self.portfolio.portfolio_value

    @portfolio_value.setter
    def portfolio_value(self, value: Decimal) -> None:
        self.portfolio.portfolio_value = value

    @property
    def portfolio_value_history(self) -> dict[int, Decimal]:
        return self.portfolio.portfolio_value_history

    @portfolio_value_history.setter
    def portfolio_value_history(self, value: dict[int, Decimal]) -> None:
        self.portfolio.portfolio_value_history = value

    @property
    def cash_history(self) -> dict[int, dict[str, Decimal]]:
        return self.portfolio.cash_history

    @cash_history.setter
    def cash_history(self, value: dict[int, dict[str, Decimal]]) -> None:
        self.portfolio.cash_history = value

    @property
    def position_history(self) -> dict[int, dict[int, int]]:
        return self.portfolio.position_history

    @position_history.setter
    def position_history(self, value: dict[int, dict[int, int]]) -> None:
        self.portfolio.position_history = value

    @property
    def futures_position_history(self) -> dict[int, dict[int, int]]:
        return self.portfolio.futures_position_history

    @futures_position_history.setter
    def futures_position_history(self, value: dict[int, dict[int, int]]) -> None:
        self.portfolio.futures_position_history = value

    @property
    def futures_value_history(self) -> dict[int, dict[int, dict[str, Decimal]]]:
        return self.portfolio.futures_value_history

    @futures_value_history.setter
    def futures_value_history(self, value: dict[int, dict[int, dict[str, Decimal]]]) -> None:
        self.portfolio.futures_value_history = value

    @property
    def trade_history(self) -> dict[int, dict[int, dict[str, int]]]:
        return self.portfolio.trade_history

    @trade_history.setter
    def trade_history(self, value: dict[int, dict[int, dict[str, int]]]) -> None:
        self.portfolio.trade_history = value

    @property
    def position_history_df(self) -> pd.DataFrame | None:
        return self.portfolio.position_history_df

    @property
    def futures_position_history_df(self) -> pd.DataFrame | None:
        return self.portfolio.futures_position_history_df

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
        return self.portfolio.get_cash_balance(currency=currency)

    def credit_cash(self, *, amount: Decimal, currency: str = "PLN") -> None:
        self.portfolio.credit_cash(amount=amount, currency=currency)

    def debit_cash(
        self,
        *,
        amount: Decimal,
        currency: str = "PLN",
        allow_negative: bool = True,
    ) -> None:
        self.portfolio.debit_cash(amount=amount, currency=currency, allow_negative=allow_negative)

    def get_cash_balance_all_currencies(self) -> dict:
        return self.portfolio.get_cash_balance_all_currencies()

    def transfer_cash(
        self,
        *,
        recipient: "Agent",
        currency: str,
        amount: Price,
        allow_negative: bool = True,
    ) -> None:
        """Transfer cash between two agents."""
        self.portfolio.transfer_cash(
            recipient=recipient.portfolio,
            currency=currency,
            amount=amount,
            allow_negative=allow_negative,
        )

    #### position manipulation

    def update_position(
        self, *, quantity: int, cash: Price, asset_id: int, currency: str = "PLN"
    ) -> None:
        self.portfolio.update_position(
            quantity=quantity, cash=cash, asset_id=asset_id, currency=currency
        )

    def update_futures_position(
        self,
        *,
        quantity: int,
        contract: Future,
    ) -> None:
        self.portfolio.apply_futures_fill(
            asset_id=contract.asset_id,
            quantity=quantity,
            execution_price=Decimal(str(contract.last_traded_price)),
            multiplier=Decimal(str(contract.multiplier)),
            rate=Decimal(str(contract.margin_rate)),
            currency=contract.currency,
        )

    def reset(self) -> None:
        self.position = {m_id: 0 for m_id in self.markets}
        # self.cash = Price(0) # TODO: is it ever needed?

    def is_market_maker(self) -> bool:
        raise  # this is utterly deprecated
        return False

    def record_valuation(self, current_time: int) -> None:
        self.portfolio.record_valuation(
            current_time=current_time,
            marks=self._portfolio_marks(refresh_futures=True),
            fx_rate_provider=self.fx_rate_provider,
        )
        self._warn_negative_equity(self.portfolio_value, day=self.current_day)

    def on_execution(self, *, execution: ExecutionLeg, terms: SettlementTerms) -> None:
        """Strategy feedback after financial settlement; no accounting responsibility."""

    ######### accounting and eod/sod valuations

    def calculate_portfolio_value(self, *, day: int | None = None) -> Decimal:
        # returns valuation of current portfolio as of given day.
        # but currently works reliably for the current day
        if day is None:
            day = self.current_day
        total = self.portfolio.calculate_value(
            marks=self._portfolio_marks(),
            fx_rate_provider=self.fx_rate_provider,
            day=day,
        )
        self._warn_negative_equity(total, day=day)
        return total

    def _portfolio_marks(self, *, refresh_futures: bool = False) -> dict[int, PortfolioMark]:
        # Only positions that contribute (or can accrue variation) need marks.
        asset_ids = {asset_id for asset_id, quantity in self.position.items() if quantity}
        if refresh_futures:
            asset_ids.update(
                asset_id
                for asset_id, quantity in self.futures_position.items()
                if quantity and asset_id in self.markets
            )
        asset_ids.update(
            asset_id
            for asset_id, values in self.futures_value.items()
            if Decimal(str(values["collateral"])) + Decimal(str(values["unsettled_pnl"])) != 0
        )
        marks = {}
        for asset_id in asset_ids:
            market = self.markets[asset_id]
            kind = market.instrument_class
            marks[asset_id] = PortfolioMark(
                asset_id=asset_id,
                instrument_class=kind,
                currency=market.currency,
                price=Decimal(str(market.last_traded_price)),
                multiplier=(
                    Decimal(str(market.multiplier)) if kind in ("future", "option") else Decimal(1)
                ),
            )
        return marks

    def _warn_negative_equity(self, total: Decimal, *, day: int) -> None:
        if total < Decimal("-1000000"):
            self.logger.warning(
                "Large negative portfolio value: "
                f"agent={self.agent_id}, day={day}, equity={total}, cash={self.cash}, "
                f"futures_positions={self.futures_position}, futures_values={self.futures_value}"
            )

    def settle(self, contract: Future) -> None:
        """Standalone final settlement of one participant's future."""
        SessionContext.require_unmanaged()
        batch = ExpiryBatch(
            day=self.current_day,
            terms=SettlementTerms.from_market(market=contract),
            participant_ids=(self.agent_id,),
        )
        SettlementEngine(day=self.current_day).settle_batch(
            batch=batch, portfolios={self.agent_id: self.portfolio}
        )
        self.retire_expired_future(contract=contract)

    def retire_expired_future(self, *, contract: Future | InstrumentLifecycleView) -> None:
        """Subscription bookkeeping only; settlement has already completed."""
        SessionContext.require(SessionPhase.CONTRACT_SETTLEMENT, day=self.current_day)
        # Move the existing subscription record, never retain an external
        # contract object supplied to this lifecycle acknowledgement.
        self.abandoned_markets[contract.asset_id] = self.markets.pop(contract.asset_id)

    def _variation_margin_batch(self) -> VariationMarginBatch:
        return VariationMarginBatch(
            day=self.current_day,
            agent_id=self.agent_id,
            marks=tuple(
                PortfolioMark(
                    asset_id=asset_id,
                    instrument_class="future",
                    currency=contract.currency,
                    price=Decimal(str(contract.last_traded_price)),
                    multiplier=Decimal(str(contract.multiplier)),
                )
                for asset_id, quantity in self.futures_position.items()
                if quantity
                for contract in (self.markets[asset_id],)
            ),
        )

    def settle_futures_mtm(self) -> None:
        """Standalone variation-margin adapter."""
        SessionContext.require_unmanaged()
        SettlementEngine(day=self.current_day).settle_batch(
            batch=self._variation_margin_batch(),
            portfolios={self.agent_id: self.portfolio},
        )

    def sod(self) -> None:
        SessionContext.require(SessionPhase.PARTICIPANT_INITIALIZATION, day=self.current_day)
        self.logger.info(
            f"Starting agent {self.agent_id} Start-of-Day procedure of day: {self.current_day}"
        )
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

        self.portfolio.initialize_session(
            instrument_classes={
                asset_id: market.instrument_class for asset_id, market in self.markets.items()
            }
        )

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

    def prepare_eod_settlement(self) -> VariationMarginBatch | None:
        """Advance the lifecycle and publish closing marks, without accounting."""
        if self.eod_status == "closed":
            return None
        SessionContext.require(SessionPhase.CONTRACT_SETTLEMENT, day=self.current_day)
        if self.eod_status != "open":
            raise RuntimeError(f"Cannot settle participant in state {self.eod_status}")
        batch = self._variation_margin_batch()
        self.eod_status = "closing"
        return batch

    def settle_eod(self) -> None:
        """Standalone lifecycle adapter, using the same settlement engine."""
        SessionContext.require_unmanaged()
        batch = self.prepare_eod_settlement()
        if batch is not None:
            SettlementEngine(day=self.current_day).settle_batch(
                batch=batch, portfolios={self.agent_id: self.portfolio}
            )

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

            PortfolioPersistence.persist(
                portfolio=self.portfolio,
                repository=self.repository,
                logger=self.logger,
                day=self.current_day - 1,
            )

            # EoD equity and positions must already be visible on this connection.
            # Managed EoD may commit the whole participant phase together.
            performance_store.record_performance(self, day=self.current_day - 1)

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
        report = ReportSession.current(repository=self.repository)
        repository = report.data if report is not None else self.repository
        agent_output_file = f"{self.output_dir}/agents_multimarket/{self.agent_id}_{str(self)}.png"

        with PhaseTimings.report_measure("db.positions"):
            positions_df = repository.get_eod_positions(agent_id=self.agent_id)
        positions_df.rename(columns={"day": "time_step"}, inplace=True)

        with PhaseTimings.report_measure("db.futures_positions"):
            futures_positions_df = repository.get_eod_futures_positions(agent_id=self.agent_id)
        futures_positions_df.rename(columns={"day": "time_step"}, inplace=True)

        with PhaseTimings.report_measure("prepare.positions"):
            positions_df = (
                pd.concat([futures_positions_df, positions_df], ignore_index=True)
                .drop_duplicates(subset=["time_step", "asset_id"], keep="first")
                .sort_values(["time_step", "asset_id"])
                .reset_index(drop=True)
            )

        self.logger.info(f"Plotting eod positions for {self.agent_id} ...")
        with PhaseTimings.report_measure("db.cash"):
            eod_cash_df = repository.get_eod_cash(agent_id=self.agent_id)
        eod_cash_df.rename(columns={"day": "time_step"}, inplace=True)

        with PhaseTimings.report_measure("db.portfolio_values"):
            eod_portfolio_values_df = repository.get_eod_portfolio_values(agent_id=self.agent_id)
        eod_portfolio_values_df.rename(columns={"day": "time_step"}, inplace=True)

        with PhaseTimings.report_measure("prepare.market_metadata"):
            labels_map = {
                asset_id: security.short_name for asset_id, security in self.markets.items()
            }
            for m_id, market in self.abandoned_markets.items():
                labels_map[m_id] = market.short_name

            market_map = dict(self.markets)
            market_map.update(self.abandoned_markets)
            # Reporting reads EOD series from our repository, not a live venue.
            market_map = {
                asset_id: SimpleNamespace(
                    asset_id=asset_id,
                    instrument_class=market.instrument_class,
                    short_name=market.short_name,
                    currency=market.currency,
                    multiplier=getattr(market, "multiplier", 1),
                    repository=self.repository,
                )
                if isinstance(market, InstrumentLifecycleView)
                else market
                for asset_id, market in market_map.items()
            }
        with PhaseTimings.report_measure("db.trade_activity"):
            trade_activity = (
                report.data.trade_activity(agent_id=self.agent_id)
                if report is not None
                else load_agent_daily_trade_value(
                    repository=self.repository, agent_id=self.agent_id
                )
            )
        with PhaseTimings.report_measure("prepare.calendar"):
            n_steps = 0
            if not eod_portfolio_values_df.empty:
                n_steps = int(eod_portfolio_values_df["time_step"].nunique())
            elif not positions_df.empty:
                n_steps = int(positions_df["time_step"].nunique())
            calendar_dates = self._infer_calendar_dates(n_steps=n_steps)

        inputs = dict(
            position_history=positions_df,
            cash_history=eod_cash_df,
            value_history=eod_portfolio_values_df,
            output_file=agent_output_file,
            title=f"Agent {self.agent_id} {str(self)} summary",
            labels_map=labels_map,
            markets_map=market_map,
            calendar_dates=calendar_dates,
            trade_activity=trade_activity,
            reporting_currency=self.base_currency,
            fx_rate_provider=self.fx_rate_provider,
        )
        if (
            report is not None
            and (self.fx_rate_provider is None or type(self.fx_rate_provider) is FXRateProvider)
            and all(
                getattr(market, "repository", None) is self.repository
                for market in market_map.values()
            )
        ):
            report.agent_report(**inputs)
        else:
            # Standalone/custom providers keep their existing synchronous path.
            with PhaseTimings.report_measure("plot"):
                plot_agent_history_multicurrency(**inputs, time_label="Simulation day")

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
