from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import nullcontext
from contextvars import Context, copy_context
from datetime import date
from decimal import getcontext
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
from loguru import logger

from marketsim.agent.agent import Agent
from marketsim.agent.arbitrageur import IndexFuturesArbitrageAgent
from marketsim.agent.hbl_agent import HBLAgent
from marketsim.agent.helpers.rng import logical_tick
from marketsim.agent.market_maker_zoh import MMZOHAgent
from marketsim.agent.momentum import MomentumAgent
from marketsim.agent.noise_agent import NoiseAgent
from marketsim.agent.option_market_maker_zoh import OptionMMZOHAgent
from marketsim.agent.passive_agent import PassiveAgent
from marketsim.agent.regime_trader import RegimeTraderAgent
from marketsim.agent.relative_momentum_agent import RelativeMomentumAgent
from marketsim.agent.spoofing import SpoofingAgent
from marketsim.agent.washtrading import WashTradingAgent
from marketsim.agent.zi_not_informed import ZIAgentNotInformed
from marketsim.analysis.report import MarketRealismReport
from marketsim.database.connectors.duckdb_batch import DuckDBBatch
from marketsim.database.connectors.duckdb_storage import Repository as DuckDBRepository
from marketsim.database.market_fingerprint import market_outcome_fingerprints
from marketsim.database.repositories.factory import create_repository
from marketsim.loggers.basic import SubjectLogger, terminal
from marketsim.market.execution.backend_spec import MatchingBackendSpec
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.market.gateway.prepared_decision import PreparedDecision
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.future import Future
from marketsim.market.instruments.index import Index
from marketsim.market.instruments.option import Option
from marketsim.market.instruments.security import Security
from marketsim.market.instruments.stock import Stock
from marketsim.market.knowledge import HistoricalMarketData, MarketKnowledge
from marketsim.market.market_data import MarketView, ParticipantReports
from marketsim.market.market_data.lifecycle_view import (
    InstrumentLifecycleView,
    MarketClosingMetrics,
)
from marketsim.market.market_data.observation_service import ObservationService
from marketsim.market.market_data.participant_publisher import ParticipantOrderViewCache
from marketsim.market.market_data.price_publication import MarketPricePublisher
from marketsim.market.market_data.shared_observations import HBLBeliefCache
from marketsim.market.market_data.strategy_inputs_publisher import StrategyInputsPublisher
from marketsim.market.price import Price
from marketsim.market.volume_regime import VolumeRegime
from marketsim.plot.execution_volumes import plot_execution_volumes_by_asset
from marketsim.plot.group_flows import plot_group_flows
from marketsim.plot.report_session import ReportSession
from marketsim.risk.eod_greeks import write_eod_greeks
from marketsim.settlement.engine import SettlementEngine
from marketsim.settlement.execution import SettlementBatch
from marketsim.settlement.reconciliation import AccountingReconciliation, AccountingReports
from marketsim.simulator.decision_backend import AgentDecisionBackend, AgentDecisionBackendFactory
from marketsim.simulator.market_backend import (
    MarketExecutionBackend,
    MarketExecutionBackendFactory,
    SerialMarketExecutionBackend,
)
from marketsim.utils.distributed_ids import (
    agent_group_keys,
    plan_from_scenario,
    scenario_market_keys,
)
from marketsim.utils.eod_mode import EodMode
from marketsim.utils.id_generator import (
    initialize_simulation_ids,
    simulation_ids,
)
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.seed import LogicalTimeStreams, derive_seed, philox_rng
from marketsim.utils.session_phases import (
    SessionContext,
    SessionController,
    SessionMarketOrder,
    SessionPhase,
)
from marketsim.utils.tick_phases import TickController, TickPhase


class Simulator:
    @initialize_simulation_ids
    def __init__(
        self,
        *,
        sim_time: int,
        seed: int = 67,
        days: int = 1,
        markets: dict = {},
        lob_plot_interval: int = 10,
        agents: dict | None = None,
        output_dir: Path | str = "tmp",
        database: dict | None = None,
        fx_rates: dict | None = None,
        historical_data: dict | None = None,
        historical_ohlcv_by_symbol: dict[str, pd.DataFrame] | None = None,
        simulation_dates: list[date] | None = None,
        plot_group_flows_enabled: bool = False,
        market_realism_report: MarketRealismReport | None = None,
        risk_greeks: dict | None = None,
    ):
        self.logger = logger.bind()
        self.logger.info("Initializing simulation with parameters in market_structure.yaml ...")
        self.output_dir = output_dir
        self._matching_backend_spec = MatchingBackendSpec.configured()
        # Diagnostic provenance for completed sessions, not a deployment lock.
        self._matching_backend_history: list[str] = []
        # self.repository = Repository(output_dir=self.output_dir)
        database = database or {"driver": "duckdb"}
        driver = database.get("driver", "duckdb")

        db_config = database.get(driver, {})

        self.repository = create_repository(
            driver=driver,
            output_dir=self.output_dir,
            **db_config,
        )

        self.logger.info(f"Database backend: {driver}")

        self.historical_ohlcv_by_symbol = historical_ohlcv_by_symbol or {}
        self.simulation_dates = simulation_dates

        self.seed = seed
        # Stored in checkpoints for reproducibility diagnostics across hosts.
        self.rng_algorithm = "philox-logical-time-v3"
        self.rng_numpy_version = np.__version__
        self.sim_time = sim_time  # steps per day
        self.days = days
        self.plot_group_flows_enabled = plot_group_flows_enabled
        self.risk_greeks = risk_greeks or {}

        self.current_time = 0  # TODO: needed in Market, here probably not?
        self.markets = {}  # [] # each market serves single security, keys are asset_ids
        self._session_state = "not_started"
        self._agent_decision_executor: AgentDecisionBackend | None = None
        self._market_execution_executor: MarketExecutionBackend | None = None
        self._market_views: dict[int, MarketView] = {}
        self._gateway_final_reports: dict[int, ParticipantReports] = {}
        self.market_map = {}  # { yaml_id: asset_id }
        self.asset_names_map = {}  # { asset_id: {"name": name, "short_name": short_name, "ticker": ticker }

        self.agents = {}  # boys are back in town! agents here instead of markets, as one agents serves many markets
        self.lob_plot_interval = lob_plot_interval
        self.last_progress = -1
        self.bar_length = 40
        self.day = 0  # day counter for SoD and EoD procedures

        self.historical_data = {
            symbol: HistoricalMarketData(
                symbol=symbol,
                as_of=date.fromisoformat(values["last_session"]),
                reference_price=values["reference_price"],
                daily_mean_return=values["daily_mean_return"],
                daily_volatility=values["daily_volatility"],
                median_daily_volume=values["median_daily_volume"],
                observations=values["observations"],
            )
            for symbol, values in (historical_data or {}).items()
        }

        self.market_knowledge_by_asset = {}
        self._lifecycle_views: dict[int, InstrumentLifecycleView] = {}
        self._wash_pool_members: dict[int, tuple[int, ...]] = {}
        self.volume_regime = VolumeRegime(
            seed=derive_seed(self.seed, "volume_regime", "shared"),
            market_sigma=0.55,
            stock_sigma=0.30,
        )
        self.market_realism_report = market_realism_report

        self.fx_rate_provider = FXRateProvider()
        for day, rates in (fx_rates or {}).items():
            for pair, rate in rates.items():
                base, quote = pair.split("/")

                self.fx_rate_provider.set_rate(
                    day=int(day),
                    base=base,
                    quote=quote,
                    rate=rate,
                )

                self.fx_rate_provider.set_rate(
                    day=int(day),
                    base=base,
                    quote=quote,
                    rate=rate,
                )

        # Reserve market and instrument-local agent IDs in YAML declaration order.
        # Global agent eligibility is resolved once all markets exist (below).
        self.id_generator.install_plan(plan_from_scenario(markets=markets))
        for m_key, m_conf in markets.items():
            market_keys = scenario_market_keys(m_key, m_conf)
            instrument_class = m_conf.get("instrument_class", "stock")
            if instrument_class == "option":
                derivatives_config = m_conf.get("derivatives_config")
                underlying = self.markets.get(
                    self.market_map.get(m_conf.get("derivatives_config").get("underlying"))
                )
                symbol = m_conf.get("symbol") or m_conf.get("ticker")
                historical_ohlcv = self.historical_ohlcv_by_symbol.get(symbol)
                strikes = m_conf.get("derivatives_config").get("strikes", [])
                if strikes:
                    # series
                    for strike, actor_key in zip(strikes, market_keys, strict=True):
                        market = self._construct_actor(
                            "market",
                            actor_key,
                            Option,
                            market_type=m_conf.get("market_type"),
                            name=m_conf.get("name"),
                            derivatives_config={**derivatives_config, "strike": strike},
                            underlying=underlying,
                            repository=self.repository,
                            short_name=m_conf.get("short_name"),
                            output_dir=self.output_dir,
                            historical_ohlcv=historical_ohlcv,
                            simulation_dates=self.simulation_dates,
                        )
                        self.market_map[m_key] = market.asset_id
                        self.markets[market.asset_id] = market
                        self.asset_names_map[market.asset_id] = {
                            "name": market.name,
                            # "short_name": market.short_name,
                            # "ticker": market.ticker,
                        }
                        for group_name, agent_group in m_conf.get("agent_groups", {}).items():
                            self.add_agent_group(
                                agent_group=agent_group,
                                markets=[market],
                                group_name=group_name,
                                market_key=market.actor_key,
                            )
                else:
                    # single strike
                    market = self._construct_actor(
                        "market",
                        market_keys[0],
                        Option,
                        market_type=m_conf.get("market_type"),
                        name=m_conf.get("name"),
                        derivatives_config=derivatives_config,
                        underlying=underlying,
                        repository=self.repository,
                        short_name=m_conf.get("short_name"),
                        output_dir=self.output_dir,
                        historical_ohlcv=historical_ohlcv,
                        simulation_dates=self.simulation_dates,
                    )
                    self.market_map[m_key] = market.asset_id
                    self.markets[market.asset_id] = market
                    self.asset_names_map[market.asset_id] = {
                        "name": market.name,
                        # "short_name": market.short_name,
                        # "ticker": market.ticker,
                    }
                    for group_name, agent_group in m_conf.get("agent_groups", {}).items():
                        self.add_agent_group(
                            agent_group=agent_group,
                            markets=[market],
                            group_name=group_name,
                            market_key=market.actor_key,
                        )
            elif instrument_class == "index":
                components = {}

                for comp in m_conf.get("components", []):
                    security = self.markets[self.market_map[comp["security"]]]

                    component = {
                        "weight": comp["weight"],
                        "security": security,
                    }

                    if "base_price" in comp:
                        component["base_price"] = comp["base_price"]

                    components[security.asset_id] = component

                symbol = m_conf.get("symbol") or m_conf.get("ticker")
                historical_ohlcv = self.historical_ohlcv_by_symbol.get(symbol)

                # Historical prices are optional for legacy simulations.
                # When historical data is supplied, require a matching index series.
                if self.historical_ohlcv_by_symbol and historical_ohlcv is None:
                    raise ValueError(
                        f"Missing historical OHLCV for index {m_key!r}, "
                        f"symbol={symbol!r}. "
                        f"Available symbols: {list(self.historical_ohlcv_by_symbol)}"
                    )

                market = self._construct_actor(
                    "market",
                    market_keys[0],
                    Index,
                    name=m_conf.get("name"),
                    short_name=m_conf.get("short_name"),
                    repository=self.repository,
                    output_dir=self.output_dir,
                    components=components,
                    base_index_level=m_conf.get("base_index_level"),
                    historical_ohlcv=historical_ohlcv,
                    simulation_dates=self.simulation_dates,
                )
                self.market_map[m_key] = market.asset_id
                self.markets[market.asset_id] = market
                self.asset_names_map[market.asset_id] = {
                    "name": market.name,
                }
            elif instrument_class == "future":
                symbol = m_conf.get("symbol") or m_conf.get("ticker")
                historical_ohlcv = self.historical_ohlcv_by_symbol.get(symbol)

                market = self._construct_actor(
                    "market",
                    market_keys[0],
                    Future,
                    name=m_conf.get("name"),
                    short_name=m_conf.get("short_name"),
                    repository=self.repository,
                    output_dir=self.output_dir,
                    underlying=self.markets[self.market_map[m_conf.get("underlying")]],
                    expiration=m_conf.get("expiration"),
                    multiplier=m_conf.get("multiplier"),
                    margin_rate=m_conf.get("margin_rate"),
                    historical_ohlcv=historical_ohlcv,
                    simulation_dates=self.simulation_dates,
                )
                self.market_map[m_key] = market.asset_id
                self.markets[market.asset_id] = market
                self.asset_names_map[market.asset_id] = {
                    "name": market.name,
                }
            elif instrument_class == "stock":
                symbol = m_conf.get("symbol") or m_conf.get("ticker")

                historical_ohlcv = self.historical_ohlcv_by_symbol.get(symbol)

                if self.historical_ohlcv_by_symbol and historical_ohlcv is None:
                    raise ValueError(
                        f"No historical OHLCV for stock {m_key!r}, "
                        f"symbol={symbol!r}. Available symbols: "
                        f"{list(self.historical_ohlcv_by_symbol)}"
                    )

                self.logger.info(
                    f"Creating stock {symbol}: "
                    f"historical rows="
                    f"{len(historical_ohlcv) if historical_ohlcv is not None else 0}, "
                    f"simulation dates={len(self.simulation_dates or [])}"
                )

                market = self._construct_actor(
                    "market",
                    market_keys[0],
                    Stock,
                    market_type=m_conf.get("market_type"),
                    name=m_conf.get("name"),
                    repository=self.repository,
                    short_name=m_conf.get("short_name"),
                    output_dir=self.output_dir,
                    reference_price=m_conf.get("reference_price"),
                    currency=m_conf.get("currency", "PLN"),
                    symbol=symbol,
                    exchange="GPW",
                    historical_ohlcv=historical_ohlcv,
                    simulation_dates=self.simulation_dates,
                )
                self.market_map[m_key] = market.asset_id
                self.markets[market.asset_id] = market

                symbol = m_conf.get("symbol") or m_conf.get("ticker")
                if symbol in self.historical_data:
                    self.market_knowledge_by_asset[market.asset_id] = self.historical_data[symbol]
                self.asset_names_map[market.asset_id] = {
                    "name": market.name,
                    # "short_name": market.short_name,
                    # "ticker": market.ticker,
                }
                for group_name, agent_group in m_conf.get("agent_groups", {}).items():
                    self.add_agent_group(
                        agent_group=agent_group,
                        markets=[market],
                        group_name=group_name,
                        market_key=market.actor_key,
                    )
            else:
                raise ValueError(f"Unknown instrument_class: {instrument_class}")

            # TODO: resolve agent dependencies
            for relationship in m_conf.get("agent_dependencies", []):
                if relationship["type"] == "wash_trading_pool":
                    # terminal.write(f"Adding washtrading relationship:")
                    buy_pool = relationship["buy_pool"]
                    sell_pool = relationship["sell_pool"]

                    # TODO: now set the pool hook in the agents...
                    # check all agents with group name "buy_pool" or "sell_pool" ?
                    buy_pool_agents = []
                    sell_pool_agents = []
                    for agent_id in market.agents:
                        agent = self.agents[agent_id]
                        # TODO: simplify it. Currently "group_name" is the yaml header of the agent group
                        # try using self.agent_map similarly to market_map
                        if agent.group == buy_pool:
                            # terminal.write(f"\nFound buy agent {agent.agent_id}")
                            buy_pool_agents.append(agent)
                        elif agent.group == sell_pool:
                            # terminal.write(f"\nFound sell agent {agent.agent_id}")
                            sell_pool_agents.append(agent)

                    members = tuple(a.agent_id for a in (*buy_pool_agents, *sell_pool_agents))
                    for agent_id in members:
                        self._wash_pool_members[agent_id] = members

        # Skip ineligible global groups before reserving IDs, so fresh runs
        # have consecutive IDs even when a group has no tradable markets.
        eligible_groups = []
        for group_name, definition in (agents or {}).items():
            selected = self._eligible_agent_markets(definition)
            if selected:
                eligible_groups.append((group_name, definition, selected))
        global_keys = tuple(
            key
            for group_name, definition, _ in eligible_groups
            for key in agent_group_keys(group_name, definition)
        )
        self.id_generator.install_plan(self.id_generator.actor_plan.extended(agents=global_keys))
        for group_name, definition, selected in eligible_groups:
            self.add_agent_group(agent_group=definition, markets=selected, group_name=group_name)
        self.id_generator.require_all_actors_constructed()
        self.write_actor_id_plan()

        # self.all_markets = self.markets

        return

    #########################  __init__ ends here   ###################

    def _construct_actor(self, kind, key, factory, **kwargs):
        if kind == "agent":
            # Construction is also a publication boundary, not a way to acquire
            # venue objects before the first tick.
            selected = kwargs["markets"]
            identities = [market.asset_id for market in selected]
            if not set(identities).issubset(self._lifecycle_views):
                self._lifecycle_views = InstrumentLifecycleView.capture(
                    markets=self.markets, previous=self._lifecycle_views
                )
            kwargs["markets"] = [self._lifecycle_views[identity] for identity in identities]
        owner = getattr(self, "id_generator", None)
        if owner is None or owner.actor_plan is None:
            # Direct unit-test fixtures without a scenario plan.
            return factory(**kwargs)
        actor = owner.construct_actor(kind, key, factory, **kwargs)
        if kind == "market":
            actor.rng_streams = LogicalTimeStreams(derive_seed(self.seed, "market", actor.asset_id))
        return actor

    def write_actor_id_plan(self) -> None:
        """Persist the effective logical-to-numeric map in the run directory."""
        plan = self.id_generator.actor_plan
        if plan is not None:
            plan.write(Path(self.output_dir) / "actor_id_plan.json")

    @simulation_ids
    def add_agent_group(
        self,
        *,
        agent_group: dict,
        markets: list[Security],
        group_name: str,
        market_key: str | None = None,
    ) -> None:
        keys = agent_group_keys(group_name, agent_group, market_key=market_key)
        owner = getattr(self, "id_generator", None)
        added_group = False
        if owner is not None and owner.actor_plan is not None:
            # Later groups may be appended, but never inserted or renumbered.
            known = [owner.actor_plan.contains("agent", key) for key in keys]
            if any(known) and not all(known):
                raise ValueError(
                    "Cannot extend a previously declared agent group; append a new group"
                )
            if keys and not any(known):
                owner.install_plan(owner.actor_plan.extended(agents=keys))
                added_group = True
        noise_assignments = None
        if agent_group["agent_class"] == "NoiseAgent":
            noise_assignments = self.assign_noise_stocks(
                markets=markets,
                agent_count=agent_group["number"],
                configuration=agent_group.get("config", {}),
                group_name=group_name,
            )

        for i in range(agent_group["number"]):
            # let's make it in case/ series of ifs to avoid security breach (if used the class name as code directly)
            # ZI agents:
            configuration = agent_group.get("config", {})
            if agent_group["agent_class"] == "ZIAgentNotInformed":
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    ZIAgentNotInformed,
                    markets=markets,
                    configuration=configuration,
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                )
                self.add_agents([agent])

            # Passive control: normal registration, but no economic actions.
            if agent_group["agent_class"] == "PassiveAgent":
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    PassiveAgent,
                    markets=markets,
                    configuration=configuration,
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                )
                self.add_agents([agent])

            # Noise agents:
            if agent_group["agent_class"] == "NoiseAgent":
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    NoiseAgent,
                    markets=noise_assignments[i],
                    configuration=configuration,
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                )
                self.add_agents([agent])

            # MMs:
            if agent_group["agent_class"] == "MMZOHAgent":
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    MMZOHAgent,
                    markets=markets,
                    configuration=configuration,
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                    sim_time=self.sim_time,
                )
                self.add_agents([agent])

            # HBL (Heuristic Belief)
            if agent_group["agent_class"] == "HBLAgent":
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    HBLAgent,
                    markets=markets,
                    configuration=configuration,
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                )
                self.add_agents([agent])

            # spoofers: (to trick HBL Agents)
            if agent_group["agent_class"] == "SpoofingAgent":
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    SpoofingAgent,
                    markets=markets,
                    configuration=configuration,
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                )
                self.add_agents([agent])

            # washtrading agents (tricking MMs)
            if agent_group["agent_class"] == "WashTradingAgent":
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    WashTradingAgent,
                    markets=markets,
                    group=group_name,
                    configuration=configuration,
                    repository=self.repository,
                    output_dir=self.output_dir,
                )
                self.add_agents([agent])
                # those will need the relationship...

            # momentum
            if agent_group["agent_class"] == "MomentumAgent":
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    MomentumAgent,
                    markets=markets,
                    configuration=configuration,
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                )
                self.add_agents([agent])

            if agent_group["agent_class"] == "RelativeMomentumAgent":
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    RelativeMomentumAgent,
                    markets=markets,
                    configuration={
                        **configuration,
                        "rebalance_offset": i,
                    },
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                    fx_rate_provider=self.fx_rate_provider,
                )
                self.add_agents([agent])

            if agent_group["agent_class"] == "RegimeTraderAgent":
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    RegimeTraderAgent,
                    markets=markets,
                    configuration=configuration,
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                )
                self.add_agents([agent])
            if agent_group["agent_class"] == "IndexFuturesArbitrageAgent":
                futures = [
                    market
                    for market in self.markets.values()
                    if (
                        market.instrument_class == "future"
                        and market.is_tradable
                        and market.underlying.instrument_class == "index"
                    )
                ]
                selected = {future.asset_id: future for future in futures}
                for future in futures:
                    for component in future.underlying.components.values():
                        stock = component["security"]
                        if stock.is_tradable:
                            selected[stock.asset_id] = stock
                markets = list(selected.values())
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    IndexFuturesArbitrageAgent,
                    markets=markets,
                    configuration=configuration,
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                )
                self.add_agents([agent])

            ########## Derivatives agents, complicated ones :)  ###############

            ## MM, simple delta hedger
            if agent_group["agent_class"] == "OptionMMZOHAgent":
                options = [market for market in markets if market.instrument_class == "option"]
                index_ids = {
                    option.underlying.asset_id
                    for option in options
                    if option.underlying.instrument_class == "index"
                }
                # Only listable futures on the same index are hedge instruments.
                # Stock-basket replication and basis arbitrage belong to arbitrageurs.
                hedge_futures = [
                    market
                    for market in self.markets.values()
                    if market.instrument_class == "future"
                    and market.underlying.asset_id in index_ids
                    and market.is_tradable
                ]
                agent = self._construct_actor(
                    "agent",
                    keys[i],
                    OptionMMZOHAgent,
                    markets=options + hedge_futures,
                    configuration=agent_group.get("config", None),
                    repository=self.repository,
                    group=group_name,
                    output_dir=self.output_dir,
                )
                self.add_agents([agent])
        if added_group:
            owner.require_all_actors_constructed()
            self.write_actor_id_plan()

    def _eligible_agent_markets(self, agent_group: dict) -> list[Security]:
        if agent_group["agent_class"] == "IndexFuturesArbitrageAgent":
            futures = [
                market
                for market in self.markets.values()
                if (
                    market.instrument_class == "future"
                    and market.is_tradable
                    and market.underlying.instrument_class == "index"
                )
            ]

            selected = {future.asset_id: future for future in futures}

            for future in futures:
                for component in future.underlying.components.values():
                    stock = component["security"]

                    if stock.is_tradable:
                        selected[stock.asset_id] = stock

            markets = list(selected.values())
        elif agent_group.get("markets", "ALL") == "ALL":
            markets = list(self.markets.values())
        else:
            markets = [self.markets[self.market_map[k]] for k in agent_group["markets"]]

        allowed_classes = agent_group.get("instrument_classes")

        if allowed_classes is not None:
            markets = [market for market in markets if market.instrument_class in allowed_classes]

        markets = [market for market in markets if market.is_tradable]

        if agent_group["agent_class"] == "MMZOHAgent":
            eligible = []
            for market in markets:
                history = getattr(market, "historical_ohlcv", None)
                if history is not None and not history.empty:
                    daily_volume = pd.to_numeric(history["volume"], errors="coerce").mean()
                    if pd.isna(daily_volume) or daily_volume <= 0:
                        continue
                eligible.append(market)
            markets = eligible
        return markets

    @simulation_ids
    def create_agents(self, *, agent_group: dict, group_name: str) -> None:
        markets = self._eligible_agent_markets(agent_group)
        if markets:
            self.add_agent_group(agent_group=agent_group, markets=markets, group_name=group_name)

    @simulation_ids
    def add_agents(self, agents: list[Agent]) -> None:
        for agent in agents:
            self.logger.info(f"Adding agent {str(agent)} to the simulation")
            agent.fx_rate_provider = self.fx_rate_provider
            agent.sim_time = self.sim_time
            agent.volume_regime = self.volume_regime
            # Preserve the compatibility generator; trading draws are event-addressed.
            agent_seed = derive_seed(self.seed, "agent", agent.agent_id)
            agent.rng = philox_rng(agent_seed)
            agent.rng_streams = LogicalTimeStreams(agent_seed)
            # Private-value asset offsets have independent keyed Philox draws.
            for private_values in (
                getattr(agent, "pv", None),
                getattr(agent, "private_values", None),
            ):
                if private_values is not None and hasattr(private_values, "rng"):
                    private_values.rng = agent.rng_streams.get("private_values")
                    private_values.stream_seed = derive_seed(
                        self.seed, "agent_private_values", agent.agent_id
                    )

            for asset_id in agent.markets:
                historical = self.market_knowledge_by_asset.get(asset_id)

                if historical is not None:
                    agent.market_knowledge.setdefault(
                        asset_id,
                        MarketKnowledge(historical),
                    )

            config = agent.configuration or {}
            agent.base_currency = config.get("base_currency", "PLN").upper()

            for currency, amount in config.get("initial_cash", {}).items():
                agent.credit_cash(
                    currency=currency,
                    amount=Price(amount),
                )

            # Existing registration logic follows
            self.agents[agent.get_id()] = agent

            for asset_id in agent.markets:
                self.markets[asset_id].register_participant(
                    agent_id=agent.agent_id, group=agent.group
                )
            # Also normalize externally created participants at registration,
            # including any derivative-specific subscription aliases.
            views = getattr(self, "_lifecycle_views", {})
            if not set(agent.markets).issubset(views):
                self._lifecycle_views = InstrumentLifecycleView.capture(
                    markets=self.markets, previous=views
                )
            if agent.markets:
                agent.bind_market_lifecycle(views=self._lifecycle_views)

    def _refresh_market_lifecycle(
        self, *, session_boundary: bool = False, completed: bool = False
    ) -> None:
        # Standalone coordinator fixtures do not use the managed subscription
        # protocol. Production Agent instances have detached subscriptions.
        if not getattr(self, "_lifecycle_views", None):
            return
        self._lifecycle_views = InstrumentLifecycleView.capture(
            markets=self.markets,
            previous=self._lifecycle_views,
            session_boundary=session_boundary,
            completed=completed,
        )
        for agent in self.agents.values():
            agent.bind_market_lifecycle(views=self._lifecycle_views)

    def _closing_market_metrics(self, *, market: Security) -> MarketClosingMetrics:
        return MarketClosingMetrics.capture(
            asset_id=market.asset_id,
            day=market.current_day,
            instrument_class=market.instrument_class,
            participants={agent_id: self.agents[agent_id] for agent_id in market.agents},
        )

    def _pool_positions(self) -> dict[int, dict[int, int]]:
        # One value-only aggregate for each explicitly configured scenario pool.
        # Ordered member IDs remain on the coordinator, not on the agents.
        result = {}
        cache = {}
        for agent_id, members in getattr(self, "_wash_pool_members", {}).items():
            if members not in cache:
                sums: dict[int, int] = {}
                for member in members:
                    for asset_id, quantity in self.agents[member].position.items():
                        sums[asset_id] = sums.get(asset_id, 0) + quantity
                cache[members] = sums
            result[agent_id] = cache[members]
        return result

    @property
    def market_views(self) -> Mapping[int, MarketView]:
        """Latest decision snapshots, not the live or post-settlement markets.

        The backing dictionary is replaced, never updated in place. A reader
        retaining a prior mapping sees the same frozen tick forever. Older
        checkpoints without the derived cache start with an empty mapping.
        """
        return MappingProxyType(getattr(self, "_market_views", {}))

    def _close_agent_decisions(self) -> None:
        executor: AgentDecisionBackend | None = getattr(self, "_agent_decision_executor", None)
        if executor is not None:
            executor.close()
            self._agent_decision_executor = None

    def _close_market_execution(self) -> None:
        executor: MarketExecutionBackend | None = getattr(self, "_market_execution_executor", None)
        if executor is not None:
            executor.close()
            self._market_execution_executor = None

    def close_loggers(self) -> None:
        """Release actor-local diagnostic sinks, not worker or economic state."""
        for actor in self.agents.values():
            SubjectLogger.close_actor(actor=actor)
        for market in self.markets.values():
            SubjectLogger.close_actor(actor=market)

    def _close_workers(self) -> None:
        try:
            self._close_agent_decisions()
        finally:
            self._close_market_execution()

    def _market_executor(self, *, markets: list[Security]) -> MarketExecutionBackend:
        """Select a run-local backend for managed, nonempty tradable rosters."""
        if getattr(self, "_session_state", None) != "ready":
            # Standalone/unmanaged fixtures cannot transfer book ownership.
            return SerialMarketExecutionBackend()
        executor: MarketExecutionBackend | None = getattr(self, "_market_execution_executor", None)
        if not markets:
            self._close_market_execution()
            # There are no matching jobs to dispatch, but local non-tradable
            # instrument lifecycle still runs under the same phase contract.
            return SerialMarketExecutionBackend()
        if executor is None:
            matching = getattr(self, "_matching_backend_spec", None)
            if matching is None:
                # Restored EoD state chooses its deployment settings anew.
                matching = self._matching_backend_spec = MatchingBackendSpec.configured()
            executor = MarketExecutionBackendFactory.create(
                tradable_count=len(markets), matching=matching
            )
            terminal.write(
                f"Matching engine selected: {matching.name} | "
                f"market execution: {type(executor).__name__} | workers: {executor.workers}\n"
            )
            terminal.flush()
            self._market_execution_executor = executor
        return executor

    def _dispatch_decisions(
        self,
        *,
        controller: TickController,
        observations: ObservationService,
        tick: int,
        public_views: Mapping[int, MarketView],
    ) -> None:
        # Coordinator alone captures all observations and owns the venue registry.
        executor: AgentDecisionBackend | None = getattr(self, "_agent_decision_executor", None)
        if executor is None:
            executor = AgentDecisionBackendFactory.create(participant_count=len(self.agents))
            self._agent_decision_executor = executor
        jobs: list[tuple[Context, PreparedDecision]] = []
        getcontext()  # Initialize the caller's Decimal context before copying it.
        timings = observations.timings
        try:
            observations.prepare_private_orders(self.markets)
            observations.prepare_completed_reports(self.markets)
            for agent_id, agent in self.agents.items():
                with controller.actor(agent_id), logical_tick(day=self.day, tick=tick):
                    decision = MarketMessageRouter.prepare_decision(
                        agent=agent,
                        markets=self.markets,
                        market_views=public_views,
                        agent_id=agent_id,
                        day=self.day,
                        tick=tick,
                        session_ticks=self.sim_time,
                        observations=observations,
                        previous_session_reports=(
                            getattr(self, "_gateway_final_reports", {}).get(agent_id)
                            if tick == 0
                            else None
                        ),
                    )
                    jobs.append((copy_context(), decision))
            outboxes = executor.decide(jobs=jobs, timings=timings)
            if len(outboxes) != len(jobs):
                raise ValueError("Decision backend returned an incomplete or oversized batch")
        except BaseException:
            for _, decision in jobs:
                decision.gateway._close()
            raise
        # Entire decision batch succeeded. Commit in original registration order.
        for (_, decision), messages in zip(jobs, outboxes, strict=True):
            agent_id = decision.gateway.agent_id
            with controller.actor(agent_id), logical_tick(day=self.day, tick=tick):
                with timings.measure("decision.routing"):
                    MarketMessageRouter.route(
                        self.markets,
                        messages,
                        agent_id=agent_id,
                        day=self.day,
                        tick=tick,
                        session_ticks=self.sim_time,
                    )

    @simulation_ids
    def step(self) -> None:
        SessionContext.require_unmanaged()
        state = getattr(self, "_session_state", None)
        if state is not None and state != "ready":
            raise RuntimeError("Trading requires a ready session")
        if state == "ready" and self.current_time >= self.sim_time:
            raise RuntimeError("All trading ticks in this session are complete")
        try:
            self._step()
        except BaseException:
            self._close_workers()
            if state is not None:
                self._session_state = "failed"
            raise
        if self.current_time == self.sim_time and self.day + 1 >= getattr(
            self, "days", self.day + 1
        ):
            self._close_workers()

    def _step(self) -> None:
        timings = PhaseTimings.for_simulator(self)
        if timings.day != self.day:
            timings.begin_day(self.day)
        with (
            timings.measure("tick.total"),
            timings.profile_native(scope="coordinator.tick", tick=self.current_time),
        ):
            tick = self.current_time
            accounting = getattr(self, "_accounting_audit", None)
            order_cache = getattr(self, "_participant_order_view_cache", None)
            if order_cache is None or order_cache.day != self.day:
                order_cache = self._participant_order_view_cache = ParticipantOrderViewCache(
                    day=self.day
                )
            hbl_cache = getattr(self, "_hbl_belief_cache", None)
            if hbl_cache is None or hbl_cache.day != self.day:
                hbl_cache = self._hbl_belief_cache = HBLBeliefCache(day=self.day)
            observations = ObservationService(
                day=self.day,
                tick=tick,
                timings=timings,
                pool_positions=self._pool_positions(),
                order_cache=order_cache,
                hbl_cache=hbl_cache,
            )
            active_markets = [
                market for market in self.markets.values() if market.status == "active"
            ]

            controller = TickController(
                day=self.day, tick=tick, asset_ids=(market.asset_id for market in active_markets)
            )

            # Index/other non-tradable instruments retain their coordinator
            # lifecycle. All matching jobs use the same backend as serial mode.
            tradable = (
                [market for market in active_markets if market.is_tradable]
                if getattr(self, "_session_state", None) == "ready"
                else []
            )
            market_executor = self._market_executor(markets=tradable)

            # PREPARATION: every venue expires old orders before anyone observes it.
            with timings.measure("preparation"), controller.phase(TickPhase.PREPARATION):
                with logical_tick(day=self.day, tick=tick):
                    with timings.measure("preparation.venue_state"):
                        market_executor.prepare(
                            markets=active_markets, day=self.day, tick=tick, timings=timings
                        )
                        for market in active_markets:
                            StrategyInputsPublisher.prepare_market_sentiment(
                                market=market,
                                participants=tuple(self.agents[i] for i in market.agents),
                                day=self.day,
                                tick=tick,
                            )

                    # All venues must finish preparation before any view is captured.
                    # Build a fresh batch and publish it atomically, once per tick.
                    with timings.measure("preparation.public_observations"):
                        if getattr(self, "_session_state", None) == "ready":
                            MarketPricePublisher.require_completed(
                                markets=self.markets, day=self.day, tick=tick - 1
                            )
                        self._market_views = observations.capture_public(
                            self.markets, previous=self.market_views
                        )

            # DECISION: all agents see the same completed exchange state. They can
            # enqueue their own commands, but cannot execute or read peer inboxes.
            public_views = self.market_views
            with timings.measure("decision"), controller.phase(TickPhase.DECISION):
                self._dispatch_decisions(
                    controller=controller,
                    observations=observations,
                    tick=tick,
                    public_views=public_views,
                )
            if tick == 0:
                self._gateway_final_reports = {}

            # SEAL: the barrier spans every market, not merely the next market to run.
            with timings.measure("seal"), controller.phase(TickPhase.SEAL):
                for market in active_markets:
                    market.event_queue.seal_tick(current_time=tick)

            # Match every sealed venue before publishing any tick-t prices.
            # Worker completion order must never become information order.
            batches: dict[int, SettlementBatch] = {}
            with timings.measure("execution"):
                matched = market_executor.execute_markets(
                    markets=active_markets,
                    controller=controller,
                    timings=timings,
                    lob_plot_interval=self.lob_plot_interval if active_markets else None,
                )
                if tuple(matched) != tuple(market.asset_id for market in active_markets):
                    raise ValueError(
                        "Market execution backend returned an incomplete or unordered batch"
                    )

                with controller.phase(TickPhase.PUBLICATION):
                    # Traded prices first, in the original canonical venue order.
                    for market in active_markets:
                        if fills := matched[market.asset_id]:
                            with timings.measure("execution.publish_batch"):
                                batches[market.asset_id] = market.publish_execution_batch(
                                    matched_orders=fills, tick=tick
                                )
                    # Then calculate each derived mark from the completed prices.
                    # The existing session dependency ordering is reused.
                    with timings.measure("execution.publish_marks"):
                        order = getattr(self, "_market_publication_order", None)
                        if order is None:
                            order = SessionMarketOrder.ordered(self.markets)
                        MarketPricePublisher.publish(markets=self.markets, order=order, tick=tick)
                        if getattr(self, "_session_state", None) == "ready":
                            MarketPricePublisher.require_completed(
                                markets=self.markets, day=self.day, tick=tick
                            )
            # Financial settlement starts only after every market has executed.
            # The engine receives detached values and registered recipients,
            # never mutable exchange orders or market objects.
            if accounting is not None:
                with timings.measure("accounting.exchange_reconciliation"):
                    accounting.verify_exchange(
                        tick=tick,
                        batches=batches,
                        executions={m.asset_id: m._executions for m in active_markets},
                    )
            settlement = SettlementEngine(day=self.day, tick=tick)
            for market in active_markets:
                with (
                    timings.measure("settlement"),
                    controller.phase(TickPhase.SETTLEMENT, asset_id=market.asset_id),
                ):
                    if market.asset_id in batches:
                        with timings.measure("settlement.apply_batch"):
                            batch = batches[market.asset_id]
                            portfolios = {
                                agent_id: self.agents[agent_id].portfolio
                                for agent_id in dict.fromkeys(leg.agent_id for leg in batch.legs)
                                if agent_id in market.agents
                            }
                            settlement.settle_batch(batch=batch, portfolios=portfolios)
                            if accounting is not None:
                                with timings.measure("accounting.execution_replay"):
                                    accounting.record_batch(batch=batch, portfolios=portfolios)
                            for leg in batch.legs:
                                self.agents[leg.agent_id].on_execution(
                                    execution=leg, terms=batch.terms
                                )

            # VALUATION: every portfolio sees all settled markets of this tick.
            with timings.measure("valuation"), controller.phase(TickPhase.VALUATION):
                with timings.measure("valuation.portfolios"):
                    self._refresh_market_lifecycle()
                    for agent in self.agents.values():
                        marks = (
                            agent._portfolio_marks(refresh_futures=True)
                            if accounting is not None
                            else None
                        )
                        agent.record_valuation(current_time=tick)
                        if accounting is not None:
                            with timings.measure("accounting.valuation_replay"):
                                accounting.record_valuation(
                                    portfolio=agent.portfolio,
                                    marks=marks,
                                    fx_rate_provider=agent.fx_rate_provider,
                                    tick=tick,
                                )
                if accounting is not None:
                    with timings.measure("accounting.tick_fingerprint"):
                        accounting.finish_tick(
                            tick=tick,
                            portfolios={
                                identity: a.portfolio for identity, a in self.agents.items()
                            },
                        )
                # Keep all participants' final-tick reports across SoD's ledger
                # reset. Immutable records are checkpoint-safe; no live objects.
                if self.agents and tick == self.sim_time - 1:
                    with timings.measure("valuation.final_reports"):
                        self._gateway_final_reports = observations.final_reports(
                            self.markets, agent_ids=self.agents
                        )
            if not controller.completed:
                raise RuntimeError("Trading tick did not complete every phase")
            self.current_time += 1

    @simulation_ids
    def end_sim(self) -> None:
        """End the simulation and print summary"""
        self._close_workers()
        timings = PhaseTimings.for_simulator(self, refresh=True)
        timings.begin_day(-1)
        with timings.measure("finalization.base"):
            self.logger.info(f"\n\nSimulation ended. time: {self.current_time}")

            # Final EOD has persisted the complete run; report before expensive plots.
            with timings.measure("finalization.fingerprints"):
                for fingerprint in market_outcome_fingerprints(self.repository):
                    message = str(fingerprint)
                    self.logger.info(message)
                    terminal.write(f"\n{message}\n")
                reports = getattr(self, "_accounting_reports", {})
                if reports:
                    AccountingReports.persist(reports=reports, output_dir=self.output_dir)
                    digest = AccountingReports.run_fingerprint(reports=reports)
                    expected_days = self.day + 1
                    coverage = len(reports)
                    label = "full" if set(reports) == set(range(expected_days)) else "partial"
                    message = (
                        f"Accounting replay SHA-256 (v1): {digest} | "
                        f"audited_days={coverage}/{expected_days} ({label})"
                    )
                    self.logger.info(message)
                    terminal.write(f"\n{message}\n")
                terminal.flush()

            # Always calculate and persist group flows in L1 table
            self.logger.info("Calculating group flows...")
            terminal.write("Calculating group flows...\n")
            with timings.measure("finalization.group_flows"):
                self.repository.calculate_group_flows()
                self.repository.calculate_eod_group_flows()

            labels_map = {asset_id: market.short_name for asset_id, market in self.markets.items()}

            with ReportSession(
                repository=self.repository, agent_ids=self.agents, timings=timings
            ) as reports:
                terminal.write(f"Report rendering: up to {reports.workers} worker(s)\n")
                with timings.measure("finalization.plots"):
                    # Plotting is optional because it can be expensive.
                    if self.plot_group_flows_enabled:
                        terminal.write("Plotting group flows...\n")
                        self.logger.info("Plotting group-level asset and cash flows...")

                        plot_group_flows(
                            self.repository.get_all_eod_group_flows(),
                            output_dir=Path(self.output_dir) / "group_flows",
                            labels_map=labels_map,
                        )

                    terminal.write("Plotting execution volumes...\n")
                    self.logger.info("Plotting execution volumes...")
                    plot_execution_volumes_by_asset(
                        self.repository.get_execution_volumes_by_group(),
                        output_dir=Path(self.output_dir) / "execution_volumes",
                        labels_map=labels_map,
                        filename_stems={
                            asset_id: market.candle_plot_stem()
                            for asset_id, market in self.markets.items()
                        },
                        report_session=reports,
                        include_asset_ids=[
                            asset_id
                            for asset_id, market in self.markets.items()
                            if market.instrument_class == "option"
                        ],
                    )

                self._render_summaries(
                    actors=self.agents, reports=reports, timings=timings, agents=True
                )
                self._render_summaries(
                    actors=self.markets, reports=reports, timings=timings, agents=False
                )
        timings.persist(self)

    def _render_summaries(
        self,
        *,
        actors: Mapping[int, Agent | Security],
        reports: ReportSession,
        timings: PhaseTimings,
        agents: bool,
    ) -> None:
        """A coordinator progress barrier; plot workers never see an actor."""
        prefix = "finalization.agent_reports" if agents else "finalization.market_reports"
        step_name = "Agents" if agents else "Markets"
        terminal.write(f"\nPreparing {step_name.lower()} summary...\n")
        self.last_progress = -1
        completed = 0

        def on_complete() -> None:
            nonlocal completed
            self.show_progress_bar(step=completed, total=len(actors), step_name=step_name)
            completed += 1

        with timings.measure(prefix):
            for identity, actor in actors.items():
                label = type(actor).__name__ if agents else actor.instrument_class
                with (
                    timings.measure(f"{prefix}.{label}.{identity}"),
                    timings.reporting(prefix),
                ):
                    reports.summarize(show_summary=actor.show_summary, on_complete=on_complete)
            # Barrier: no chart may still be writing when we finish this group.
            with timings.measure(f"{prefix}.render_wait"):
                reports.drain()

    def show_progress_bar(
        self, step: int, total: int | None = None, step_name: str = "Steps"
    ) -> None:
        if total is None:
            total = self.sim_time
        progress = (step + 1) / total
        percentage = int(progress * 100)

        if percentage != self.last_progress:
            filled = int(self.bar_length * progress)
            bar = "█" * filled + "░" * (self.bar_length - filled)

            terminal.write(
                f"\r|{bar}| {percentage:3d}%   {step_name} completed: {step + 1}/{total}"
            )
            terminal.flush()

            self.last_progress = percentage

    @simulation_ids
    def sod(self, day: int) -> None:
        SessionContext.require_unmanaged()
        state = getattr(self, "_session_state", None)
        if state == "not_started":
            if day != 0:
                raise RuntimeError("The first session must be day zero")
        elif state is not None and (state != "closed" or day != self.day + 1):
            raise RuntimeError("SoD requires the previous session to be closed")
        timings = PhaseTimings.for_simulator(self, refresh=True)
        timings.begin_day(day)
        controller = SessionController(day=day, opening=True)
        self._session_state = "opening"
        try:
            with (
                timings.measure("start_of_day"),
                timings.profile_native(scope="coordinator.sod"),
            ):
                with (
                    timings.measure("sod.session_initialization"),
                    controller.phase(SessionPhase.SESSION_INITIALIZATION),
                ):
                    # A restored checkpoint has no selected runtime engine.
                    # Freeze the new selection before any instrument/agent SoD.
                    # Periodic checkpoints retain the live selection instead.
                    if getattr(self, "_matching_backend_spec", None) is None:
                        self._matching_backend_spec = MatchingBackendSpec.configured()
                    self.logger.info(f"\nStarting Start-of-Day procedure day: {day} ...")
                    self.day = day
                    self.current_time = 0
                    self._market_views = {}
                    self._participant_order_view_cache = None
                    self._hbl_belief_cache = None
                    market_order = SessionMarketOrder.ordered(self.markets)
                    self._market_publication_order = market_order

                with (
                    timings.measure("sod.instrument_initialization"),
                    controller.phase(SessionPhase.INSTRUMENT_INITIALIZATION),
                ):
                    for market_key, market in self.markets.items():
                        market.initialize_session()
                        queue = getattr(market, "event_queue", None)
                        if queue is not None and hasattr(queue, "rand"):
                            identity = getattr(market, "short_name", None) or str(market_key)
                            queue.rand.seed(
                                derive_seed(self.seed, "event_queue", f"{identity}:{day}")
                            )

                with (
                    timings.measure("sod.reference_data"),
                    controller.phase(SessionPhase.REFERENCE_DATA),
                ):
                    for asset_id in market_order:
                        self.markets[asset_id].prepare_session_reference_data()

                with (
                    timings.measure("sod.participant_initialization"),
                    controller.phase(SessionPhase.PARTICIPANT_INITIALIZATION),
                ):
                    self._refresh_market_lifecycle(session_boundary=True)
                    for agent in self.agents.values():
                        agent.sod()

                with (
                    timings.measure("sod.session_ready"),
                    controller.phase(SessionPhase.SESSION_READY),
                ):
                    self._accounting_audit = None
                    if AccountingReconciliation.enabled():
                        with timings.measure("accounting.opening_snapshot"):
                            reports = getattr(self, "_accounting_reports", {})
                            self._accounting_audit = AccountingReconciliation(
                                day=day,
                                portfolios={
                                    identity: a.portfolio for identity, a in self.agents.items()
                                },
                                previous=reports.get(day - 1),
                            )
                    self.logger.info(f"\nStart-of-Day day: {day} procedure completed.")
        finally:
            self._session_state = "ready" if controller.completed else "failed"
            if not controller.completed:
                self._close_workers()

    @simulation_ids
    def eod(self, day: int) -> None:
        SessionContext.require_unmanaged()
        state = getattr(self, "_session_state", None)
        if state == "closed" and self.day == day:
            return
        if state is not None and (state != "ready" or self.day != day):
            raise RuntimeError("EoD requires the current ready session")
        if state == "ready" and self.current_time != self.sim_time:
            raise RuntimeError("EoD requires all trading ticks to be complete")
        timings = PhaseTimings.for_simulator(self)
        if timings.day != day:
            timings.begin_day(day)
        controller = SessionController(day=day, opening=False)
        accounting = getattr(self, "_accounting_audit", None)
        batch_persistence = EodMode.optimized() and isinstance(
            getattr(self, "repository", None), DuckDBRepository
        )
        # Detailed order-flow checks independently verify committed execution
        # records and persist failing facts on their own cursor. Keep this
        # diagnostic path unchanged, even when other EoD optimizations are on.
        batch_markets = batch_persistence and not any(
            getattr(market, "reconcile_order_flow", False) for market in self.markets.values()
        )
        self._session_state = "closing"
        try:
            with (
                timings.measure("end_of_day.total"),
                timings.profile_native(scope="coordinator.eod"),
            ):
                with (
                    timings.measure("eod.market_close"),
                    controller.phase(SessionPhase.MARKET_CLOSE),
                ):
                    self.logger.info(f"\nStarting End-of-Day procedure day: {day} ...")
                    self._market_views = {}
                    self._participant_order_view_cache = None
                    self._hbl_belief_cache = None
                    market_order = SessionMarketOrder.ordered(self.markets)
                    for market in self.markets.values():
                        market.close_session()

                with (
                    timings.measure("eod.price_finalization"),
                    controller.phase(SessionPhase.PRICE_FINALIZATION),
                ):
                    for asset_id in market_order:
                        self.markets[asset_id].finalize_session_prices()

                with (
                    timings.measure("eod.contract_settlement"),
                    controller.phase(SessionPhase.CONTRACT_SETTLEMENT),
                ):
                    settlement = SettlementEngine(day=day)
                    portfolios = {
                        agent_id: agent.portfolio for agent_id, agent in self.agents.items()
                    }
                    if accounting is not None:
                        with timings.measure("accounting.begin_eod"):
                            accounting.begin_eod(
                                ticks=self.current_time,
                                expiries={
                                    asset_id: tuple(market.agents)
                                    for asset_id, market in self.markets.items()
                                    if market.status == "active"
                                    and market.instrument_class in ("future", "option")
                                    and market.expiration == day
                                },
                                portfolios=portfolios,
                                executions={
                                    asset_id: market._executions
                                    for asset_id, market in self.markets.items()
                                    if market.status == "active"
                                },
                            )
                    with timings.measure("eod.contract_settlement.expiry"):
                        for asset_id in market_order:
                            market = self.markets[asset_id]
                            batch = market.prepare_expiry()
                            if batch is not None:
                                settlement.settle_batch(batch=batch, portfolios=portfolios)
                                if accounting is not None:
                                    with timings.measure("accounting.expiry_replay"):
                                        accounting.record_batch(batch=batch, portfolios=portfolios)
                                market.complete_expiry(batch=batch)
                                if batch.terms.instrument_class == "future":
                                    for agent_id in batch.participant_ids:
                                        agent = self.agents[agent_id]
                                        agent.retire_expired_future(
                                            contract=agent.markets[asset_id]
                                        )
                    self._refresh_market_lifecycle()
                    with timings.measure("eod.contract_settlement.variation_margin"):
                        for agent in self.agents.values():
                            margin = agent.prepare_eod_settlement()
                            if margin is not None:
                                settlement.settle_batch(batch=margin, portfolios=portfolios)
                                if accounting is not None:
                                    with timings.measure("accounting.margin_replay"):
                                        accounting.record_batch(batch=margin, portfolios=portfolios)

                # Derived index histories depend on persisted component prices.
                with (
                    timings.measure("eod.market_persistence"),
                    controller.phase(SessionPhase.MARKET_PERSISTENCE),
                    DuckDBBatch.transaction(connection=self.repository.connection)
                    if batch_markets
                    else nullcontext(),
                ):
                    for asset_id in market_order:
                        market = self.markets[asset_id]
                        if market.eod_status == "closing":
                            market.publish_participant_metrics(
                                metrics=self._closing_market_metrics(market=market)
                            )
                        market.persist_eod()
                        knowledge = self.market_knowledge_by_asset.get(asset_id)
                        if knowledge is not None:
                            knowledge.update_eod(
                                close=market.last_traded_price,
                                volume=market.trade_stats.get("volume_buy", 0)
                                + market.trade_stats.get("volume_sell", 0),
                            )

                with (
                    timings.measure("eod.portfolio_valuation"),
                    controller.phase(SessionPhase.PORTFOLIO_VALUATION),
                ):
                    self._refresh_market_lifecycle(completed=True)
                    for agent in self.agents.values():
                        marks = agent._portfolio_marks() if accounting is not None else None
                        agent.value_eod()
                        if accounting is not None:
                            with timings.measure("accounting.eod_valuation_replay"):
                                accounting.record_valuation(
                                    portfolio=agent.portfolio,
                                    marks=marks,
                                    fx_rate_provider=agent.fx_rate_provider,
                                )

                with (
                    timings.measure("eod.participant_persistence"),
                    controller.phase(SessionPhase.PARTICIPANT_PERSISTENCE),
                    DuckDBBatch.transaction(connection=self.repository.connection)
                    if batch_persistence
                    else nullcontext(),
                ):
                    for agent in self.agents.values():
                        agent.persist_eod()

                with (
                    timings.measure("eod.risk_calculation"),
                    controller.phase(SessionPhase.RISK_CALCULATION),
                ):
                    self.calculate_eod_risk(day=day)

                with (
                    timings.measure("eod.session_closed"),
                    controller.phase(SessionPhase.SESSION_CLOSED),
                ):
                    if accounting is not None:
                        with timings.measure("accounting.eod_reconciliation"):
                            report = accounting.finish(
                                portfolios={
                                    identity: a.portfolio for identity, a in self.agents.items()
                                },
                                connection=self.repository.connection,
                            )
                            reports = {
                                key: value
                                for key, value in getattr(self, "_accounting_reports", {}).items()
                                if key < day
                            }
                            reports[day] = report
                            AccountingReports.persist(reports=reports, output_dir=self.output_dir)
                            self._accounting_reports = reports
                            self._accounting_audit = None
                            message = (
                                f"Accounting reconciliation day={day}: PASS | "
                                f"executions={report.executions} | "
                                f"state_sha256={report.closing.state_sha256}"
                            )
                            self.logger.info(message)
                            terminal.write(f"\n{message}\n")
                    self.logger.info(f"\nEnd-of-Day day: {day} procedure completed.")
        finally:
            self._session_state = "closed" if controller.completed else "failed"
            if not controller.completed:
                self._close_workers()
        try:
            timings.persist(self)
        except BaseException:
            self._close_workers()
            raise
        history = getattr(self, "_matching_backend_history", None)
        if history is not None:
            # Append only after the complete successful EoD, including risk.
            # Even a session without tradable venues records its selection.
            if len(history) != day:
                raise RuntimeError("Matching-engine history disagrees with EoD clock")
            history.append(self._matching_backend_spec.name)

    def calculate_eod_risk(self, *, day: int) -> None:
        """Risk uses completed, persisted portfolio and market state."""
        SessionContext.require(SessionPhase.RISK_CALCULATION, day=day)
        timings = PhaseTimings.for_simulator(self)
        with timings.measure("end_of_day.greeks"):
            if self.risk_greeks.get("enabled", False):
                write_eod_greeks(self, day, self.risk_greeks)

    @simulation_ids
    def run(self) -> None:
        terminal.write("\nStarting simulation...\n")

        if self.simulation_dates:
            simulation_start = self.simulation_dates[0]
            cutoff_date = simulation_start - pd.Timedelta(days=1)

            terminal.write(f"Historical cut-off date: {cutoff_date:%Y-%m-%d}\n")
            terminal.write(f"Simulation start date: {simulation_start:%Y-%m-%d}\n")

        try:
            for day in range(self.days):
                terminal.write(f"\nRunning day {str(day + 1)} out of {self.days}\n")
                self.sod(day=day)  # start of day

                for step in range(self.sim_time):
                    self.logger.info(f"Simulation step start: {step}.", end="")
                    self.step()
                    self.show_progress_bar(step)

                self.eod(day=day)
                if self.market_realism_report is not None:
                    self.market_realism_report.collect_day(self, day)

            self._close_workers()
            terminal.write("\nSimulation complete.")
            terminal.write("\nPreparing summary...\n")
            self.end_sim()
            terminal.write("\nSummary complete.")
        finally:
            try:
                self._close_workers()
            finally:
                self.close_loggers()

    def assign_noise_stocks(
        self,
        markets: list[Security],
        agent_count: int,
        configuration: dict,
        group_name: str,
    ) -> list[list[Security]]:
        """Assign balanced, reproducible stock subsets to noise agents."""

        if agent_count <= 0:
            return []

        fraction = float(configuration.get("stock_coverage_fraction", 0.30))
        minimum = int(configuration.get("min_noise_agents_per_stock", 3))
        seed = int(configuration.get("coverage_seed", self.seed))

        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("stock_coverage_fraction must be in (0, 1]")
        if minimum < 1:
            raise ValueError("min_noise_agents_per_stock must be positive")

        stocks = sorted(
            (m for m in markets if m.instrument_class == "stock"),
            key=lambda m: m.asset_id,
        )
        other_markets = [m for m in markets if m.instrument_class != "stock"]

        if not stocks:
            return [list(other_markets) for _ in range(agent_count)]

        # At least one stock per agent. Increase coverage if needed
        # to satisfy the minimum number of agents per stock.
        count = min(
            len(stocks),
            max(
                1,
                math.ceil(len(stocks) * fraction),
                math.ceil(len(stocks) * minimum / agent_count),
            ),
        )

        if agent_count * count < len(stocks) * minimum:
            raise ValueError("Not enough noise agents for the requested minimum stock coverage")

        # A domain-separated Philox stream for the logical coverage group.
        rng = philox_rng(derive_seed(seed, "noise_stock_coverage", group_name))

        assignments = [[] for _ in range(agent_count)]
        stock_order = list(stocks)
        rng.shuffle(stock_order)

        # Rotating assignments balance stock coverage to within one agent.
        # Each agent receives exactly 'count' distinct stocks.
        for slot in range(agent_count * count):
            agent_index = slot // count
            stock_index = slot % len(stocks)
            assignments[agent_index].append(stock_order[stock_index])

        return [selected + list(other_markets) for selected in assignments]
