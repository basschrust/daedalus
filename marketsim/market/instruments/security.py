from __future__ import annotations

import math
from abc import ABC
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from itertools import accumulate
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import pandas as pd

from marketsim.database.price_tick_reference import load_price_rule_schedule_from_db
from marketsim.loggers.basic import setup_market_logger
from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.matching import (
    MarketBatch,
    MatchingBackend,
    MatchingBook,
    MatchResult,
    PythonMatchingBackend,
    SealedMarketBatch,
    SubmissionSummary,
)
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.exchange_events import (
    COMMAND_TYPES,
    CancelAllOrders,
    Command,
    CommandResult,
    OwnOrderObservation,
)
from marketsim.market.historical_volume import historical_volume
from marketsim.market.market_data.lifecycle_view import (
    MarketClosingMetrics,
    RegisteredParticipant,
)
from marketsim.market.market_data.resting_observations import RestingObservationIndex
from marketsim.market.order_flow_reconciliation import reconcile_order_flow, summarize_failures
from marketsim.market.price import Price, tick_for_price
from marketsim.plot.candle import plot_candlestick
from marketsim.plot.daedalus_plot_extensions import plot_combined_candles
from marketsim.plot.report_session import ReportSession
from marketsim.plot.report_tasks import MarketReport, SessionCandleReport
from marketsim.plot.simple_plot import (
    plot_cash_transfers,
    plot_order_book,
    plot_volume_transfers,
)
from marketsim.settlement.daily import ExpiryBatch
from marketsim.settlement.execution import ExecutionLeg, SettlementBatch, SettlementTerms
from marketsim.utils.id_generator import id_generator
from marketsim.utils.logical_time import current_logical_time
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.session_phases import SessionContext, SessionPhase
from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from marketsim.database.connectors.duckdb_storage import Repository
    from marketsim.market.fourheap import MatchedOrder, Order
    from marketsim.market.instruments.index import Index


@dataclass(frozen=True, slots=True)
class PublicOrderArrival:
    """Detached initial price/size of an order that actually reached the LOB."""

    order_id: int
    agent_id: int
    order_type: int
    price: Price
    quantity: int
    time: int


class Security(ABC):
    def __init__(
        self,
        *,
        reference_price: Price | None = None,
        name: str | None = None,
        repository: Repository,
        market_type: str = "discrete",
        instrument_class: str = "stock",
        short_name: str | None = None,
        output_dir: str | Path = "tmp",
        currency: str = "PLN",
        historical_ohlcv: pd.DataFrame | None = None,
        simulation_dates: list[date] | None = None,
        price_rule_set: str | None = None,
        price_rule_band: str | int | None = None,
    ) -> None:
        self.asset_id = id_generator.next_market()
        # Persist for the ENTIRE simulation, not once per day.
        self.child_ids = id_generator.child_ids_for(self.asset_id)
        self.instrument_class = instrument_class
        self.is_tradable = True
        # Price-rule metadata belongs to every Security, not just equities.
        # Loaded from the repository lazily; this stage does not change orders.
        self.price_rule_set: str | None = None
        self.price_rule_band: str | None = None
        self._price_rule_as_of: date | None = None
        self.configure_price_rules(
            rule_set=price_rule_set,
            band=price_rule_band,
            as_of=simulation_dates[0] if simulation_dates else None,
        )
        if short_name is None:
            self.short_name = f"{self.instrument_class} {self.asset_id}"
        else:
            self.short_name = short_name
        self.reference_price = Price(reference_price) if reference_price is not None else Price(100)
        self.last_traded_price = self.reference_price
        self.orders_by_agent_type = defaultdict(lambda: defaultdict(int))

        self.agent_groups = set()

        # Order matching and its audit are one market's local state. The
        # instrument retains reporting, prices, and participant registration.
        self._exchange_audit = ExchangeAudit(asset_id=self.asset_id, day=0)
        self._matching_backend: MatchingBackend = PythonMatchingBackend()
        self._session_matching_backend: MatchingBackend | None = None
        self.order_book = self._create_order_book()
        self.event_queue = EventQueue(asset_id=self.asset_id)
        # Set once by the simulation entry point. Pickled with checkpoints.
        self.reconcile_order_flow = False

        self.market_type = (
            market_type  # "discrete" or "continuous" # TODO: what if two phased? or more phased :)
        )
        self.agents: dict[int, RegisteredParticipant] = {}
        self._participant_metrics: MarketClosingMetrics | None = None
        self.name = name

        self.logger = setup_market_logger(market=self, output_dir=output_dir)

        self.current_day = 0
        self.eod_status = "closed"  # open/closed  to make eod procedure idempotent
        self.status = "active"
        self.repository = repository
        self.output_dir = output_dir
        self.currency = currency
        self.indices_member = {}  # index_id: Index

        # if running with historical part:
        self.historical_ohlcv = historical_ohlcv
        self.simulation_dates = simulation_dates

        self.completed_daily_closes = []
        self.trade_stats = {}
        self.trade_stats_df = pd.DataFrame()

        self.save()

        #### end of __init__

    def configure_price_rules(
        self,
        *,
        rule_set: str | None,
        band: str | int | None = None,
        as_of: date | None = None,
    ) -> None:
        """Attach generic rule identity to any instrument; no DB query yet.

        Rule sets may describe equities, futures, options, FX, or synthetic
        instruments. No implicit GPW rule is applied in this base class.
        """
        if rule_set is None:
            if band is not None:
                raise ValueError("A price-rule band requires a rule_set")
            self.price_rule_set = None
            self.price_rule_band = None
        else:
            if not isinstance(rule_set, str) or not rule_set.strip():
                raise ValueError("Price rule_set must be a nonempty string")
            if band is None or not str(band).strip():
                raise ValueError("Price-rule band must be specified")
            self.price_rule_set = rule_set.strip()
            self.price_rule_band = str(band).strip()
        self._price_rule_as_of = as_of

    def load_price_rule_schedule(
        self, *, as_of: date | None = None
    ) -> tuple[tuple[Decimal, Decimal | None, Decimal], ...]:
        """Read an effective-dated immutable schedule from this instrument's DB."""
        if self.price_rule_set is None or self.price_rule_band is None:
            raise ValueError(f"No price-rule schedule assigned to {self.short_name}")
        return load_price_rule_schedule_from_db(
            repository=self.repository,
            rule_set=self.price_rule_set,
            band=self.price_rule_band,
            as_of=as_of or self._price_rule_as_of or date.today(),
        )

    def tick_size_for(
        self, price: Decimal | str | float | int, *, as_of: date | None = None
    ) -> Decimal:
        """Return the configured minimum tick without normalizing price."""
        return tick_for_price(
            price=price,
            schedule=self.load_price_rule_schedule(as_of=as_of),
        )

    def save(self):
        self.repository.save_security(self)

    def register_participant(self, *, agent_id: int, group: str | None) -> None:
        """Exchange membership contains identity and group only."""
        if type(agent_id) is not int or agent_id < 0:
            raise ValueError("Participant ID must be a nonnegative integer")
        if group is not None and type(group) is not str:
            raise TypeError("Participant group must be a string or None")
        if agent_id in self.agents:
            raise ValueError(f"Participant {agent_id} is already registered")
        self.agents[agent_id] = RegisteredParticipant(agent_id=agent_id, group=group)
        self.agent_groups.add(group)

    def publish_participant_metrics(self, *, metrics: MarketClosingMetrics) -> None:
        SessionContext.require(SessionPhase.MARKET_PERSISTENCE, day=self.current_day)
        if type(metrics) is not MarketClosingMetrics:
            raise TypeError("Closing metrics must be detached venue aggregates")
        if (metrics.asset_id, metrics.day, metrics.participant_ids) != (
            self.asset_id,
            self.current_day,
            tuple(self.agents),
        ):
            raise ValueError("Closing metrics disagree with the venue/session/membership")
        self._participant_metrics = metrics

    def _require_participant_metrics(self, *, day: int) -> MarketClosingMetrics:
        metrics = getattr(self, "_participant_metrics", None)
        if metrics is None:
            raise RuntimeError("Closing participant metrics must be published before persistence")
        if (metrics.asset_id, metrics.day, metrics.participant_ids) != (
            self.asset_id,
            day,
            tuple(self.agents),
        ):
            raise ValueError("Closing metrics disagree with the venue/session/membership")
        return metrics

    def add_to_index(self, index: Index):
        self.indices_member[index.index_id] = Index

    def withdraw_all(self, agent_id: int, *, current_time: int | None = None) -> None:
        """Request withdrawal of old quotes; never mutate the LOB in a decision.

        The arrival-time cutoff identifies orders resting before this tick.
        Split remainders retain the original arrival tick. New same-tick quotes
        therefore survive even if their submission precedes this withdrawal.
        The production dispatcher supplies the logical clock; standalone callers
        can pass the tick explicitly. The scope is not a cancellation-first rule.
        """
        TickContext.require_owner(agent_id, tick=current_time)
        if self.status != "active" or not self.is_tradable:
            return
        address = current_logical_time()
        if address is not None:
            day, tick = address
            if day != self.current_day or (current_time is not None and current_time != tick):
                raise ValueError("Withdrawal does not match the current logical tick")
            current_time = tick
        if current_time is None:
            raise RuntimeError("Withdrawal requires logical dispatch or explicit current_time")
        self.submit_command(
            CancelAllOrders(
                agent_id=agent_id,
                asset_id=self.asset_id,
                day=self.current_day,
                time=current_time,
                request_id="withdraw-old-quotes",
                resting_before_tick=current_time,
            )
        )

    def own_open_orders(
        self, *, agent_id: int, current_time: int
    ) -> tuple[OwnOrderObservation, ...]:
        """Owner-scoped snapshot of resting and not-yet-arrived orders.

        This observation API never exposes queue or LOB objects. Managed
        decisions are authenticated against the simulator's acting-agent scope.
        """
        context = TickContext.require_owner(agent_id, tick=current_time)
        if self.status != "active" or not self.is_tradable:
            return ()
        pending = self.event_queue.own_pending_orders(agent_id=agent_id, current_time=current_time)
        resting: tuple[OwnOrderObservation, ...] = ()
        if self.order_book is not None:
            if context is not None:
                # The matching and preparation barriers have completed. Read
                # only net resting changes, once for this market/tick.
                resting = self._resting_index(day=context.day).for_owner(
                    agent_id=agent_id, tick=current_time
                )
            else:
                # Standalone books may be mutated directly by their owner.
                resting = tuple(
                    OwnOrderObservation.from_order(order, awaiting_arrival=False)
                    for order in self.order_book.resting_orders()
                    if order.agent_id == agent_id
                    and order.quantity > 0
                    and (order.valid_until is None or order.valid_until >= current_time)
                )
        if context is not None and not pending:
            return resting
        return Security._merge_open_orders(pending=pending, resting=resting)

    def _resting_index(self, *, day: int) -> RestingObservationIndex:
        cache = getattr(self, "_resting_observation_cache", None)
        if cache is None or cache.book is not self.order_book:
            cache = RestingObservationIndex(book=self.order_book, day=day)
            self._resting_observation_cache = cache
        if cache.day != day:
            raise RuntimeError("Resting observation belongs to another session")
        return cache

    @staticmethod
    def _merge_open_orders(
        *, pending: tuple[OwnOrderObservation, ...], resting: tuple[OwnOrderObservation, ...]
    ) -> tuple[OwnOrderObservation, ...]:
        # Preserve the old sorted-ID union, including resting precedence.
        orders = {order.order_id: order for order in pending}
        orders.update((order.order_id, order) for order in resting)
        return tuple(orders[identity] for identity in sorted(orders))

    def private_observation_partitions(
        self, *, tick: int
    ) -> tuple[dict[int, tuple[OwnOrderObservation, ...]], dict[int, tuple[Command, ...]]]:
        """Coordinator-only, sparse read after preparation and before any outbox routes."""
        context = TickContext.require_coordinator_decision(tick=tick)
        if self.status != "active" or not self.is_tradable or self.current_day != context.day:
            return {}, {}
        pending, commands = self.event_queue.pending_observation_partitions(tick=tick)
        resting = (
            self._resting_index(day=context.day).owner_partitions(tick=tick)
            if self.order_book is not None
            else {}
        )
        # The resting index already holds the sorted immutable tuple unchanged
        # until that owner is affected by a book mutation.
        for owner, rows in pending.items():
            resting[owner] = self._merge_open_orders(pending=rows, resting=resting.get(owner, ()))
        return resting, commands

    @property
    def _audit(self) -> ExchangeAudit:
        # Standalone fixtures may construct a Security without __init__.
        audit = getattr(self, "_exchange_audit", None)
        if audit is None:
            audit = ExchangeAudit(
                asset_id=getattr(self, "asset_id", -1), day=getattr(self, "current_day", 0)
            )
            self._exchange_audit = audit
        return audit

    @property
    def submitted_orders(self) -> list[dict]:
        """Private submission audit; not a public order-arrival history."""
        if TickContext.current() is not None:
            raise RuntimeError("Submission audit is private during a managed tick")
        return self._audit.submitted_orders

    @submitted_orders.setter
    def submitted_orders(self, value: list[dict]) -> None:
        if TickContext.current() is not None:
            raise RuntimeError("Submission audit is private during a managed tick")
        self._audit.submitted_orders = value

    # Legacy exchange-side audit accessors. There is only one authoritative
    # ledger, including when a standalone test writes one of these fields.
    @property
    def _submitted_order_records(self) -> dict[int, dict]:
        return self._audit.submitted_records

    @_submitted_order_records.setter
    def _submitted_order_records(self, value: dict[int, dict]) -> None:
        self._audit.submitted_records = value

    @property
    def _executions(self) -> list[dict]:
        return self._audit.executions

    @_executions.setter
    def _executions(self, value: list[dict]) -> None:
        self._audit.executions = value

    @property
    def _order_arrivals(self) -> list[tuple[int, int, int]]:
        return self._audit.arrivals

    @_order_arrivals.setter
    def _order_arrivals(self, value: list[tuple[int, int, int]]) -> None:
        self._audit.arrivals = value

    @property
    def _exchange_command_results(self) -> list[CommandResult]:
        return self._audit.command_results

    @_exchange_command_results.setter
    def _exchange_command_results(self, value: list[CommandResult]) -> None:
        self._audit.command_results = value

    @property
    def _exchange_event_seq(self) -> int:
        return self._audit.event_seq

    @_exchange_event_seq.setter
    def _exchange_event_seq(self, value: int) -> None:
        self._audit.event_seq = value

    @property
    def _arrival_seq(self) -> int:
        return self._audit.arrival_seq

    @_arrival_seq.setter
    def _arrival_seq(self, value: int) -> None:
        self._audit.arrival_seq = value

    @property
    def _execution_seq(self) -> int:
        return self._audit.execution_seq

    @_execution_seq.setter
    def _execution_seq(self, value: int) -> None:
        self._audit.execution_seq = value

    @property
    def _order_remainders(self) -> dict[int, dict]:
        return self._audit.remainders

    @_order_remainders.setter
    def _order_remainders(self, value: dict[int, dict]) -> None:
        self._audit.remainders = value

    @property
    def _order_cancellations(self) -> dict[int, tuple[str, int | None, int]]:
        return self._audit.cancellations

    @_order_cancellations.setter
    def _order_cancellations(self, value: dict[int, tuple[str, int | None, int]]) -> None:
        self._audit.cancellations = value

    @property
    def _order_audit_tick(self) -> int | None:
        return self._audit.tick

    @_order_audit_tick.setter
    def _order_audit_tick(self, value: int | None) -> None:
        self._audit.tick = value

    def public_order_arrivals(
        self, *, start_tick: int, before_tick: int
    ) -> tuple[PublicOrderArrival, ...]:
        """Read only orders that arrived in completed ticks, never queued orders.

        The arrival audit is ordered by (tick, exchange sequence). Reuse it and
        immutable submission data rather than storing another daily order tape.
        """
        context = TickContext.require(TickPhase.DECISION)
        if start_tick < 0 or before_tick < start_tick:
            raise ValueError("Invalid public arrival range")
        if context is not None and before_tick > context.tick:
            raise RuntimeError("A decision cannot read the current or a future arrival batch")
        arrivals = self._order_arrivals
        start = bisect_left(arrivals, (start_tick,))
        end = bisect_left(arrivals, (before_tick,))
        records = self._submitted_order_records
        return tuple(
            PublicOrderArrival(
                order_id=order_id,
                agent_id=records[order_id]["agent_id"],
                order_type=records[order_id]["order_type"],
                price=records[order_id]["price"],
                quantity=records[order_id]["quantity"],
                time=tick,
            )
            for tick, _, order_id in arrivals[start:end]
        )

    def clear_market(self, current_time: int) -> list[MatchedOrder]:
        TickContext.require(TickPhase.EXECUTION, asset_id=self.asset_id, tick=current_time)
        newly_matched_orders = self.order_book.market_clear(
            current_time=current_time, trading_phase="continuous"
        )
        self.matched_orders += newly_matched_orders
        for matched_order in newly_matched_orders:
            inner_order = matched_order.order
            self.matched_orders_hashed[inner_order.order_id] = matched_order
            # the limit from the order is needed, not the executed price
        return newly_matched_orders

    def derivative_open_interest_row(self, *, day: int) -> dict:
        """Compute one contract's EOD open interest from both counterparties.

        Executed volume counts matched contracts, whereas open interest counts
        contracts still outstanding after trading and exercise/expiration.
        """
        if self.instrument_class not in {"future", "option"}:
            raise ValueError("Open interest is defined only for derivatives")
        metrics = self._require_participant_metrics(day=day)
        long_contracts, short_contracts = metrics.long_contracts, metrics.short_contracts
        if long_contracts != short_contracts:
            raise ValueError(
                f"Unbalanced derivative positions for {self.asset_id}: "
                f"long={long_contracts}, short={short_contracts}"
            )
        return {
            "day": day,
            "asset_id": self.asset_id,
            "instrument_class": self.instrument_class,
            "open_interest": long_contracts,
            "long_contracts": long_contracts,
            "short_contracts": short_contracts,
        }

    @staticmethod
    def _order_record(order: Order) -> dict:
        return ExchangeAudit.order_record(order)

    def _record_execution(
        self,
        arriving: Order,
        resting: Order,
        price: Price,
        quantity: int,
        arrival_seq: int | None,
        trading_phase: str,
    ) -> None:
        """Compatibility for standalone fixtures that bind a book directly."""
        self._audit.asset_id = self.asset_id
        self._audit.day = self.current_day
        self._audit.record_execution(arriving, resting, price, quantity, arrival_seq, trading_phase)

    def _record_order_audit(
        self, event: str, order: Order, reason: str | None = None, tick: int | None = None
    ) -> None:
        self._audit.record_order_event(event, order, reason, tick)

    def _build_order_audit_rows(self) -> list[dict]:
        """One record per original order or internally split remainder.

        Descendant fills/cancellations also roll up to the originating order.
        This affects persistence only; no order-book quantities are modified.
        """
        rows = [dict(record) for record in self.submitted_orders]
        rows.extend(dict(record) for record in self._order_remainders.values())
        indexed = {record["order_id"]: record for record in rows}

        # All original submissions and internally generated remainders share
        # the same root. Derive it from the *complete* day ledger rather than
        # mutating or adding fields to orders in the matching engine.
        roots: dict[int, int] = {}

        def find_root(order_id: int) -> int:
            if order_id in roots:
                return roots[order_id]
            chain: list[int] = []
            seen: set[int] = set()
            current = order_id
            while current in indexed and current not in seen:
                if current in roots:
                    current = roots[current]
                    break
                seen.add(current)
                chain.append(current)
                parent_id = indexed[current]["parent_id"]
                if parent_id is None or parent_id not in indexed:
                    break
                current = parent_id
            else:
                # A cycle would mean corrupted lineage. Avoid an infinite
                # loop while retaining a deterministic identifier.
                if current in seen:
                    raise ValueError(f"Cycle in order parent_id chain: {order_id}")
            root_id = current
            for child_id in chain:
                roots[child_id] = root_id
            return root_id

        for record in rows:
            record["root_order_id"] = find_root(record["order_id"])

        fills: dict[int, int] = {}
        notional: dict[int, Decimal] = {}
        for matched in self.matched_orders:
            order_id = matched.order.order_id
            executed = int(matched.volume)
            seen: set[int] = set()
            while order_id in indexed and order_id not in seen:
                fills[order_id] = fills.get(order_id, 0) + executed
                notional[order_id] = notional.get(order_id, Decimal(0)) + executed * Decimal(
                    str(matched.price)
                )
                seen.add(order_id)
                order_id = indexed[order_id]["parent_id"]

        cancellations: dict[int, tuple[str, int | None, int]] = {}
        for order_id, cancellation in self._order_cancellations.items():
            seen: set[int] = set()
            while order_id in indexed and order_id not in seen:
                cancellations.setdefault(order_id, cancellation)
                seen.add(order_id)
                order_id = indexed[order_id]["parent_id"]

        for record in rows:
            order_id = record["order_id"]
            executed = fills.get(order_id, 0)
            cancelled = cancellations.get(order_id)
            record["executed_quantity"] = executed
            # Order-level executed_price is VWAP; individual fill prices
            # and taker/provider roles remain in market_executions.
            record["executed_price"] = float(notional[order_id] / executed) if executed else None
            record["cancel_reason"] = cancelled[0] if cancelled else None
            record["cancel_time"] = cancelled[1] if cancelled else None
            if executed > 0 and executed >= int(record["quantity"]):
                record["status"] = "EXECUTED"
            elif cancelled:
                record["status"] = "CANCELLED"
            elif executed:
                record["status"] = "PARTIALLY_EXECUTED"
            else:
                record["status"] = "UNMATCHED"
        return rows

    def _register_order_submission(self, order: Order) -> None:
        """Record an accepted root before its quantity can change."""
        self._audit.register_submission(order=order)
        self._record_submission_statistics(
            submission=SubmissionSummary(order.agent_id, order.order_type, order.quantity)
        )

    def _record_submission_statistics(self, *, submission: SubmissionSummary) -> None:
        stats = self.orders_by_agent_type[self.agents[submission.agent_id].group]
        if submission.order_type == 1:
            stats["count_buy"] += 1
            stats["volume_buy"] += submission.quantity
        elif submission.order_type == -1:
            stats["count_sell"] += 1
            stats["volume_sell"] += submission.quantity

    def _validate_managed_submission(self, event) -> None:
        if TickContext.current() is None:
            return
        TickContext.require_submission(event, asset_id=self.asset_id)
        if event.day != self.current_day:
            raise ValueError("Submission belongs to another market session")
        if self.status != "active" or not self.is_tradable:
            raise ValueError("Cannot submit to a non-tradable market")
        if event.agent_id not in self.agents:
            raise ValueError("Submitting agent is not registered with this market")

    def add_orders(self, orders: list[Order]) -> None:
        for order in orders:
            Security._validate_managed_submission(self, order)
        for order in orders:
            # Validate/seal before recording: no phantom submissions on rejection.
            if TickContext.current() is None:
                self.event_queue.schedule_activity(order)
            else:
                self.event_queue.schedule_activity(order, _from_market=True)
            Security._register_order_submission(self, order)

    def submit_command(self, command: Command) -> None:
        """Enqueue a cancellation/modification without touching the live LOB.

        time denotes the exchange arrival tick, within the current session.
        """
        if not isinstance(command, COMMAND_TYPES):
            raise TypeError("Unsupported exchange command")
        Security._validate_managed_submission(self, command)
        if (command.asset_id, command.day) != (self.asset_id, self.current_day):
            raise ValueError("Exchange command belongs to another market or day")
        if self.status != "active" or not self.is_tradable:
            raise ValueError("Cannot submit command to a non-tradable market")
        if TickContext.current() is None:
            self.event_queue.schedule_command(command)
        else:
            self.event_queue.schedule_command(command, _from_market=True)

    def prepare_tick(self, current_time: int, *, expire_orders: bool = True) -> None:
        """Complete venue-driven expiry before any agent can observe the book."""
        context = TickContext.require(
            TickPhase.PREPARATION, asset_id=self.asset_id, tick=current_time
        )
        if context is not None and context.day != self.current_day:
            raise RuntimeError("Market session disagrees with the simulator day")
        self._audit.asset_id = self.asset_id
        self._audit.day = self.current_day
        self._audit.tick = current_time
        if expire_orders and self.status == "active" and self.order_book is not None:
            self.cancel_outdated_orders(current_time=current_time)

    def cancel_outdated_orders(self, current_time: int | None = None):
        if current_time is None:
            current_time = self.current_time
        TickContext.require(TickPhase.PREPARATION, asset_id=self.asset_id, tick=current_time)
        self.order_book.cancel_outdated_orders(current_time=current_time)

    # TODO: move to sod()
    def roll_traded_prices(self, current_time: int) -> None:
        previous_tick_prices = self.traded_prices[current_time - 1]
        self.traded_prices[current_time] = {
            "open": previous_tick_prices["close"],
            "low": previous_tick_prices["close"],
            "high": previous_tick_prices["close"],
            "close": previous_tick_prices["close"],
            "volume": 0,
        }

    def _prepare_matching_state(self, *, current_time: int, timings: PhaseTimings) -> None:
        """Shared instrument-local pre-work before draining the sealed queue."""
        context = TickContext.require(
            TickPhase.EXECUTION, asset_id=self.asset_id, tick=current_time
        )
        if self.status != "active":
            raise RuntimeError("Cannot match an inactive market")
        audit = self._audit
        audit.asset_id = self.asset_id
        audit.day = self.current_day
        audit.tick = current_time
        if context is None:
            self.cancel_outdated_orders(current_time=current_time)

        with timings.measure("execution.market_step.instrument_roll"):
            # Roll the instrument bar and initialize per-tick group totals.
            if current_time - 1 in self.traded_prices and current_time not in self.traded_prices:
                self.roll_traded_prices(current_time=current_time)

                for g1 in self.agent_groups:
                    for g2 in self.agent_groups:
                        key = (current_time, g1, g2)
                        self.trade_stats[key] = {
                            "count_buy": 0,
                            "volume_buy": 0,
                            "cash_buy": 0,
                            "count_sell": 0,
                            "volume_sell": 0,
                            "cash_sell": 0,
                        }

            self.buy_init_volume, self.sell_init_volume = 0, 0
            self.bid_ask_history.setdefault(
                current_time, [self.order_book.get_best_bid(), self.order_book.get_best_ask()]
            )

    def prepare_matching_batch(self, *, current_time: int, timings: PhaseTimings) -> MarketBatch:
        """Sequential path: drain and order the already sealed market queue."""
        self._prepare_matching_state(current_time=current_time, timings=timings)
        with timings.measure("execution.market_step.sealed_batch"):
            return MarketBatch(
                asset_id=self.asset_id,
                day=self.current_day,
                tick=current_time,
                market_type=self.market_type,
                registered_ids=frozenset(self.agents),
                events=tuple(self.event_queue.get_activities(current_time=current_time)),
            )

    def prepare_sealed_matching_batch(
        self, *, current_time: int, timings: PhaseTimings
    ) -> SealedMarketBatch:
        """Parallel path: transfer only the closed tick, without ordering it."""
        self._prepare_matching_state(current_time=current_time, timings=timings)
        with timings.measure("execution.market_step.sealed_batch"):
            return SealedMarketBatch(
                asset_id=self.asset_id,
                day=self.current_day,
                tick=current_time,
                market_type=self.market_type,
                registered_ids=frozenset(self.agents),
                arrivals=self.event_queue.drain_sealed(current_time=current_time),
            )

    def apply_matching_result(
        self, *, result: MatchResult, current_time: int, timings: PhaseTimings
    ) -> list[MatchedOrder]:
        """Attach matched legs and group statistics in coordinator order."""
        TickContext.require(TickPhase.EXECUTION, asset_id=self.asset_id, tick=current_time)
        with timings.measure("execution.market_step.local_results"):
            if (result.asset_id, result.day, result.tick) != (
                self.asset_id,
                self.current_day,
                current_time,
            ):
                raise ValueError("Matching result belongs to another market or tick")
            for submission in result.replacement_submissions:
                self._record_submission_statistics(submission=submission)
            self.matched_orders.extend(result.matched_orders)
            for matched_order in result.matched_orders:
                self.matched_orders_hashed[matched_order.order.order_id] = matched_order
            return list(result.matched_orders)

    def step(self, current_time: int, *, timings: PhaseTimings | None = None) -> list[MatchedOrder]:
        """Sequential orchestration of the independent matching boundary."""
        TickContext.require(TickPhase.EXECUTION, asset_id=self.asset_id, tick=current_time)
        if self.status != "active":
            self._audit.tick = current_time
            return []
        timings = timings if timings is not None else PhaseTimings()
        batch = self.prepare_matching_batch(current_time=current_time, timings=timings)
        with timings.measure("execution.market_step.matching"):
            result = self._backend.match(
                batch=batch, book=self.order_book, audit=self._audit, timings=timings
            )
        return self.apply_matching_result(result=result, current_time=current_time, timings=timings)

    def publish_tick_mark(self, *, prices: Mapping[int, Decimal], tick: int) -> None:
        """Ordinary traded instruments have no additional derived mark."""
        context = TickContext.require(TickPhase.PUBLICATION, tick=tick)
        if context is not None and context.day != self.current_day:
            raise RuntimeError("Price publication belongs to another session")

    def _store_theoretical_mark(self, *, value: Decimal | float, tick: int) -> None:
        """Record one model value; tick -1 denotes the session opening mark."""
        if tick == -1:
            SessionContext.require(SessionPhase.REFERENCE_DATA, day=self.current_day)
        else:
            TickContext.require(TickPhase.PUBLICATION, tick=tick)
        self.traded_prices[max(0, tick)]["theoretical"] = value
        self._published_mark_clock = (self.current_day, tick)

    def _completed_theoretical_mark(self, *, day: int) -> Decimal | float | None:
        """Return the final published mark (legacy standalone calls may have none)."""
        last_tick = max(self.traded_prices)
        if getattr(self, "_published_mark_clock", None) == (day, last_tick):
            return self.traded_prices[last_tick]["theoretical"]
        return None

    def get_midprices(self) -> Mapping[int, Decimal | float]:
        return self.order_book.midprices

    def reset(self) -> None:
        self.logger.info("Resetting market...")
        self.order_book = self._create_order_book()
        self.event_queue = EventQueue(asset_id=self.asset_id)
        self._resting_observation_cache = None
        self.matched_orders = []

    def record_volume_and_price(self, matched_order: MatchedOrder) -> None:
        # overriden in derivatives to include theoretical
        current_time = matched_order.time
        price = matched_order.price
        volume = matched_order.order.quantity
        if current_time in self.traded_prices:
            # update data
            if price > self.traded_prices[current_time]["high"]:
                self.traded_prices[current_time]["high"] = price
            elif price < self.traded_prices[current_time]["low"]:
                self.traded_prices[current_time]["low"] = price
            old_volume = self.traded_prices[current_time]["volume"]
            self.traded_prices[current_time]["volume"] = volume + old_volume
            self.traded_prices[current_time]["close"] = price
        else:
            # enter as first day in this time tick
            self.traded_prices[current_time] = {
                "open": price,
                "low": price,
                "high": price,
                "close": price,
                "volume": volume,
            }
        # TODO: update securities_indices which this security is a component of

    def publish_execution_batch(
        self, *, matched_orders: list[MatchedOrder], tick: int
    ) -> SettlementBatch:
        """Publish market-side effects and detach the fills for clearing.

        Preserve the original market traversal and match-leg order. This runs
        before participant accounting is invoked.
        """
        TickContext.require(TickPhase.PUBLICATION, asset_id=self.asset_id, tick=tick)
        batch = SettlementBatch(
            day=self.current_day,
            tick=tick,
            terms=SettlementTerms.from_market(market=self),
            legs=tuple(ExecutionLeg.from_match(matched_order=fill) for fill in matched_orders),
        )
        for matched_order in matched_orders:
            self.record_market_execution(matched_order=matched_order)
        return batch

    def record_market_execution(self, matched_order: MatchedOrder) -> None:
        TickContext.require(TickPhase.PUBLICATION, asset_id=self.asset_id, tick=matched_order.time)
        self.last_traded_price = matched_order.price

        # record for plots and summary:
        current_time = matched_order.time
        if matched_order.order.order_type == 1:
            # to avoid double-counted volume
            self.record_volume_and_price(matched_order=matched_order)

        # Market statistics retain group attribution, but do not mutate portfolios.
        cp_agent = self.matched_orders_hashed[matched_order.order.matched_with].order.agent_id
        cp_group = self.agents[cp_agent].group
        key = (current_time, self.agents[matched_order.order.agent_id].group, cp_group)

        if matched_order.order.order_type == 1:
            self.trades_by_agent_type[self.agents[matched_order.order.agent_id].group][
                "count_buy"
            ] += 1
            self.trades_by_agent_type[self.agents[matched_order.order.agent_id].group][
                "volume_buy"
            ] += matched_order.order.quantity
            # and the ext version - filling the waited/arrived value - why not use a pandas DF?
            self.trades_by_agent_type_ext[self.agents[matched_order.order.agent_id].group][
                "count_buy"
            ][matched_order.order.executed_mode] += 1
            self.trades_by_agent_type_ext[self.agents[matched_order.order.agent_id].group][
                "volume_buy"
            ][matched_order.order.executed_mode] += matched_order.order.quantity
            # and with information about counterparty group:
            self.trade_history_by_groups[self.agents[matched_order.order.agent_id].group][cp_group][
                "count_buy"
            ][matched_order.order.executed_mode] += 1
            self.trade_history_by_groups[self.agents[matched_order.order.agent_id].group][cp_group][
                "volume_buy"
            ][matched_order.order.executed_mode] += matched_order.order.quantity

            # use the power of Pandas DFs (later in conversion:) ):
            if key not in self.trade_stats:
                self.trade_stats[key] = {
                    "count_buy": 1,
                    "volume_buy": matched_order.order.quantity,
                    "cash_buy": matched_order.order.quantity * matched_order.price,
                    "count_sell": 0,
                    "volume_sell": 0,
                    "cash_sell": 0,
                }
            else:
                self.trade_stats[key]["count_buy"] += 1
                self.trade_stats[key]["volume_buy"] += matched_order.order.quantity
                self.trade_stats[key]["cash_buy"] += matched_order.order.quantity * Decimal(
                    matched_order.price
                )

        elif matched_order.order.order_type == -1:
            self.trades_by_agent_type[self.agents[matched_order.order.agent_id].group][
                "count_sell"
            ] += 1
            self.trades_by_agent_type[self.agents[matched_order.order.agent_id].group][
                "volume_sell"
            ] += matched_order.order.quantity
            self.trades_by_agent_type_ext[self.agents[matched_order.order.agent_id].group][
                "count_sell"
            ][matched_order.order.executed_mode] += 1
            self.trades_by_agent_type_ext[self.agents[matched_order.order.agent_id].group][
                "volume_sell"
            ][matched_order.order.executed_mode] += matched_order.order.quantity
            # split by ccp:
            self.trade_history_by_groups[self.agents[matched_order.order.agent_id].group][cp_group][
                "count_sell"
            ][matched_order.order.executed_mode] += 1
            self.trade_history_by_groups[self.agents[matched_order.order.agent_id].group][cp_group][
                "volume_sell"
            ][matched_order.order.executed_mode] += matched_order.order.quantity

            # use the power of Pandas DFs (later in conversion:) ):
            if key not in self.trade_stats:
                self.trade_stats[key] = {
                    "count_buy": 0,
                    "volume_buy": 0,
                    "cash_buy": 0,
                    "count_sell": 1,
                    "volume_sell": matched_order.order.quantity,
                    "cash_sell": matched_order.order.quantity * matched_order.price,
                }
            else:
                self.trade_stats[key]["count_sell"] += 1
                self.trade_stats[key]["volume_sell"] += matched_order.order.quantity
                self.trade_stats[key]["cash_sell"] += matched_order.order.quantity * Decimal(
                    matched_order.price
                )
        else:
            raise ValueError(f"Unknown order type {matched_order.order.order_type}")

    def __str__(self) -> str:
        return f"Security_{self.asset_id}_{self.instrument_class}_{self.short_name}"

    def candle_title(self) -> str:
        """Human-readable title, overridden by derivative instruments."""
        return self.name or self.short_name

    def _safe_plot_token(self, value: object) -> str:
        text = str(value).strip()
        if not text:
            return "unknown"
        token = []
        for char in text:
            if char.isalnum():
                token.append(char)
            else:
                token.append("_")
        compact = "".join(token)
        while "__" in compact:
            compact = compact.replace("__", "_")
        return compact.strip("_") or "unknown"

    def _format_maturity_label(self, value: object) -> str:
        """Option/future expiry is stored in *trading days*, not calendar years."""
        if value is None:
            return "maturity_unknown"
        if isinstance(value, Decimal) and value == value.to_integral():
            value = int(value)
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, int):
            if value > 0 and value % 248 == 0:
                return f"{value // 248}Y"
            return f"{value}D"
        return self._safe_plot_token(value)

    def candle_plot_stem(self) -> str:
        """Sort by numeric instrument ID; describe each contract using its real fields."""
        prefix = f"{self.asset_id:04d}"
        kind = self._safe_plot_token(self.instrument_class)

        if self.instrument_class == "stock":
            ticker = (
                getattr(self, "symbol", None) or getattr(self, "ticker", None) or self.short_name
            )
            return f"{prefix}_stock_{self._safe_plot_token(ticker)}"

        if self.instrument_class == "index":
            ticker = (
                getattr(self, "symbol", None) or getattr(self, "ticker", None) or self.short_name
            )
            return f"{prefix}_index_{self._safe_plot_token(ticker)}"

        if self.instrument_class in {"option", "future"}:
            underlying = getattr(self, "underlying", None)
            ticker = (
                getattr(underlying, "symbol", None)
                or getattr(underlying, "ticker", None)
                or getattr(underlying, "short_name", None)
                or getattr(self, "underlying_symbol", None)
                or "underlying"
            )
            expiry = getattr(self, "expiration", None)
            if expiry is None:
                expiry = getattr(self, "maturity", None)
            maturity = self._format_maturity_label(expiry)
            ticker = self._safe_plot_token(ticker)
            if self.instrument_class == "future":
                return f"{prefix}_future_{ticker}_{maturity}"

            side = self._safe_plot_token(getattr(self, "option_side", None) or "unknown")
            strike = getattr(self, "strike", None)
            strike_value = (
                format(Decimal(str(strike)).normalize(), "f")
                if strike is not None
                else "strike_unknown"
            )
            return (
                f"{prefix}_option_{ticker}_{side}_{self._safe_plot_token(strike_value)}_{maturity}"
            )

        symbol = getattr(self, "symbol", None) or getattr(self, "ticker", None) or self.short_name
        return f"{prefix}_{kind}_{self._safe_plot_token(symbol)}"

    ## plotting and supporting functions     #######################

    def aggregate_order_queue(
        self, order_queue: Iterable[Order], reverse: bool = False, cumulative: bool = False
    ) -> dict[Price, int]:
        aggregated: dict[Price, int] = defaultdict(int)
        for order in order_queue:
            aggregated[abs(order.price)] += order.quantity

        items = sorted(aggregated.items(), reverse=reverse)

        if cumulative:
            volumes = list(accumulate(volume for _, volume in items))
            items = [(price, volume) for (price, _), volume in zip(items, volumes)]

        return dict(items)

    def plot_lob(self, current_time: int):
        if not self.is_tradable:
            self.logger.info(f"Not tradable instrument {self.name}, skipping LOB plotting.")
            return
        bids = self.aggregate_order_queue(order_queue=self.order_book.resting_orders(side=1))
        asks = self.aggregate_order_queue(order_queue=self.order_book.resting_orders(side=-1))

        if not bids and not asks:
            self.logger.debug(f"Skipping empty LOB plot for {self.name}")
            return

        plot_order_book(
            bids=bids,
            asks=asks,
            output_file=str(
                Path(self.output_dir)
                / "LOB"
                / f"lob_{self.asset_id}_d{self.current_day:03d}_t{current_time:04d}.png"
            ),
            title=f"{self.short_name} | day {self.current_day}, tick {current_time}",
        )

    def calculate_realized_volatility(
        self,
        window: int = 20,
    ) -> dict:
        """
        Calculate rolling realized volatility from closing prices.

        Returns:
            {time_tick: realized_volatility}
        """
        times = sorted(self.traded_prices)

        # Close price for each tick
        closes = {t: float(self.traded_prices[t]["close"]) for t in times}

        # Log returns
        returns = {}
        previous_price = None

        for t in times:
            price = closes[t]
            if previous_price is not None and previous_price > 0 and price > 0:
                returns[t] = math.log(price / previous_price)
            previous_price = price

        # Rolling realized volatility
        volatility = {}
        return_times = sorted(returns)

        for i, t in enumerate(return_times):
            window_returns = list(returns.values())[max(0, i - window + 1) : i + 1]

            volatility[t] = math.sqrt(sum(r * r for r in window_returns))

        return volatility

    def plot_trade_stats(self):
        self.trade_stats_df = pd.DataFrame(
            [
                {
                    "time_tick": timeTick,
                    "agent_group": agentGroup,
                    "cp_group": cpGroup,
                    **values,
                }
                for (timeTick, agentGroup, cpGroup), values in self.trade_stats.items()
            ]
        )

        self.logger.info(f"Volume transfers: {self.trade_stats_df.head(30)}")
        plot_volume_transfers(
            self.trade_stats_df,
            output_file_tpl=f"{self.output_dir}/{str(self)}/Transfers_vol_{str(self)}_",
        )

        # TODO: plot cash transfers
        plot_cash_transfers(
            self.trade_stats_df,
            output_file_tpl=f"{self.output_dir}/{str(self)}/Transfers_cash_{str(self)}_",
        )

    def plot_history(self, traded_prices: dict) -> Path | None:
        traded_prices_float = {
            t: {
                field: float(value) if value is not None else float("nan")
                for field, value in prices.items()
            }
            for t, prices in traded_prices.items()
        }
        df_candlestick = pd.DataFrame.from_dict(traded_prices_float, orient="index")
        df_candlestick.index.name = "time"
        self.logger.info(df_candlestick.head())

        candlestick_filename = (
            Path(self.output_dir) / "candle_plots" / f"{self.candle_plot_stem()}.png"
        )
        report = ReportSession.current(repository=getattr(self, "repository", None))
        if report is not None:
            report.submit(
                task=SessionCandleReport(
                    prices=df_candlestick,
                    output_file=str(candlestick_filename),
                    title=self.candle_title(),
                ),
                prefix="finalization.market_reports",
            )
            return candlestick_filename

        plot_candlestick(
            df=df_candlestick,
            output_file=str(candlestick_filename),
            title=self.candle_title(),
        )
        return None

    def show_summary(self):
        self.logger.info(f"\n\nMarket {str(self)} summary:")
        # self.logger.info(f"Orders matched: {len(self.matched_orders)}")
        self.logger.info(f"Last traded price: {self.last_traded_price}")

        # plot the security values history for all period - take data from DB:
        # TODO: for one day simulations plot the daily candlestick

        report = ReportSession.current(repository=self.repository)
        repository = report.data if report is not None else self.repository

        # Get simulated daily OHLCV from repository
        with PhaseTimings.report_measure("db.prices"):
            eod_prices_df = repository.get_eod_prices(asset_id=self.asset_id)

        # An indicative/theoretical candle is not a simulated execution.
        # Retain the index benchmark, which is not an executable security.
        with PhaseTimings.report_measure("prepare.volume_filter"):
            if self.instrument_class != "index":
                total_executed = (
                    pd.to_numeric(eod_prices_df["volume"], errors="coerce").fillna(0).sum()
                    if "volume" in eod_prices_df.columns
                    else 0
                )
                if total_executed <= 0:
                    self.logger.info(f"Skipping inactive market plot for {self.name}")
                    return

        candlestick_filename = (
            Path(self.output_dir) / "candle_plots" / f"{self.candle_plot_stem()}.png"
        )

        with PhaseTimings.report_measure("plot"):
            if self.historical_ohlcv is not None and self.simulation_dates is not None:
                with PhaseTimings.report_measure("plot.theoretical_history"):
                    theoretical = self.get_theoretical_history()
                if report is not None:
                    report.submit(
                        task=MarketReport(
                            historical=self.historical_ohlcv,
                            simulated=eod_prices_df,
                            simulation_dates=tuple(self.simulation_dates),
                            output_file=str(candlestick_filename),
                            title=self.candle_title(),
                            theoretical=theoretical,
                        ),
                        prefix="finalization.market_reports",
                    )
                else:
                    plot_combined_candles(
                        historical=self.historical_ohlcv,
                        simulated=eod_prices_df,
                        simulation_dates=self.simulation_dates,
                        output_file=str(candlestick_filename),
                        title=self.candle_title(),
                        theoretical=theoretical,
                    )
            else:
                # Derivatives override plot_history to show the theoretical curve.
                # Keep that specialized plot but normalize its legacy filename here.
                eod_prices = eod_prices_df.set_index("day").to_dict(orient="index")
                scheduled_path = self.plot_history(traded_prices=eod_prices)
                # Standard deferred plots already target the canonical filename.
                # Preserve legacy/custom synchronous plot normalization.
                if scheduled_path != candlestick_filename:
                    legacy = Path(self.output_dir) / "candle_plots" / f"candlestick_{self}.png"
                    if legacy.is_file() and legacy != candlestick_filename:
                        legacy.replace(candlestick_filename)

        # plotting by type - TODO: take overall data from DB:
        # plot_by_type(self.orders_by_agent_type,
        #              output_file=f"{config.output_dir}/{str(self)}/orders_by_type_{str(self)}.png",
        #              title=f"Orders by type in {self.name}")
        # plot_by_type(self.trades_by_agent_type,
        #              output_file=f"{config.output_dir}/{str(self)}/trades_by_type_{str(self)}.png",
        #              title=f"Trades by type in {self.name}")
        # plot_by_type(self.trades_by_agent_type_ext,
        #              output_file=f"{config.output_dir}/{str(self)}/trades_by_type_ext_{str(self)}.png",
        #              title=f"Trades by extended type in {self.name}", mode="extended")
        # plot_bid_ask(self.bid_ask_history,
        #              output_file=f"{config.output_dir}/{str(self)}/bid_ask_history_{str(self)}.png",
        #              title=f"Bid ask spread history {str(self)}")
        # calculate and plot realized volatility:
        # window = 50
        # volatility = self.calculate_realized_volatility(window=window)
        # plot_realized_volatility(volatility=volatility,
        #                          output_file=f"{config.output_dir}/{str(self)}/realized_volatility_{str(self)}.png",
        #                          title=f"Realized volatility {str(self)} with window {window}")

        # plot the history of trading between agent groups:
        # self.plot_trade_stats()

    ##################      SoD  and  EoD      ##########################################

    def sod(self) -> None:
        """Standalone instrument opening; managed sessions use the phase hooks."""
        SessionContext.require_unmanaged()
        self.initialize_session()

    def initialize_session(self) -> None:
        if self.status == "active":
            SessionContext.require(SessionPhase.INSTRUMENT_INITIALIZATION, day=self.current_day)
            # Managed engine ownership is established at the first preparation
            # barrier. The fresh opening book remains the standalone/default book.
            self._session_matching_backend = None
            self.logger.info(
                f"\n\n\nStarting Start-of-Day procedure for {self.name}, day: {self.current_day}"
            )
            self.eod_status = "open"
            self._published_mark_clock: tuple[int, int] | None = None

            self._exchange_audit = ExchangeAudit(
                asset_id=self.asset_id, day=self.current_day, tick=0
            )
            self.order_book = self._create_order_book()
            self.event_queue = EventQueue(asset_id=self.asset_id)
            self.matched_orders = []  # stores a list of all trades from the beginning of trading to the end of simulation
            self.matched_orders_hashed = {}  # {order_id: { "price": price, "quantity":quantity }}

            self.bid_ask_history = {}
            self.realized_volatility = {0: 0}
            self._participant_metrics = None
            self._completed_order_flow_index = None
            self._resting_observation_cache = None
            self._public_order_flow_cache = (None, None, {})
            self.orders_by_agent_type = {}
            self.trades_by_agent_type = {}
            self.trades_by_agent_type_ext = {}
            # by groups - including counterparty groups:
            self.trade_history_by_groups = {}

            self.traded_prices = {
                0: {
                    "open": self.last_traded_price,
                    "low": self.last_traded_price,
                    "high": self.last_traded_price,
                    "close": self.last_traded_price,
                    "volume": 0,
                }
            }

            # and let's use the power of DataFrames:
            self.trade_stats = {}
            self.trade_stats_df = pd.DataFrame()

            for participant in self.agents.values():
                # TODO: we can relatively easily make those aggregations in the DB now
                # or at least in the agent's SoD procedure - not, these are attributes of the Security class
                self.orders_by_agent_type.setdefault(
                    participant.group,
                    {"count_buy": 0, "volume_buy": 0, "count_sell": 0, "volume_sell": 0},
                )
                self.trades_by_agent_type.setdefault(
                    participant.group,
                    {"count_buy": 0, "volume_buy": 0, "count_sell": 0, "volume_sell": 0},
                )
                self.trades_by_agent_type_ext.setdefault(
                    participant.group,
                    {
                        "count_buy": {"arrived": 0, "waited": 0},
                        "volume_buy": {"arrived": 0, "waited": 0},
                        "count_sell": {"arrived": 0, "waited": 0},
                        "volume_sell": {"arrived": 0, "waited": 0},
                    },
                )
                # this one is tricky as requires n-square combination
                # TODO: but also with already existing groups!
                # and then by time...

            for g1 in self.agent_groups:
                for g2 in self.agent_groups:
                    self.trade_history_by_groups.setdefault(g1, {}).setdefault(
                        g2,
                        {
                            "count_buy": {"arrived": 0, "waited": 0},
                            "volume_buy": {"arrived": 0, "waited": 0},
                            "count_sell": {"arrived": 0, "waited": 0},
                            "volume_sell": {"arrived": 0, "waited": 0},
                        },
                    )

    def prepare_session_reference_data(self) -> None:
        """Derived instruments may supply an opening model/mark in this phase."""
        SessionContext.require(SessionPhase.REFERENCE_DATA)

    def close_session(self) -> None:
        """Freeze completed trading history without generating new cancellations."""
        if self.eod_status == "closed":
            return
        SessionContext.require(SessionPhase.MARKET_CLOSE, day=self.current_day)
        if self.eod_status != "open":
            raise RuntimeError(f"Cannot close market in state {self.eod_status}")
        self.logger.info(f"Starting EoD procedure of day: {self.current_day}")
        self.eod_status = "closing"
        self._completed_order_flow_index = None
        self._resting_observation_cache = None
        self._public_order_flow_cache = (None, None, {})
        self.traded_prices_df = (
            pd.DataFrame.from_dict(self.traded_prices, orient="index")
            .rename_axis("time_tick")
            .reset_index()[["time_tick", "open", "high", "low", "close", "volume"]]
        )
        self.traded_prices_df["asset_id"] = self.asset_id
        self.traded_prices_df["day"] = self.current_day

    def finalize_session_prices(self) -> None:
        """Tradable instruments retain their last traded price."""
        SessionContext.require(SessionPhase.PRICE_FINALIZATION)

    def prepare_expiry(self) -> ExpiryBatch | None:
        """Publish contract obligations without changing participant accounts."""
        # Expired venues retain the clock of their last trading session.
        SessionContext.require(
            SessionPhase.CONTRACT_SETTLEMENT,
            day=self.current_day if self.status == "active" else None,
        )
        return None

    def complete_expiry(self, *, batch: ExpiryBatch) -> None:
        """Instrument lifecycle acknowledgement, after successful settlement."""
        SessionContext.require(SessionPhase.CONTRACT_SETTLEMENT, day=self.current_day)
        if (
            batch.day != self.current_day
            or batch.terms.asset_id != self.asset_id
            or batch.terms.instrument_class != self.instrument_class
            or batch.participant_ids != tuple(self.agents)
            or self.status != "active"
        ):
            raise ValueError("Expiry acknowledgement does not match the live contract")

    def persist_eod(self) -> None:
        if self.eod_status == "closed":
            return
        SessionContext.require(SessionPhase.MARKET_PERSISTENCE, day=self.current_day)
        if self.eod_status == "closing":
            metrics = self._require_participant_metrics(day=self.current_day)
            self.eod_status = "closed"
            self.current_day += 1
            self.current_time = 0

            # Reading process configuration at every EoD is unnecessary.
            # The entry point resolves .env/CLI once, then freezes this value
            # on each market; old checkpoints without the attribute default off.
            reconcile_enabled = getattr(self, "reconcile_order_flow", False)
            reconciliation_checks = None
            order_audit_rows = None
            if reconcile_enabled:
                check_started = perf_counter()
                order_audit_rows = self._build_order_audit_rows()
                reconciliation_checks = reconcile_order_flow(
                    self, day=self.current_day - 1, order_rows=order_audit_rows
                )
                failures = summarize_failures(reconciliation_checks)
                self.logger.info(
                    "Order flow reconciliation asset={} day={} compute_s={:.3f}",
                    self.asset_id,
                    self.current_day - 1,
                    perf_counter() - check_started,
                )
                if failures:
                    # Persist the typed failing facts before aborting EoD.
                    self.repository.save_order_flow_checks(reconciliation_checks)
                    raise ValueError(
                        f"Order-flow reconciliation failed for asset={self.asset_id}, "
                        f"day={self.current_day - 1}: " + "; ".join(failures)
                    )

            if self.instrument_class == "stock":
                self.logger.info(f"Traded_prices_df: {self.traded_prices_df.head()}")

                self.logger.info("Saving traded prices for stock...")
                self.repository.save_traded_prices(self.traded_prices_df)

                # eod_prices
                eod_prices_df = pd.DataFrame(
                    [
                        {
                            "open": self.traded_prices_df.loc[
                                self.traded_prices_df["time_tick"] == 0, "open"
                            ].iloc[0],
                            "high": self.traded_prices_df["high"].max(),
                            "low": self.traded_prices_df["low"].min(),
                            "close": self.traded_prices_df.loc[
                                self.traded_prices_df["time_tick"].idxmax(), "close"
                            ],
                            "volume": self.traded_prices_df["volume"].sum(),
                            "asset_id": self.asset_id,
                            "day": self.current_day - 1,
                        }
                    ]
                )

                self.repository.save_eod_prices(eod_prices_df=eod_prices_df)

                self.completed_daily_closes.append(float(eod_prices_df["close"].iloc[0]))

            # All submitted orders are persisted, including fully executed and
            # expired/cancelled orders. Trades are persisted separately below.
            order_rows = (
                order_audit_rows if order_audit_rows is not None else self._build_order_audit_rows()
            )
            orders_df = pd.DataFrame(
                order_rows,
                columns=[
                    "day",
                    "price",
                    "order_type",
                    "quantity",
                    "agent_id",
                    "time",
                    "order_id",
                    "asset_id",
                    "executed_price",
                    "executed_mode",
                    "parent_id",
                    "root_order_id",
                    "seq_num",
                    "matched_with",
                    "valid_until",
                    "status",
                    "cancel_reason",
                    "cancel_time",
                    "executed_quantity",
                ],
            )
            # Build nullable references from the original Python integers;
            # float64 inference would round distinct child IDs above 2**53.
            for id_column in ("order_id", "parent_id", "root_order_id", "matched_with", "seq_num"):
                orders_df[id_column] = pd.array(
                    [row.get(id_column) for row in order_rows], dtype="Int64"
                )
            orders_df["day"] = self.current_day - 1
            self.repository.save_orders(orders_df=orders_df)

            matched_orders = []
            for order_id, matched_order in self.matched_orders_hashed.items():
                matched_orders.append(
                    {
                        "asset_id": matched_order.order.asset_id,
                        "agent_id": matched_order.order.agent_id,
                        "order_id": order_id,
                        "order_side": matched_order.order.order_type,
                        "matched_with": matched_order.order.matched_with,
                        "executed_mode": matched_order.order.executed_mode,
                        "executed_price": matched_order.price,
                        "executed_time": matched_order.time,
                        "executed_volume": matched_order.volume,
                        "cash": matched_order.cash,
                        "phase": matched_order.phase,
                        "day": self.current_day - 1,
                    }
                )
            matched_orders_df = pd.DataFrame(
                matched_orders,
                columns=[
                    "asset_id",
                    "agent_id",
                    "order_id",
                    "order_side",
                    "matched_with",
                    "executed_mode",
                    "executed_price",
                    "executed_time",
                    "executed_volume",
                    "cash",
                    "phase",
                    "day",
                ],
            )
            for id_column in ("order_id", "matched_with"):
                matched_orders_df[id_column] = pd.array(
                    [row.get(id_column) for row in matched_orders], dtype="Int64"
                )
            # Keep large integer IDs exact rather than letting float64 round them.
            matched_orders_df = matched_orders_df.astype(
                {
                    "asset_id": "int64",
                    "agent_id": "int64",
                    "order_id": "int64",
                    "order_side": "int64",
                    "matched_with": "Int64",
                    "executed_mode": "object",
                    "executed_price": "float64",
                    "executed_time": "int64",
                    "executed_volume": "int64",
                    "cash": "float64",
                    "phase": "object",
                    "day": "int64",
                }
            )
            self.repository.save_trades(trades_df=matched_orders_df)

            # Canonical exchange executions: exactly one row per match.
            # Persist at EoD like the existing market_trades ledger.
            if hasattr(self.repository, "save_executions"):
                self.repository.save_executions(
                    executions_df=pd.DataFrame(
                        self._executions,
                        columns=[
                            "day",
                            "time_tick",
                            "event_seq",
                            "arrival_seq",
                            "asset_id",
                            "price",
                            "quantity",
                            "buy_order_id",
                            "sell_order_id",
                            "buy_agent_id",
                            "sell_agent_id",
                            "aggressor_side",
                            "trading_phase",
                        ],
                    )
                )

            # The eighth check verifies database-generated IDs only when
            # reconciliation is enabled. Skip both its query and all fact writes
            # during regular fast simulation runs.
            if reconciliation_checks is not None:
                write_started = perf_counter()
                id_metrics = self.repository.execution_id_metrics(
                    day=self.current_day - 1,
                    asset_id=self.asset_id,
                    expected_count=len(self._executions),
                )
                reconciliation_checks["eod_chk_ids"].append(id_metrics)
                self.repository.save_order_flow_checks(reconciliation_checks)
                self.logger.info(
                    "Order flow reconciliation asset={} day={} persist_s={:.3f}",
                    self.asset_id,
                    self.current_day - 1,
                    perf_counter() - write_started,
                )
                if not id_metrics["passed"]:
                    raise ValueError(
                        f"Execution ID reconciliation failed for asset={self.asset_id}, "
                        f"day={self.current_day - 1}: "
                        f"stored={id_metrics['stored']}, expected={id_metrics['expected']}, "
                        f"distinct={id_metrics['distinct_ids']}, null={id_metrics['null_ids']}"
                    )

            # EOD liquidity diagnostics: all submitted orders (not just unmatched),
            # actual executions, and per-market-maker limits.

            maker_groups = metrics.maker_groups
            mm_buy = sum(
                int(self.orders_by_agent_type.get(group, {}).get("volume_buy", 0))
                for group in maker_groups
            )
            mm_sell = sum(
                int(self.orders_by_agent_type.get(group, {}).get("volume_sell", 0))
                for group in maker_groups
            )
            row = {
                "day": self.current_day - 1,
                "asset_id": self.asset_id,
                "instrument_class": self.instrument_class,
                "historical_daily_volume": historical_volume(self),
                "executed_volume": int(self.traded_prices_df["volume"].sum()),
                "submitted_buy_volume": sum(
                    int(g["volume_buy"]) for g in self.orders_by_agent_type.values()
                ),
                "submitted_sell_volume": sum(
                    int(g["volume_sell"]) for g in self.orders_by_agent_type.values()
                ),
                "mm_submitted_buy_volume": mm_buy,
                "mm_submitted_sell_volume": mm_sell,
                "mm_executed_volume": metrics.executed_volume,
                "mm_inventory_limit": metrics.inventory_limit,
                "mm_daily_volume_limit": metrics.daily_volume_limit,
                "mm_blocked_quote_calls": metrics.blocked_quote_calls,
            }
            self.repository.save_eod_instrument_liquidity([row])

            if self.instrument_class in {"future", "option"} and hasattr(
                self.repository, "save_eod_derivative_open_interest"
            ):
                self.repository.save_eod_derivative_open_interest(
                    [self.derivative_open_interest_row(day=self.current_day - 1)]
                )
            self.logger.info(f"EOD liquidity diagnostics: {row}")

            if self.status != "active" and self.instrument_class == "stock":
                # other instruments cleaned up in their subclasses.
                self.cleanup()
            self.logger.info(f"EoD procedure of day: {self.current_day - 1} completed.\n\n")
        else:
            raise ValueError(f"Unknown eod status: {self.eod_status}")

    def cleanup(self):
        self.logger.info(f"Cleaning up the security {self.name} ...")
        self.order_book = None
        self.matched_orders = None  # stores a list of all trades from the beginning of trading to the end of simulation
        self.matched_orders_hashed = None  # {order_id: { "price": price, "quantity":quantity }}

        self.bid_ask_history = None
        self.realized_volatility = None
        self.orders_by_agent_type = None
        self.trades_by_agent_type = None
        self.trades_by_agent_type_ext = None
        # by groups - including counterparty groups:
        self.trade_history_by_groups = None

        self.traded_prices = None

        self.trade_stats = None
        self.trade_stats_df = None

        self.orders_by_agent_type = None
        self.trades_by_agent_type = None
        self.trades_by_agent_type_ext = None
        self.trade_history_by_groups = None

    @property
    def _backend(self) -> MatchingBackend:
        # The managed serial executor may bind a process-local engine for this
        # session. The standalone backend remains independent and pickleable.
        session_backend = getattr(self, "_session_matching_backend", None)
        if session_backend is not None:
            return session_backend
        # Standalone fixtures can construct the instrument without __init__.
        backend = getattr(self, "_matching_backend", None)
        if backend is None:
            backend = self._matching_backend = PythonMatchingBackend()
        return backend

    def _create_order_book(self) -> MatchingBook:
        # Support checkpoints captured before the child-ID migration. Existing
        # legacy IDs were below CHILD_FLAG, so the new namespace is disjoint.
        if not hasattr(self, "child_ids"):
            self.child_ids = id_generator.child_ids_for(self.asset_id)
        audit = self._audit
        audit.asset_id = self.asset_id
        audit.day = getattr(self, "current_day", 0)
        return self._backend.create_book(
            asset_id=self.asset_id, child_ids=self.child_ids, audit=audit
        )

    def get_theoretical_history(self) -> pd.Series | None:
        return None
