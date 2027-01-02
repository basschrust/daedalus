"""Exchange-side private snapshot publisher. No private observations are broadcast."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from itertools import chain

from marketsim.market.fourheap.exchange_events import Command, OwnOrderObservation
from marketsim.market.market_data.participant_view import (
    CashBalanceView,
    CommandAcknowledgement,
    OrderArrivalView,
    OwnExecutionView,
    OwnOrderView,
    ParticipantReports,
    ParticipantView,
    PendingCommandView,
    PositionView,
)
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext, TickPhase


class ParticipantViewPublisher:
    @staticmethod
    def _decimal(value) -> Decimal:
        return Decimal(value) if isinstance(value, Decimal) else Decimal(str(value))

    @classmethod
    def capture(
        cls,
        agent,
        markets,
        *,
        agent_id: int,
        day: int,
        tick: int,
        previous_session_reports: ParticipantReports | None = None,
        report_cache: CompletedReportCache | None = None,
        report_batch: ParticipantReportBatch | None = None,
        order_cache: ParticipantOrderViewCache | None = None,
        order_batch: ParticipantOrderBatch | None = None,
        timings: PhaseTimings | None = None,
    ) -> ParticipantView:
        context = TickContext.require_owner(agent_id, tick=tick)
        if context is None or context.day != day or agent.agent_id != agent_id:
            raise RuntimeError("Private participant view requires its owner's decision context")
        if order_cache is not None and order_cache.day != day:
            raise RuntimeError("Participant order cache belongs to another session")
        timings = timings if timings is not None else PhaseTimings()
        positions = []
        with timings.measure("decision.observations.participant.positions"):
            for asset_id in sorted(set(agent.position) | set(agent.futures_position)):
                future = agent.futures_value.get(asset_id, {})
                positions.append(
                    PositionView(
                        asset_id=int(asset_id),
                        quantity=int(agent.position.get(asset_id, 0)),
                        futures_quantity=int(agent.futures_position.get(asset_id, 0)),
                        collateral=cls._decimal(future.get("collateral", 0)),
                        unsettled_pnl=cls._decimal(future.get("unsettled_pnl", 0)),
                        average_initial_price=(
                            cls._decimal(future["avg_initial_price"])
                            if "avg_initial_price" in future
                            else None
                        ),
                        settlement_price=(
                            cls._decimal(future["settlement_price"])
                            if "settlement_price" in future
                            else None
                        ),
                    )
                )
        if order_batch is not None:
            orders, pending_commands = order_batch.for_owner(agent_id=agent_id, day=day, tick=tick)
        else:
            orders = []
            pending_commands = []
            with timings.measure("decision.observations.participant.orders_and_pending"):
                for asset_id, market in sorted(markets.items()):
                    if agent_id not in market.agents:
                        continue
                    if (
                        market.status != "active"
                        or market.current_day != day
                        or not market.is_tradable
                    ):
                        continue
                    with timings.measure("decision.observations.participant.open_orders"):
                        observations = market.own_open_orders(agent_id=agent_id, current_time=tick)
                        orders.extend(
                            cls._order_views(
                                market=market,
                                asset_id=asset_id,
                                agent_id=agent_id,
                                observations=observations,
                                cache=order_cache,
                            )
                        )
                    with timings.measure("decision.observations.participant.pending_commands"):
                        commands = market.event_queue.own_pending_commands(
                            agent_id=agent_id, current_time=tick
                        )
                        pending_commands.extend(
                            cls._command_views(
                                asset_id=asset_id,
                                agent_id=agent_id,
                                commands=commands,
                                cache=order_cache,
                            )
                        )
        with timings.measure("decision.observations.participant.completed_reports"):
            if tick == 0:
                if report_batch is not None:
                    raise RuntimeError("The opening decision uses carried session reports")
                reports = previous_session_reports
                if reports is not None and (reports.agent_id, reports.day) != (agent_id, day - 1):
                    raise RuntimeError("Carried reports belong to another participant or session")
            elif report_batch is not None:
                reports = report_batch.for_owner(agent_id=agent_id, day=day, tick=tick - 1)
            else:
                reports = cls.completed_reports(
                    markets, agent_id=agent_id, day=day, tick=tick - 1, cache=report_cache
                )
        with timings.measure("decision.observations.participant.cash"):
            cash_balances = tuple(
                CashBalanceView(str(currency), cls._decimal(amount))
                for currency, amount in sorted(agent.cash.items())
            )
        return ParticipantView(
            agent_id=agent_id,
            day=day,
            tick=tick,
            base_currency=str(agent.base_currency),
            positions=tuple(positions),
            cash_balances=cash_balances,
            open_orders=tuple(orders),
            pending_commands=tuple(pending_commands),
            reports=reports,
        )

    @classmethod
    def _order_views(
        cls,
        *,
        market,
        asset_id: int,
        agent_id: int,
        observations: tuple[OwnOrderObservation, ...],
        cache: ParticipantOrderViewCache | None,
    ) -> tuple[OwnOrderView, ...]:
        key = (asset_id, agent_id)
        if not observations:
            if cache is not None:
                cache.orders.pop(key, None)
                cache._order_images.pop(key, None)
            return ()
        records = market._submitted_order_records
        previous = cache.orders.get(key, {}) if cache is not None else {}
        image = cache._order_images.get(key) if cache is not None else None
        if image is not None and cache._same_records(image[0], observations):
            # The mutation index proves that membership/order fields did not
            # change. Still verify the authoritative root ownership and exact
            # original price, including in manually constructed fixtures.
            for observation in observations:
                record = records[observation.root_order_id]
                if record["agent_id"] != agent_id:
                    raise AssertionError("Own order observation references a foreign root")
                if previous[observation.order_id][1] is not record["price"]:
                    break
            else:
                return image[1]
        current: dict[int, tuple[OwnOrderObservation, object, OwnOrderView]] = {}
        views = []
        for observation in observations:
            # Always check the root owner. The observed price is the original
            # limit, not a split descendant's price or an execution price.
            record = records[observation.root_order_id]
            if record["agent_id"] != agent_id:
                raise AssertionError("Own order observation references a foreign root")
            raw_price = record["price"]
            old = previous.get(observation.order_id)
            # Identity, not numeric equality: Decimal scale/sign and scalar
            # representations must remain exact for the private transport.
            if old is not None and old[0] is observation and old[1] is raw_price:
                entry = old
            else:
                entry = (
                    observation,
                    raw_price,
                    OwnOrderView(
                        asset_id=asset_id,
                        order_id=observation.order_id,
                        root_order_id=observation.root_order_id,
                        order_type=observation.order_type,
                        price=cls._decimal(raw_price),
                        quantity=int(observation.quantity),
                        arrival_tick=observation.time,
                        valid_until=observation.valid_until,
                        awaiting_arrival=observation.awaiting_arrival,
                    ),
                )
            if cache is not None:
                current[observation.order_id] = entry
            views.append(entry[2])
        result = tuple(views)
        if cache is not None:
            # Drop no-longer-visible IDs rather than retaining session history.
            cache.orders[key] = current
            if image is not None and cache._same_records(image[1], result):
                result = image[1]
            cache._order_images[key] = (observations, result)
        return result

    @classmethod
    def _command_views(
        cls,
        *,
        asset_id: int,
        agent_id: int,
        commands: tuple[Command, ...],
        cache: ParticipantOrderViewCache | None,
    ) -> tuple[PendingCommandView, ...]:
        partition_key = (asset_id, agent_id)
        if not commands:
            if cache is not None:
                cache.commands.pop(partition_key, None)
                cache._command_images.pop(partition_key, None)
            return ()
        previous = cache.commands.get(partition_key, {}) if cache is not None else {}
        image = cache._command_images.get(partition_key) if cache is not None else None
        if image is not None and cache._same_records(image[0], commands):
            return image[1]
        current: dict[tuple[int, str], tuple[Command, PendingCommandView]] = {}
        views = []
        for command in commands:
            key = (command.time, command.request_id)
            old = previous.get(key)
            if old is not None and old[0] is command:
                entry = old
            else:
                new_price = getattr(command, "new_price", None)
                entry = (
                    command,
                    PendingCommandView(
                        asset_id=asset_id,
                        arrival_tick=command.time,
                        request_id=command.request_id,
                        command_type=type(command).__name__,
                        root_order_id=getattr(command, "root_order_id", None),
                        replacement_order_id=getattr(command, "replacement_order_id", None),
                        new_price=cls._decimal(new_price) if new_price is not None else None,
                        new_total_quantity=getattr(command, "new_total_quantity", None),
                        resting_before_tick=getattr(command, "resting_before_tick", None),
                        root_order_ids=getattr(command, "root_order_ids", None),
                    ),
                )
            if cache is not None:
                current[key] = entry
            views.append(entry[1])
        result = tuple(views)
        if cache is not None:
            cache.commands[partition_key] = current
            if image is not None and cache._same_records(image[1], result):
                result = image[1]
            cache._command_images[partition_key] = (commands, result)
        return result

    @classmethod
    def completed_reports(
        cls,
        markets,
        *,
        agent_id: int,
        day: int,
        tick: int,
        cache: CompletedReportCache | None = None,
    ) -> ParticipantReports:
        """Read the previous decision tick, or the just-settled tick at valuation."""
        context = TickContext.require(TickPhase.DECISION, TickPhase.VALUATION)
        if context is None or context.day != day:
            raise RuntimeError("Completed reports require a managed session")
        if context.phase is TickPhase.DECISION:
            TickContext.require_owner(agent_id)
            if tick != context.tick - 1:
                raise RuntimeError("Decision reports must come from the preceding tick")
        elif tick != context.tick:
            raise RuntimeError("Valuation reports must come from the settled tick")
        arrivals = []
        executions = []
        acknowledgements = []
        for market in sorted(markets.values(), key=lambda market: market.asset_id):
            if (
                market.status != "active"
                or not market.is_tradable
                or market.current_day != day
                or agent_id not in market.agents
            ):
                continue
            reports = (
                cache.for_market(market=market, day=day, tick=tick, agent_id=agent_id)
                if cache is not None
                else cls._market_reports(market, day=day, tick=tick, agent_id=agent_id).get(
                    agent_id
                )
            )
            if reports is not None:
                arrivals.extend(reports.arrivals)
                executions.extend(reports.executions)
                acknowledgements.extend(reports.acknowledgements)
        return ParticipantReports(
            agent_id, day, tick, tuple(arrivals), tuple(executions), tuple(acknowledgements)
        )

    @classmethod
    def _market_reports(
        cls, market, *, day: int, tick: int, agent_id: int | None = None
    ) -> dict[int, ParticipantReports]:
        """Scan each completed audit tail once, partitioning detached rows by owner."""
        arrivals: dict[int, list[OrderArrivalView]] = defaultdict(list)
        executions: dict[int, list[OwnExecutionView]] = defaultdict(list)
        acknowledgements: dict[int, list[CommandAcknowledgement]] = defaultdict(list)
        for arrival_tick, event_seq, order_id in reversed(market._order_arrivals):
            if arrival_tick < tick:
                break
            if arrival_tick != tick:
                continue
            record = market._submitted_order_records[order_id]
            owner = record["agent_id"]
            if agent_id is not None and owner != agent_id:
                continue
            arrivals[owner].append(
                OrderArrivalView(
                    asset_id=market.asset_id,
                    day=day,
                    tick=tick,
                    event_seq=event_seq,
                    order_id=order_id,
                    order_type=record["order_type"],
                    price=cls._decimal(record["price"]),
                    quantity=int(record["quantity"]),
                )
            )
        for row in reversed(market._executions):
            if (row["day"], row["time_tick"]) < (day, tick):
                break
            if (row["day"], row["time_tick"]) != (day, tick):
                continue
            for side, prefix in ((1, "buy"), (-1, "sell")):
                owner = row[f"{prefix}_agent_id"]
                if agent_id is not None and owner != agent_id:
                    continue
                order_id = row[f"{prefix}_order_id"]
                record = market._submitted_order_records.get(order_id)
                if record is None:
                    record = market._order_remainders[order_id]
                executions[owner].append(
                    OwnExecutionView(
                        asset_id=market.asset_id,
                        day=day,
                        tick=tick,
                        event_seq=row["event_seq"],
                        order_id=order_id,
                        root_order_id=record["root_order_id"],
                        order_type=side,
                        price=cls._decimal(row["price"]),
                        quantity=int(row["quantity"]),
                    )
                )
        for result in reversed(market._exchange_command_results):
            command = result.command
            if (command.day, command.time) < (day, tick):
                break
            if (command.day, command.time) != (day, tick):
                continue
            owner = command.agent_id
            if agent_id is not None and owner != agent_id:
                continue
            acknowledgements[owner].append(
                CommandAcknowledgement(
                    asset_id=command.asset_id,
                    day=day,
                    tick=tick,
                    request_id=command.request_id,
                    command_type=type(command).__name__,
                    status=result.status,
                    reason=result.reason,
                    cancelled_order_ids=tuple(result.cancelled_order_ids),
                    cancelled_quantity=result.cancelled_quantity,
                    replacement_order_id=result.replacement_order_id,
                    replacement_quantity=result.replacement_quantity,
                    event_seq=result.event_seq,
                )
            )
        return {
            owner: ParticipantReports(
                owner,
                day,
                tick,
                tuple(reversed(arrivals.get(owner, ()))),
                tuple(
                    sorted(
                        executions.get(owner, ()),
                        key=lambda report: (report.event_seq, -report.order_type),
                    )
                ),
                tuple(reversed(acknowledgements.get(owner, ()))),
            )
            for owner in arrivals.keys() | executions.keys() | acknowledgements.keys()
        }


class ParticipantReportBatch:
    """Coordinator-local, completed-tick reports indexed by owner.

    Reuse the existing market audit-tail publisher. Assemble partitions in
    ascending asset order, retaining the exact within-market row order. The
    batch itself is never sent to a strategy, worker or checkpoint.
    """

    def __init__(self, *, day: int, tick: int, reports: dict[int, ParticipantReports]) -> None:
        self.day = day
        self.tick = tick
        self._reports = reports

    @staticmethod
    def _require_clock(*, day: int, tick: int) -> TickContext:
        context = TickContext.require(TickPhase.DECISION, TickPhase.VALUATION)
        if (
            context is None
            or context.day != day
            or context.asset_id is not None
            or tick < 0
            or tick != context.tick - (1 if context.phase is TickPhase.DECISION else 0)
        ):
            raise RuntimeError("Private report batch requires the completed report clock")
        return context

    @classmethod
    def publish(cls, markets, *, day: int, tick: int) -> ParticipantReportBatch:
        context = cls._require_clock(day=day, tick=tick)
        if context.agent_id is not None:
            raise RuntimeError("Private report batching requires the coordinator")
        # Scan every eligible market once, not once for every participant.
        # Check membership just as in the direct, owner-scoped publisher;
        # historical audit rows can belong to a no-longer-registered owner.
        groups: dict[int, list[ParticipantReports]] = defaultdict(list)
        for market in sorted(markets.values(), key=lambda market: market.asset_id):
            if (
                market.status != "active"
                or not market.is_tradable
                or market.current_day != day
                or not market.agents
            ):
                continue
            for owner, reports in ParticipantViewPublisher._market_reports(
                market, day=day, tick=tick
            ).items():
                if owner in market.agents:
                    groups[owner].append(reports)

        # A one-market partition is already an immutable ParticipantReports.
        # Multi-market owners get the same concatenation as the direct path.
        result = {
            owner: parts[0]
            if len(parts) == 1
            else ParticipantReports(
                owner,
                day,
                tick,
                tuple(chain.from_iterable(part.arrivals for part in parts)),
                tuple(chain.from_iterable(part.executions for part in parts)),
                tuple(chain.from_iterable(part.acknowledgements for part in parts)),
            )
            for owner, parts in groups.items()
        }
        return cls(day=day, tick=tick, reports=result)

    def for_owner(self, *, agent_id: int, day: int, tick: int) -> ParticipantReports:
        context = self._require_clock(day=day, tick=tick)
        if (day, tick) != (self.day, self.tick):
            raise RuntimeError("Private report batch belongs to another completed tick")
        if context.phase is TickPhase.DECISION:
            TickContext.require_owner(agent_id)
        elif context.agent_id is not None:
            raise RuntimeError("Final report collection requires the coordinator")
        # Empty reports (rather than None) are part of the existing contract
        # for every completed tick, including participants with no activity.
        reports = self._reports.get(agent_id)
        if reports is not None:
            return reports
        return ParticipantReports(agent_id, day, tick, (), (), ())


class ParticipantOrderBatch:
    """One frozen-clock, coordinator-local publication; readers see only their own rows."""

    def __init__(
        self,
        *,
        day: int,
        tick: int,
        orders: dict[int, tuple[OwnOrderView, ...]],
        commands: dict[int, tuple[PendingCommandView, ...]],
    ) -> None:
        self.day = day
        self.tick = tick
        self._orders = orders
        self._commands = commands

    def for_owner(
        self, *, agent_id: int, day: int, tick: int
    ) -> tuple[tuple[OwnOrderView, ...], tuple[PendingCommandView, ...]]:
        context = TickContext.require_owner(agent_id, tick=tick)
        if context is None or context.day != day or (day, tick) != (self.day, self.tick):
            raise RuntimeError("Private order batch belongs to another decision clock")
        return self._orders.get(agent_id, ()), self._commands.get(agent_id, ())


class ParticipantOrderViewCache:
    """Session-local immutable DTO reuse, scoped by venue and authenticated owner.

    Source observations are themselves immutable. Retained references prove
    identity without deep comparison, hashing, or reliance on mutable Orders.
    The coordinator alone owns this cache; it is never sent to a worker.
    """

    def __init__(self, *, day: int) -> None:
        self.day = day
        self.orders: dict[
            tuple[int, int], dict[int, tuple[OwnOrderObservation, object, OwnOrderView]]
        ] = {}
        self.commands: dict[
            tuple[int, int], dict[tuple[int, str], tuple[Command, PendingCommandView]]
        ] = {}

        self._order_images: dict[
            tuple[int, int], tuple[tuple[OwnOrderObservation, ...], tuple[OwnOrderView, ...]]
        ] = {}
        self._command_images: dict[
            tuple[int, int], tuple[tuple[Command, ...], tuple[PendingCommandView, ...]]
        ] = {}
        self._owner_orders: dict[
            int, tuple[tuple[tuple[OwnOrderView, ...], ...], tuple[OwnOrderView, ...]]
        ] = {}
        self._owner_commands: dict[
            int, tuple[tuple[tuple[PendingCommandView, ...], ...], tuple[PendingCommandView, ...]]
        ] = {}
        self._published_tick: int | None = None

    @staticmethod
    def _same_records[T](before: tuple[T, ...], after: tuple[T, ...]) -> bool:
        return before is after or (
            len(before) == len(after) and all(a is b for a, b in zip(before, after, strict=True))
        )

    @classmethod
    def _assemble[T](
        cls,
        groups: dict[int, list[tuple[T, ...]]],
        previous: dict[int, tuple[tuple[tuple[T, ...], ...], tuple[T, ...]]],
    ) -> dict[int, tuple[tuple[tuple[T, ...], ...], tuple[T, ...]]]:
        result = {}
        for owner, partitions in groups.items():
            parts = tuple(partitions)
            old = previous.get(owner)
            if old is not None and cls._same_records(old[0], parts):
                result[owner] = old
            else:
                rows = parts[0] if len(parts) == 1 else tuple(chain.from_iterable(parts))
                result[owner] = (parts, rows)
        return result

    def publish(self, markets, *, tick: int, timings: PhaseTimings) -> ParticipantOrderBatch:
        """Visit venues once, then only owners with nonempty order/command partitions.

        All sources are derived from existing queue bucket invalidations and book
        journals. Empty/disappearing partitions are dropped; registrations and
        market eligibility are rechecked every barrier. Original asset ordering
        is independent of journal, scheduling and worker order.
        """
        context = TickContext.require_coordinator_decision(tick=tick)
        if context.day != self.day:
            raise RuntimeError("Participant order cache belongs to another session")
        if self._published_tick is not None and tick <= self._published_tick:
            raise RuntimeError("Private orders must be published once per advancing tick")
        order_groups: dict[int, list[tuple[OwnOrderView, ...]]] = defaultdict(list)
        command_groups: dict[int, list[tuple[PendingCommandView, ...]]] = defaultdict(list)
        seen_orders = set()
        seen_commands = set()
        for asset_id, market in sorted(markets.items()):
            if (
                market.status != "active"
                or market.current_day != self.day
                or not market.is_tradable
                or not market.agents
            ):
                continue
            orders, commands = market.private_observation_partitions(tick=tick)
            with timings.measure("decision.observations.participant.open_orders"):
                for owner, observations in orders.items():
                    if owner not in market.agents:
                        continue
                    seen_orders.add((asset_id, owner))
                    order_groups[owner].append(
                        ParticipantViewPublisher._order_views(
                            market=market,
                            asset_id=asset_id,
                            agent_id=owner,
                            observations=observations,
                            cache=self,
                        )
                    )
            with timings.measure("decision.observations.participant.pending_commands"):
                for owner, pending in commands.items():
                    if owner not in market.agents:
                        continue
                    seen_commands.add((asset_id, owner))
                    command_groups[owner].append(
                        ParticipantViewPublisher._command_views(
                            asset_id=asset_id,
                            agent_id=owner,
                            commands=pending,
                            cache=self,
                        )
                    )

        # Evict before assembling: expired/deregistered/closed partitions must
        # not survive merely because they no longer occur in the sparse source.
        for key in self.orders.keys() - seen_orders:
            del self.orders[key]
            self._order_images.pop(key, None)
        for key in self.commands.keys() - seen_commands:
            del self.commands[key]
            self._command_images.pop(key, None)
        self._owner_orders = self._assemble(order_groups, self._owner_orders)
        self._owner_commands = self._assemble(command_groups, self._owner_commands)
        self._published_tick = tick
        return ParticipantOrderBatch(
            day=self.day,
            tick=tick,
            orders={owner: image[1] for owner, image in self._owner_orders.items()},
            commands={owner: image[1] for owner, image in self._owner_commands.items()},
        )


class CompletedReportCache:
    """Tick-local, trusted owner partition of completed reports; never sent to agents."""

    def __init__(self) -> None:
        self._reports: dict[tuple[int, int, int], dict[int, ParticipantReports]] = {}

    def for_market(
        self, *, market, day: int, tick: int, agent_id: int
    ) -> ParticipantReports | None:
        # The publisher has already checked the authenticated owner, membership
        # and permitted report clock. Recheck ownership at this private boundary.
        context = TickContext.require(TickPhase.DECISION, TickPhase.VALUATION)
        if context is None or context.day != day:
            raise RuntimeError("Completed reports require a managed session")
        if context.phase is TickPhase.DECISION:
            TickContext.require_owner(agent_id)
            if tick != context.tick - 1:
                raise RuntimeError("Decision reports must come from the preceding tick")
        elif tick != context.tick:
            raise RuntimeError("Valuation reports must come from the settled tick")
        if agent_id not in market.agents:
            raise RuntimeError("Participant is not registered at this market")
        key = (id(market), day, tick)
        if key not in self._reports:
            self._reports[key] = ParticipantViewPublisher._market_reports(
                market, day=day, tick=tick
            )
        return self._reports[key].get(agent_id)
