"""Exchange-side private snapshot publisher. No private observations are broadcast."""

from __future__ import annotations

from decimal import Decimal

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
    ) -> ParticipantView:
        context = TickContext.require_owner(agent_id, tick=tick)
        if context is None or context.day != day or agent.agent_id != agent_id:
            raise RuntimeError("Private participant view requires its owner's decision context")
        positions = []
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
        orders = []
        pending_commands = []
        for asset_id, market in sorted(markets.items()):
            if agent_id not in market.agents:
                continue
            if market.status != "active" or market.current_day != day or not market.is_tradable:
                continue
            for observation in market.own_open_orders(agent_id=agent_id, current_time=tick):
                # The root submission record contains the original immutable
                # limit price, including for all its split resting descendants.
                record = market._submitted_order_records[observation.root_order_id]
                if record["agent_id"] != agent_id:
                    raise AssertionError("Own order observation references a foreign root")
                orders.append(
                    OwnOrderView(
                        asset_id=asset_id,
                        order_id=observation.order_id,
                        root_order_id=observation.root_order_id,
                        order_type=observation.order_type,
                        price=cls._decimal(record["price"]),
                        quantity=int(observation.quantity),
                        arrival_tick=observation.time,
                        valid_until=observation.valid_until,
                        awaiting_arrival=observation.awaiting_arrival,
                    )
                )
            for command in market.event_queue.own_pending_commands(
                agent_id=agent_id, current_time=tick
            ):
                new_price = getattr(command, "new_price", None)
                pending_commands.append(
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
                    )
                )
        if tick == 0:
            reports = previous_session_reports
            if reports is not None and (reports.agent_id, reports.day) != (agent_id, day - 1):
                raise RuntimeError("Carried reports belong to another participant or session")
        else:
            reports = cls.completed_reports(markets, agent_id=agent_id, day=day, tick=tick - 1)
        return ParticipantView(
            agent_id=agent_id,
            day=day,
            tick=tick,
            base_currency=str(agent.base_currency),
            positions=tuple(positions),
            cash_balances=tuple(
                CashBalanceView(str(currency), cls._decimal(amount))
                for currency, amount in sorted(agent.cash.items())
            ),
            open_orders=tuple(orders),
            pending_commands=tuple(pending_commands),
            reports=reports,
        )

    @classmethod
    def completed_reports(
        cls, markets, *, agent_id: int, day: int, tick: int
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
            arrivals.extend(cls._arrivals(market, agent_id=agent_id, day=day, tick=tick))
            executions.extend(cls._executions(market, agent_id=agent_id, day=day, tick=tick))
            acknowledgements.extend(
                cls._acknowledgements(market, agent_id=agent_id, day=day, tick=tick)
            )
        return ParticipantReports(
            agent_id, day, tick, tuple(arrivals), tuple(executions), tuple(acknowledgements)
        )

    @classmethod
    def _arrivals(
        cls, market, *, agent_id: int, day: int, tick: int
    ) -> tuple[OrderArrivalView, ...]:
        results = []
        for arrival_tick, event_seq, order_id in reversed(market._order_arrivals):
            if arrival_tick < tick:
                break
            if arrival_tick != tick:
                continue
            record = market._submitted_order_records[order_id]
            if record["agent_id"] != agent_id:
                continue
            results.append(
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
        return tuple(reversed(results))

    @classmethod
    def _executions(
        cls, market, *, agent_id: int, day: int, tick: int
    ) -> tuple[OwnExecutionView, ...]:
        # Walk only the requested tick's audit tail, not the entire session tape.
        results = []
        for row in reversed(market._executions):
            if (row["day"], row["time_tick"]) < (day, tick):
                break
            if (row["day"], row["time_tick"]) != (day, tick):
                continue
            for side, prefix in ((1, "buy"), (-1, "sell")):
                if row[f"{prefix}_agent_id"] != agent_id:
                    continue
                order_id = row[f"{prefix}_order_id"]
                record = market._submitted_order_records.get(order_id)
                if record is None:
                    record = market._order_remainders[order_id]
                results.append(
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
        return tuple(sorted(results, key=lambda report: (report.event_seq, -report.order_type)))

    @staticmethod
    def _acknowledgements(
        market, *, agent_id: int, day: int, tick: int
    ) -> tuple[CommandAcknowledgement, ...]:
        results = []
        for result in reversed(market._exchange_command_results):
            command = result.command
            if (command.day, command.time) < (day, tick):
                break
            if (command.day, command.time, command.agent_id) != (day, tick, agent_id):
                continue
            results.append(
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
        return tuple(reversed(results))
