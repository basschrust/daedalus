"""Detached lifecycle inputs used outside the decision gateway.

Only the coordinator publishes these records. They carry instrument metadata,
marks and completed history, never a market, participant, order book or callback.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping

    from marketsim.agent.agent import Agent
    from marketsim.market.instruments.security import Security


@dataclass(frozen=True, slots=True, kw_only=True)
class InstrumentLifecycleView:
    asset_id: int
    instrument_class: str
    name: str | None
    short_name: str
    symbol: str | None
    currency: str
    is_tradable: bool
    status: str
    last_traded_price: Decimal
    multiplier: float
    margin_rate: float
    expiration: int | None
    strike: float | None
    option_side: str | None
    option_type: str | None
    simulation_dates: tuple[date, ...]
    underlying: InstrumentLifecycleView | None = None
    completed_daily_closes: tuple[float, ...] = ()
    _history: bytes | None = None
    _completed_bars: bytes | None = None

    @property
    def historical_ohlcv(self) -> pd.DataFrame | None:
        # A caller receives a private copy, never the venue's mutable frame.
        return None if self._history is None else pickle.loads(self._history)

    @property
    def traded_prices_df(self) -> pd.DataFrame | None:
        return None if self._completed_bars is None else pickle.loads(self._completed_bars)

    @staticmethod
    def _frame_bytes(*, frame: pd.DataFrame | None) -> bytes | None:
        return None if frame is None else pickle.dumps(frame, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def capture(
        cls,
        *,
        markets: Mapping[int, Security],
        previous: Mapping[int, InstrumentLifecycleView] | None = None,
        session_boundary: bool = False,
        completed: bool = False,
    ) -> dict[int, InstrumentLifecycleView]:
        """One record per venue, reused across participants; re-mark each tick."""
        previous = previous or {}
        result: dict[int, InstrumentLifecycleView] = {}

        def visit(*, asset_id: int) -> InstrumentLifecycleView:
            if asset_id in result:
                return result[asset_id]
            market = markets[asset_id]
            underlying = getattr(market, "underlying", None)
            underlying_view = None if underlying is None else visit(asset_id=underlying.asset_id)
            old = previous.get(asset_id)
            if old is None or session_boundary:
                old = cls(
                    asset_id=int(asset_id),
                    instrument_class=str(market.instrument_class),
                    name=None if market.name is None else str(market.name),
                    short_name=str(market.short_name),
                    symbol=None if getattr(market, "symbol", None) is None else str(market.symbol),
                    currency=str(market.currency),
                    is_tradable=bool(market.is_tradable),
                    status=str(market.status),
                    last_traded_price=Decimal(str(market.last_traded_price)),
                    multiplier=float(getattr(market, "multiplier", 1)),
                    margin_rate=float(getattr(market, "margin_rate", 0)),
                    expiration=(
                        int(market.expiration)
                        if getattr(market, "expiration", None) is not None
                        else None
                    ),
                    strike=(
                        float(market.strike)
                        if getattr(market, "strike", None) is not None
                        else None
                    ),
                    option_side=getattr(market, "option_side", None),
                    option_type=getattr(market, "option_type", None),
                    simulation_dates=tuple(market.simulation_dates or ()),
                    completed_daily_closes=tuple(
                        float(close) for close in getattr(market, "completed_daily_closes", ())
                    ),
                    _history=cls._frame_bytes(frame=getattr(market, "historical_ohlcv", None)),
                )
            view = replace(
                old,
                status=str(market.status),
                last_traded_price=Decimal(str(market.last_traded_price)),
                underlying=underlying_view,
                completed_daily_closes=(
                    tuple(float(close) for close in getattr(market, "completed_daily_closes", ()))
                    if completed
                    else old.completed_daily_closes
                ),
                _completed_bars=(
                    cls._frame_bytes(frame=getattr(market, "traded_prices_df", None))
                    if completed
                    else old._completed_bars
                ),
            )
            result[asset_id] = view
            return view

        for identity in markets:
            visit(asset_id=identity)
        return result


@dataclass(frozen=True, slots=True, kw_only=True)
class RegisteredParticipant:
    """Exchange membership; no account or strategy capability."""

    agent_id: int
    group: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class MarketClosingMetrics:
    """Only venue-wide clearing results, never individual accounts or positions."""

    asset_id: int
    day: int
    participant_ids: tuple[int, ...]
    long_contracts: int
    short_contracts: int
    maker_groups: frozenset[str | None]
    executed_volume: int
    inventory_limit: int
    daily_volume_limit: int
    blocked_quote_calls: int

    @classmethod
    def capture(
        cls,
        *,
        asset_id: int,
        day: int,
        instrument_class: str,
        participants: Mapping[int, Agent],
    ) -> MarketClosingMetrics:
        long_contracts = short_contracts = 0
        executed = inventory = daily_limit = blocked = 0
        maker_groups: set[str | None] = set()
        for agent in participants.values():
            if instrument_class in ("future", "option"):
                positions = (
                    agent.futures_position if instrument_class == "future" else agent.position
                )
                quantity = int(positions.get(asset_id, 0))
                long_contracts += max(quantity, 0)
                short_contracts += max(-quantity, 0)
            limits = getattr(agent, "q_max_by_asset", {})
            if asset_id in limits:
                maker_groups.add(agent.group)
                inventory += int(limits[asset_id])
                executed += int(agent.daily_executed_volume_by_asset.get(asset_id, 0))
                daily_limit += int(agent.daily_volume_limit_by_asset.get(asset_id, 0))
                blocked += int(agent.blocked_quote_calls_by_asset.get(asset_id, 0))
        return cls(
            asset_id=asset_id,
            day=day,
            participant_ids=tuple(participants),
            long_contracts=long_contracts,
            short_contracts=short_contracts,
            maker_groups=frozenset(maker_groups),
            executed_volume=executed,
            inventory_limit=inventory,
            daily_volume_limit=daily_limit,
            blocked_quote_calls=blocked,
        )
