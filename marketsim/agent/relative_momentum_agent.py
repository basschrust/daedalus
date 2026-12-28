"""Long-only, cash-funded relative momentum portfolio agent.

Signals use only completed daily bars. The strategy is exchange independent;
this first execution adapter supports cash equities in the agent's base currency.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from marketsim.agent.agent import Agent
from marketsim.agent.strategies.relative_momentum import (
    MomentumSettings,
    equal_weight_targets,
    rank_momentum,
)
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.market_data.observation_requirements import (
    ObservationChannel,
    ObservationRequest,
)
from marketsim.market.price import Price

if TYPE_CHECKING:
    from collections.abc import Mapping

    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.market_data.market_view import MarketView
    from marketsim.market.market_data.participant_view import ParticipantView


class RelativeMomentumAgent(Agent):
    decision_workload_hint: int = 3

    decision_configuration_fields = Agent.decision_configuration_fields + (
        "rebalance_offset",
        "rebalance_sessions",
        "settings",
    )
    decision_state_fields = Agent.decision_state_fields + ("_last_rebalance_day",)

    def information_requirements(self) -> tuple[ObservationRequest, ...]:
        return (ObservationRequest(ObservationChannel.DAILY_HISTORY),)

    def __init__(
        self,
        *,
        markets,
        repository,
        configuration=None,
        group="RELATIVE_MOMENTUM",
        output_dir: Path | str = "tmp",
        fx_rate_provider=None,
    ):
        config = {
            "lookback_sessions": 252,
            "turnover_sessions": 30,
            "min_median_turnover": 250_000.0,
            "portfolio_size": 10,
            "rebalance_sessions": 20,
            "rebalance_offset": 0,
            "aggression": 0.003,
            "order_validity_ticks": 3,
            **(configuration or {}),
        }
        super().__init__(
            markets=markets,
            repository=repository,
            configuration=config,
            group=group,
            output_dir=output_dir,
            fx_rate_provider=fx_rate_provider,
        )
        lookback = int(config["lookback_sessions"])
        portfolio_size = int(config["portfolio_size"])
        # Distinct but persistent selection horizons and portfolio breadth.
        # Shorter horizons stay within the available historical calibration.
        if group.lower() == "relative_momentum":
            horizons = (0.50, 0.65, 0.85, 1.00)
            breadths = (0.80, 1.00, 1.20, 1.00)
            profile = self.agent_id % len(horizons)
            lookback = max(1, round(lookback * horizons[profile]))
            portfolio_size = max(1, round(portfolio_size * breadths[profile]))
        self.settings = MomentumSettings(
            lookback_sessions=lookback,
            turnover_sessions=int(config["turnover_sessions"]),
            min_median_turnover=float(config["min_median_turnover"]),
            portfolio_size=portfolio_size,
        )
        self.rebalance_sessions = int(config["rebalance_sessions"])
        if self.rebalance_sessions < 1:
            raise ValueError("rebalance_sessions must be positive")
        # dispersing offset across all agents in the group:
        self.rebalance_offset = (
            int(config["rebalance_offset"]) + self.agent_id
        ) % self.rebalance_sessions
        if not 0 <= self.rebalance_offset < self.rebalance_sessions:
            raise ValueError("rebalance_offset must be between 0 and rebalance_sessions - 1")
        self._simulated_bars: dict[int, list[dict]] = {}
        self._last_rebalance_day: int | None = None

    def get_id(self) -> int:
        return self.agent_id

    def get_pos_value(self) -> float:
        return float(
            sum(
                self.position.get(asset_id, 0) * float(market.last_traded_price)
                for asset_id, market in self.markets.items()
                if market.instrument_class == "stock"
            )
        )

    def _histories(
        self, *, asset_ids=None
    ) -> tuple[dict[str, pd.DataFrame], dict[str, object], date]:
        histories = {}
        symbols = {}
        as_of = None
        for asset_id, market in self.markets.items():
            if asset_ids is not None and asset_id not in asset_ids:
                continue
            if market.instrument_class != "stock" or not market.is_tradable:
                continue
            if market.currency != self.base_currency:
                continue  # Cross-currency portfolio sizing needs an FX-aware adapter.
            symbol = getattr(market, "symbol", None)
            if not symbol or symbol in symbols:
                continue
            raw = market.historical_ohlcv
            if raw is None or raw.empty:
                continue
            history = raw.copy()
            if "date" not in history.columns:
                history = history.reset_index().rename(
                    columns={history.index.name or "index": "date"}
                )
            if "date" not in history.columns:
                raise ValueError(f"{symbol}: history has no date")
            history["date"] = pd.to_datetime(history["date"])
            sim_dates = market.simulation_dates
            if not sim_dates:
                continue
            first = sim_dates[0]
            history = history.loc[history["date"].dt.date < first]
            extra = self._simulated_bars.get(asset_id, [])
            if extra:
                history = pd.concat([history, pd.DataFrame(extra)], ignore_index=True)
            histories[symbol] = history
            symbols[symbol] = market
            cutoff = sim_dates[self.current_day] - timedelta(days=1)
            if as_of is None:
                as_of = cutoff
        return histories, symbols, as_of or date.min

    def rebalance_due(self, *, day: int, tick: int) -> bool:
        return (
            tick == 0
            and (day - self.rebalance_offset) % self.rebalance_sessions == 0
            and self._last_rebalance_day != day
        )

    def take_action(
        self,
        *,
        market_views: Mapping[int, MarketView],
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        if (participant_view.agent_id, participant_view.day, participant_view.tick) != (
            self.agent_id,
            gateway.day,
            gateway.tick,
        ) or gateway.agent_id != self.agent_id:
            raise RuntimeError("Relative momentum observations belong to another actor or tick")
        if not self.rebalance_due(day=gateway.day, tick=gateway.tick):
            return
        inputs = participant_view.relative_momentum_history
        if inputs is None:
            raise RuntimeError("Missing relative momentum rebalance observations")
        self._last_rebalance_day = gateway.day
        # Frames are local working copies of immutable historical observations.
        histories = {
            history.symbol: pd.DataFrame.from_records(
                [(bar.date, bar.close, bar.volume) for bar in history.bars],
                columns=["date", "close", "volume"],
            )
            for history in inputs.histories
        }
        symbols = {history.symbol: market_views[history.asset_id] for history in inputs.histories}
        self._rebalance(
            histories=histories,
            symbols=symbols,
            as_of=date.fromisoformat(inputs.as_of),
            positions={p.asset_id: p.quantity for p in participant_view.positions},
            cash=participant_view.cash_for(self.base_currency),
            current_time=gateway.tick,
            day=gateway.day,
            gateway=gateway,
        )

    def _rebalance(
        self, *, histories, symbols, as_of, positions, cash, current_time, day, gateway=None
    ) -> None:
        if not histories:
            return
        ranking = rank_momentum(histories, as_of=as_of, settings=self.settings)
        weights = equal_weight_targets(ranking)
        if not weights:
            return  # No qualified instruments: do not liquidate on missing data.

        # Reserve cash conservatively. Sell orders are submitted first, but their
        # proceeds are NOT counted until actually matched.
        cash = max(Decimal(0), cash)
        equity = cash + sum(
            Decimal(positions.get(m.asset_id, 0)) * Decimal(str(m.last_traded_price))
            for m in symbols.values()
        )
        intents = []
        for symbol, market in symbols.items():
            price = Decimal(str(market.last_traded_price))
            if price <= 0:
                continue
            target = int(equity * Decimal(str(weights.get(symbol, 0))) / price)
            delta = target - positions.get(market.asset_id, 0)
            if delta:
                intents.append((market, delta, symbol))
        intents.sort(key=lambda item: item[1])
        for market, delta, symbol in intents:
            side = BUY if delta > 0 else SELL
            if gateway is not None:
                opposing = market.best_ask if side == BUY else market.best_bid
            else:
                opposing = (
                    market.order_book.get_best_ask()
                    if side == BUY
                    else market.order_book.get_best_bid()
                )
            last_price = float(market.last_traded_price)
            if not math.isfinite(last_price) or last_price <= 0:
                self.logger.warning(
                    f"Relative momentum: invalid last price for {symbol}: {last_price}"
                )
                continue
            reference = float(opposing) if opposing is not None else last_price
            # An empty order book can return +inf or -inf.
            if not math.isfinite(reference) or reference <= 0:
                reference = last_price
            aggression = float(self.configuration["aggression"])

            limit_value = reference * (1 + aggression if side == BUY else 1 - aggression)
            if not math.isfinite(limit_value) or limit_value <= 0:
                self.logger.warning(
                    f"Relative momentum: invalid order limit for {symbol}: "
                    f"reference={reference}, aggression={aggression}"
                )
                continue
            limit = Price(max(0.01, limit_value))

            if side == BUY:
                quantity = min(delta, int(cash / Decimal(str(limit))))
                cash -= Decimal(quantity) * Decimal(str(limit))
            else:
                quantity = min(-delta, max(0, positions.get(market.asset_id, 0)))
            if quantity <= 0:
                continue
            if gateway is not None:
                gateway.cancel_all(
                    asset_id=market.asset_id,
                    request_id="withdraw-old-quotes",
                    resting_before_tick=current_time,
                )
                gateway.submit_order(
                    asset_id=market.asset_id,
                    order_id=self.next_order_id(),
                    price=limit,
                    quantity=int(quantity),
                    order_type=side,
                    valid_until=current_time + int(self.configuration["order_validity_ticks"]),
                )
                continue
            market.withdraw_all(agent_id=self.agent_id)
            market.add_orders(
                [
                    Order(
                        order_id=self.next_order_id(),
                        price=limit,
                        quantity=quantity,
                        agent_id=self.agent_id,
                        day=day,
                        time=current_time,
                        order_type=side,
                        asset_id=market.asset_id,
                        valid_until=current_time + int(self.configuration["order_validity_ticks"]),
                    )
                ]
            )

    def capture_eod_history(self) -> None:
        # All market histories are complete before the portfolio valuation phase.
        for asset_id, market in self.markets.items():
            if market.instrument_class != "stock" or not market.simulation_dates:
                continue
            df = getattr(market, "traded_prices_df", None)
            if df is None or df.empty:
                continue
            day = self.current_day
            if day >= len(market.simulation_dates):
                continue
            row = {
                "date": market.simulation_dates[day],
                "open": float(df.iloc[0]["open"]),
                "high": float(df["high"].max()),
                "low": float(df["low"].min()),
                "close": float(df.loc[df["time_tick"].idxmax(), "close"]),
                "volume": float(df["volume"].sum()),
            }
            bars = self._simulated_bars.setdefault(asset_id, [])
            if not bars or bars[-1]["date"] != row["date"]:
                bars.append(row)

    def __str__(self):
        return f"RelativeMomentum_{self.agent_id}"
