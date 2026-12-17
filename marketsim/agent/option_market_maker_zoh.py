from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.mm_instrument_limits import InstrumentLimitMixin
from marketsim.agent.helpers.option_liquidity import option_otm_distance, otm_penalty
from marketsim.market import FXRateProvider, Price, Security
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.exchange_events import CancelAllOrders, OwnOrderObservation
from marketsim.market.fourheap.order import Order
from marketsim.market.historical_volume import historical_volume
from marketsim.market.valuation_libs.BlackScholes import BSCall, BSPut
from marketsim.utils.tick_phases import TickContext

if TYPE_CHECKING:
    from collections.abc import Mapping

    from database.connectors.duckdb_storage import Repository

    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.market_data.market_view import MarketView
    from marketsim.market.market_data.participant_view import (
        OptionMakerInputsView,
        OwnOrderView,
        ParticipantView,
        PositionView,
    )


@dataclass(frozen=True, slots=True)
class _UnderlyingRebalanceState:
    day: int
    tick: int
    last_rebalance_tick: int
    cumulative_volume: int
    due: bool


class OptionMMZOHAgent(InstrumentLimitMixin, Agent):
    """Quote individual option series and hedge aggregate risk per underlying."""

    requires_option_maker_inputs = True

    def __init__(
        self,
        *,
        markets: list[Security],
        repository: Repository,
        configuration: dict | None = None,
        group: str = "OptionsMMZOH",
        output_dir: Path | str = "tmp",
        fx_rate_provider: FXRateProvider | None = None,
    ) -> None:
        default_configuration = {
            "xi": 0.1,
            "K": 3,
            "omega": 0.1,
            "rebalance_period": 5,
            "volume": 7,
            "q_max": 3000,
            "rebalance_by": "time",
            "rebalance_volume": 70,
            "option_otm_threshold": 0.75,
            "option_otm_spread_strength": 0.0,
            "option_otm_size_strength": 0.0,
        }
        final_configuration = default_configuration | (
            configuration if configuration is not None else {}
        )
        super().__init__(
            markets=markets,
            repository=repository,
            configuration=final_configuration,
            group=group,
            output_dir=output_dir,
            fx_rate_provider=fx_rate_provider,
        )

        self.option_markets = {
            market.asset_id: market for market in markets if market.instrument_class == "option"
        }

        self.underlying_markets = {
            market.underlying.asset_id: market.underlying
            for m_id, market in self.option_markets.items()
        }

        self.derivatives_map = {
            m_id: market.underlying.asset_id for m_id, market in self.option_markets.items()
        }
        self.hedge_futures = {
            market.asset_id: market
            for market in markets
            if market.instrument_class == "future"
            and market.underlying.asset_id in self.underlying_markets
        }
        self.markets = self.option_markets | self.underlying_markets | self.hedge_futures
        self.greeks = defaultdict(dict)  # per option, per unit,
        self.greeks_agg = defaultdict(dict)  # per underlying, per position

        self.position = {m_id: 0 for m_id in self.markets}

        #  TODO: Market Making parameters - per each market:
        self.xi = Decimal(final_configuration["xi"])  # step of the order ladder
        self.K = final_configuration["K"]  # number of orders in the ladder
        self.omega = Decimal(
            final_configuration["omega"]
        )  # bid ask spread between two closest MM quotations
        self.rebalance_period = final_configuration["rebalance_period"]
        self.rebalance_by = final_configuration["rebalance_by"]  # time or volume
        self.rebalance_volume = final_configuration["rebalance_volume"]
        # Quote refresh is coordinated per underlying, not per series or agent.
        self._rebalance_by_underlying: dict[int, _UnderlyingRebalanceState] = {}
        self.net_delta_by_underlying: dict[int, float] = {}

        self.volume = final_configuration["volume"]

        self.initialize_instrument_limits(self.option_markets, final_configuration)

        self.volume_by_asset = {}
        for asset_id, market in self.option_markets.items():
            daily = historical_volume(market)
            if daily is None or daily <= 0:
                quantity = int(final_configuration["volume"])
            else:
                fraction = float(final_configuration.get("volume_fraction", 0.10))
                if not 0 < fraction <= 1:
                    raise ValueError("Invalid option MM volume_fraction")
                rebalances = math.ceil(40 / self.rebalance_period)
                quantity = max(
                    1,
                    round(daily * fraction / (rebalances * 2 * self.K)),
                )
            self.volume_by_asset[asset_id] = quantity

    def get_id(self) -> int:
        return self.agent_id

    def _underlying_should_rebalance(
        self, *, underlying_id: int, day: int, tick: int, previous_volume: int
    ) -> bool:
        """Advance one underlying's quote clock exactly once per logical tick."""
        states = getattr(self, "_rebalance_by_underlying", None)
        if states is None:  # Older checkpoints and standalone fixtures.
            states = self._rebalance_by_underlying = {}
        state = states.get(underlying_id)
        if state is not None and state.day == day:
            if tick < state.tick:
                raise ValueError("Option maker rebalance clock cannot go backwards")
            if tick == state.tick:
                return state.due
            last, volume = state.last_rebalance_tick, state.cumulative_volume
        else:
            last, volume = 0, 0
        if tick == 0:
            due = True
        elif self.rebalance_by == "time":
            due = tick % self.rebalance_period == 0
        elif self.rebalance_by == "volume":
            volume += previous_volume
            due = tick - last >= self.rebalance_period or volume >= self.rebalance_volume
        else:
            due = False
        if due:
            last, volume = tick, 0
        states[underlying_id] = _UnderlyingRebalanceState(day, tick, last, volume, due)
        return due

    def should_rebalance(self, *, current_time: int, market: Security) -> bool:
        """Standalone compatibility; all series of an underlying share one clock."""
        underlying_id = market.underlying.asset_id
        previous_volume = 0
        if current_time and self.rebalance_by == "volume":
            previous_volume = sum(
                int(getattr(option, "traded_prices", {}).get(current_time - 1, {}).get("volume", 0))
                for option in self.option_markets.values()
                if option.underlying.asset_id == underlying_id
                and getattr(option, "status", "active") == "active"
            )
        return self._underlying_should_rebalance(
            underlying_id=underlying_id,
            day=self.current_day,
            tick=current_time,
            previous_volume=previous_volume,
        )

    @staticmethod
    def _unit_greeks(
        *,
        spot: float,
        strike: Decimal,
        rate: float,
        volatility: float,
        expiration: int,
        day: int,
        option_side: str,
    ) -> dict:
        """Use the existing Greek convention (252 sessions), distinct from the mark."""
        if option_side not in ("CALL", "PUT"):
            raise ValueError(f"Unsupported option side: {option_side}")
        model = BSCall if option_side == "CALL" else BSPut
        return model(
            S=spot,
            K=strike,
            r=rate,
            volatility=volatility,
            Time=max(0, expiration - day) / 252,
            d=0.0,
        )

    def _quote_ladder(
        self,
        *,
        option_id: int,
        estimate: Decimal | float,
        best_bid: Decimal | float | None,
        best_ask: Decimal | float | None,
        spot: float,
        sigma: float,
        delta: float,
        distance: float,
        position: int | None = None,
    ) -> list[tuple[int, Price, int]]:
        """Series-specific quotes, shared by managed and standalone decisions."""
        estimate = Price(estimate)
        threshold = float(self.configuration["option_otm_threshold"])
        spread_penalty = otm_penalty(
            distance,
            threshold=threshold,
            strength=float(self.configuration["option_otm_spread_strength"]),
        )
        size_penalty = otm_penalty(
            distance,
            threshold=threshold,
            strength=float(self.configuration["option_otm_size_strength"]),
        )
        premium_risk = (
            0.08
            * abs(delta)
            * spot
            * sigma
            * math.sqrt(self.rebalance_period / (max(1, self.sim_time or 40) * 252))
        )
        width = Decimal(str(max(float(self.omega), 0.02 * float(estimate), premium_risk)))
        width *= Decimal(str(spread_penalty))
        st, bt = estimate + Decimal("0.5") * width, estimate - Decimal("0.5") * width
        if best_bid is not None and math.isfinite(float(best_bid)):
            st = max(st, Price(best_bid))
        if best_ask is not None and math.isfinite(float(best_ask)):
            bt = min(bt, Price(best_ask))
        desired = max(1, int(self.volume_by_asset[option_id] / size_penalty))
        available = max(
            0,
            self.daily_volume_limit_by_asset[option_id]
            - self.daily_executed_volume_by_asset[option_id],
        )
        levels = 1 if available < 4 * self.K else self.K
        if levels == 1:
            desired = max(desired, available // 2)
        if position is None:
            buy, sell = self.limited_quote_sizes(option_id, desired, levels)
        else:
            buy, sell = self.limited_quote_sizes(option_id, desired, levels, position=position)
        quotes = []
        # Preserve alternating bid/ask root-ID allocation and the existing cent grid.
        for k in range(levels):
            bid = Price(bt - (k + 1) * self.xi)
            if bid > 0 and buy > 0:
                quotes.append((BUY, bid, buy))
            if sell > 0:
                ask = Price(st + (k + 1) * self.xi)
                if ask > 0:
                    quotes.append((SELL, ask, sell))
        return quotes

    def take_action(self, current_time: int):
        """Standalone compatibility only; managed ticks must use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed OptionMMZOHAgent decisions must use MarketGateway")
        for option_id, market in self.option_markets.items():
            orders = []
            if self.should_rebalance(current_time=current_time, market=market):
                market.withdraw_all(agent_id=self.agent_id)
                active_otm = (
                    float(self.configuration["option_otm_spread_strength"]) > 0
                    or float(self.configuration["option_otm_size_strength"]) > 0
                )
                spot = float(market.underlying.last_traded_price)
                sigma = float(market.volatility)
                greeks = OptionMMZOHAgent._unit_greeks(
                    spot=spot,
                    strike=market.strike,
                    rate=market.r,
                    volatility=sigma,
                    expiration=market.expiration,
                    day=self.current_day,
                    option_side=market.option_side,
                )
                quotes = OptionMMZOHAgent._quote_ladder(
                    self,
                    option_id=option_id,
                    estimate=market.get_theoretical_price(),
                    best_bid=market.order_book.get_best_bid(),
                    best_ask=market.order_book.get_best_ask(),
                    spot=spot,
                    sigma=sigma,
                    delta=float(greeks["delta"]),
                    distance=option_otm_distance(market) if active_otm else 0.0,
                )
                for side, price, quantity in quotes:
                    orders.append(
                        Order(
                            order_id=self.next_order_id(),
                            price=price,
                            quantity=quantity,
                            agent_id=self.agent_id,
                            day=self.current_day,
                            time=current_time,
                            order_type=side,
                            asset_id=option_id,
                        )
                    )
            market.add_orders(orders)
        self.calculate_greeks()
        self.hedge(current_time=current_time)

    def decide_with_gateway(
        self,
        *,
        market_views: Mapping[int, MarketView],
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        """Refresh grouped ladders and reconcile aggregate hedges from frozen inputs."""
        inputs = participant_view.option_maker_inputs
        if inputs is None:
            raise RuntimeError("Missing option market-maker observations")
        if (participant_view.agent_id, participant_view.day, participant_view.tick) != (
            gateway.agent_id,
            gateway.day,
            gateway.tick,
        ) or gateway.agent_id != self.agent_id:
            raise RuntimeError("Option maker observations disagree with the decision clock/owner")
        positions = {p.asset_id: p for p in participant_view.positions}
        due = self._refresh_due_by_underlying(inputs, market_views, gateway)
        self._calculate_observed_greeks(
            market_views=market_views,
            inputs=inputs,
            positions=positions,
            day=gateway.day,
        )
        for series in inputs.series:
            asset_id = series.asset_id
            view = market_views[asset_id]
            underlying_id = view.instrument.underlying_asset_id
            if asset_id not in gateway.asset_ids or not due[underlying_id]:
                continue
            if view.theoretical_price is None:
                raise RuntimeError(f"Missing theoretical price for option {asset_id}")
            gateway.cancel_all(
                asset_id=asset_id,
                request_id="withdraw-old-quotes",
                resting_before_tick=gateway.tick,
            )
            quotes = self._quote_ladder(
                option_id=asset_id,
                estimate=view.theoretical_price,
                best_bid=view.best_bid,
                best_ask=view.best_ask,
                spot=float(market_views[underlying_id].last_traded_price),
                sigma=series.volatility,
                delta=float(self.greeks[asset_id]["delta"]),
                distance=series.otm_distance,
                position=positions[asset_id].quantity,
            )
            for side, price, quantity in quotes:
                gateway.submit_order(
                    asset_id=asset_id,
                    order_id=self.next_order_id(),
                    order_type=side,
                    quantity=quantity,
                    price=price,
                )
        # Always hedge actual settled inventory, not hypothetical quote fills.
        self._hedge_observed(
            market_views=market_views,
            inputs=inputs,
            positions=positions,
            participant_view=participant_view,
            gateway=gateway,
        )

    def _refresh_due_by_underlying(
        self,
        inputs: OptionMakerInputsView,
        market_views: Mapping[int, MarketView],
        gateway: MarketGateway,
    ) -> dict[int, bool]:
        grouped_volume = dict.fromkeys(inputs.underlying_ids, 0)
        # Sum completed option-series volume only, in native contract units.
        # The underlying or futures volume has different units and is excluded.
        if gateway.tick and self.rebalance_by == "volume":
            for series in inputs.series:
                if series.asset_id not in gateway.asset_ids:
                    continue
                view = market_views[series.asset_id]
                grouped_volume[view.instrument.underlying_asset_id] += next(
                    (
                        bar.volume
                        for bar in reversed(view.recent_bars)
                        if bar.tick == gateway.tick - 1
                    ),
                    0,
                )
        return {
            asset_id: self._underlying_should_rebalance(
                underlying_id=asset_id,
                day=gateway.day,
                tick=gateway.tick,
                previous_volume=volume,
            )
            for asset_id, volume in grouped_volume.items()
        }

    def _calculate_observed_greeks(
        self,
        *,
        market_views: Mapping[int, MarketView],
        inputs: OptionMakerInputsView,
        positions: Mapping[int, PositionView],
        day: int,
    ) -> None:
        """Aggregate native-contract Greeks times multipliers, by underlying."""
        self.greeks = defaultdict(dict)
        self.greeks_agg = defaultdict(
            dict,
            {
                asset_id: {
                    "delta": positions[asset_id].quantity,
                    "gamma": 0.0,
                    "theta": 0.0,
                    "vega": 0.0,
                    "rho": 0.0,
                }
                for asset_id in inputs.underlying_ids
            },
        )
        for series in inputs.series:
            view = market_views[series.asset_id]
            instrument = view.instrument
            underlying_id = instrument.underlying_asset_id
            multiplier = float(instrument.multiplier)
            if not math.isfinite(multiplier) or multiplier <= 0:
                raise ValueError(f"Invalid option multiplier: {series.asset_id}")
            greeks = self._unit_greeks(
                spot=float(market_views[underlying_id].last_traded_price),
                strike=instrument.strike,
                rate=series.rate,
                volatility=series.volatility,
                expiration=instrument.expiration_day,
                day=day,
                option_side=instrument.option_side,
            )
            self.greeks[series.asset_id] = greeks
            quantity = positions[series.asset_id].quantity
            for letter in self.greeks_agg[underlying_id]:
                self.greeks_agg[underlying_id][letter] += (
                    float(greeks[letter]) * quantity * multiplier
                )

    @staticmethod
    def _hedge_reconciliation(
        desired: int, pending: tuple[OwnOrderObservation, ...] | tuple[OwnOrderView, ...]
    ) -> tuple[bool, int]:
        """Return (cancel and wait, additional signed quantity)."""
        signed = sum(order.order_type * order.quantity for order in pending)
        gross = sum(order.quantity for order in pending)
        if pending and (
            desired == 0
            or (desired > 0) != (signed > 0)
            or gross != abs(signed)
            or abs(signed) > abs(desired)
        ):
            return True, 0
        return False, desired - signed

    def _cancel_observed_hedges(
        self, *, asset_id: int, pending: tuple[OwnOrderView, ...], gateway: MarketGateway
    ) -> bool:
        if not pending or asset_id not in gateway.asset_ids:
            return False
        gateway.submit(
            CancelAllOrders(
                agent_id=self.agent_id,
                asset_id=asset_id,
                day=gateway.day,
                time=gateway.tick,
                request_id="hedge-replace",
                reason="STRATEGY_REPLACED",
                root_order_ids=tuple(sorted({order.root_order_id for order in pending})),
            )
        )
        return True

    def _submit_observed_hedge(
        self,
        *,
        view: MarketView,
        desired: int,
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        if view.asset_id not in gateway.asset_ids:
            return
        pending = participant_view.orders_for(view.asset_id)
        cancel, adjustment = self._hedge_reconciliation(desired, pending)
        if cancel:
            self._cancel_observed_hedges(asset_id=view.asset_id, pending=pending, gateway=gateway)
            return  # Do not assume the cancellation wins the race with a fill.
        if adjustment:
            price = Price(view.last_traded_price)
            if price <= 0:
                raise ValueError(f"Invalid hedge reference price for {view.asset_id}")
            gateway.submit_order(
                asset_id=view.asset_id,
                order_id=self.next_order_id(),
                price=price,
                quantity=abs(adjustment),
                order_type=BUY if adjustment > 0 else SELL,
                valid_until=gateway.tick + 10,
            )

    def _hedge_observed(
        self,
        *,
        market_views: Mapping[int, MarketView],
        inputs: OptionMakerInputsView,
        positions: Mapping[int, PositionView],
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        """One delta reconciliation per underlying, including all hedge expiries."""
        matching = {asset_id: [] for asset_id in inputs.underlying_ids}
        for future_id in inputs.hedge_future_ids:
            future = market_views[future_id]
            matching[future.instrument.underlying_asset_id].append(future)
        self.net_delta_by_underlying = {}
        for asset_id in inputs.underlying_ids:
            underlying = market_views[asset_id]
            delta = float(self.greeks_agg[asset_id]["delta"])
            futures = matching[asset_id]
            # Include old and new series positions, whether or not currently selected.
            futures_delta = 0.0
            for future in futures:
                multiplier = float(future.instrument.multiplier)
                if not math.isfinite(multiplier) or multiplier <= 0:
                    raise ValueError(f"Invalid hedge futures multiplier: {future.asset_id}")
                pos = positions.get(future.asset_id)
                futures_delta += (pos.futures_quantity if pos is not None else 0) * multiplier
            net_delta = delta + futures_delta
            self.net_delta_by_underlying[asset_id] = net_delta
            direct_stock_hedge = underlying.instrument.is_tradable
            active = [
                future
                for future in futures
                if future.asset_id in gateway.asset_ids
                and future.instrument.expiration_day > gateway.day
            ]
            selected = (
                None
                if direct_stock_hedge
                else min(
                    active,
                    key=lambda future: (future.instrument.expiration_day, future.asset_id),
                    default=None,
                )
            )
            waiting_for_roll = False
            for future in futures:
                if selected is not None and future.asset_id == selected.asset_id:
                    continue
                if self._cancel_observed_hedges(
                    asset_id=future.asset_id,
                    pending=participant_view.orders_for(future.asset_id),
                    gateway=gateway,
                ):
                    waiting_for_roll = True
            if waiting_for_roll:
                continue
            if direct_stock_hedge:
                self._submit_observed_hedge(
                    view=underlying,
                    desired=-int(net_delta),
                    participant_view=participant_view,
                    gateway=gateway,
                )
                continue
            if selected is None:
                if abs(net_delta) > 0.5:
                    self.logger.warning(
                        f"No active future for index {underlying.instrument.short_name}; "
                        f"unhedged option delta={net_delta:.2f}"
                    )
                continue
            desired = round(-net_delta / float(selected.instrument.multiplier))
            self._submit_observed_hedge(
                view=selected,
                desired=desired,
                participant_view=participant_view,
                gateway=gateway,
            )

    def get_pos_value(self) -> float:
        raise
        return 0

    def __str__(self):
        return f"Opt_MM_ZOH{self.agent_id}"

    ### the Derivative agent typical methods:
    def calculate_greeks(self, *, as_of_day: int | None = None):
        """Legacy standalone observation path; managed decisions use frozen inputs."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed OptionMMZOHAgent Greeks must use ParticipantView")
        as_of_day = as_of_day if as_of_day is not None else self.current_day
        for asset_id, market in self.underlying_markets.items():
            self.greeks_agg[asset_id] = {
                "delta": self.position[asset_id],
                "gamma": 0,
                "theta": 0,
                "vega": 0,
                "rho": 0,
            }

        for option_id, option_market in self.option_markets.items():
            underlying_market = self.underlying_markets[self.derivatives_map[option_id]]
            underlying_id = underlying_market.asset_id
            self.greeks[option_id] = self._unit_greeks(
                spot=float(underlying_market.last_traded_price),
                strike=option_market.strike,
                rate=option_market.r,
                volatility=option_market.volatility,
                expiration=option_market.expiration,
                day=as_of_day,
                option_side=option_market.option_side,
            )

            # now add and aggregate for the underlying
            for greek_letter in self.greeks_agg[underlying_id]:
                self.greeks_agg[underlying_id][greek_letter] += (
                    self.greeks[option_id][greek_letter]
                    * self.position[option_id]
                    * option_market.multiplier
                )

        self.logger.info(f"Greeks: {self.greeks}")
        self.logger.info(f"Position: {self.position}")
        self.logger.info(f"Greeks aggregated: {self.greeks_agg}")

    def _pending_hedge_orders(
        self, market: Security, current_time: int
    ) -> tuple[OwnOrderObservation, ...]:
        """Observe own outstanding orders, never the exchange's mutable inbox."""
        return market.own_open_orders(agent_id=self.agent_id, current_time=current_time)

    def _cancel_pending_hedges(
        self,
        market: Security,
        current_time: int,
        *,
        pending: tuple[OwnOrderObservation, ...] | None = None,
    ) -> bool:
        """Request cancellation and wait for execution/settlement before replacing.

        Requests can lose the race with a fill or a not-yet-arrived order.
        The following decision re-observes live quantities and settled positions.
        Inactive/expired markets cannot execute further commands.
        """
        if market.status != "active" or not market.is_tradable:
            return False
        if pending is None:
            pending = self._pending_hedge_orders(market, current_time)
        if not pending:
            return False
        market.submit_command(
            CancelAllOrders(
                agent_id=self.agent_id,
                asset_id=market.asset_id,
                day=market.current_day,
                time=current_time,
                request_id="hedge-replace",
                root_order_ids=tuple(sorted({order.root_order_id for order in pending})),
                reason="STRATEGY_REPLACED",
            )
        )
        return True

    def _submit_hedge_adjustment(
        self, *, market: Security, desired: int, current_time: int
    ) -> None:
        """Reconcile target adjustment against open orders before quoting again."""
        pending = self._pending_hedge_orders(market, current_time)
        cancel, adjustment = self._hedge_reconciliation(desired, pending)
        if cancel:
            self._cancel_pending_hedges(market, current_time=current_time, pending=pending)
            # Do not assume success or submit an opposing hedge in this tick.
            return

        if adjustment == 0:
            return
        order = Order(
            order_id=self.next_order_id(),
            price=market.last_traded_price,
            quantity=abs(adjustment),
            agent_id=self.agent_id,
            day=market.current_day,
            time=current_time,
            order_type=BUY if adjustment > 0 else SELL,
            asset_id=market.asset_id,
            valid_until=current_time + 10,
        )
        self.logger.info(f"Submitting delta-hedge order: {order}")
        market.add_orders([order])

    def hedge(self, *, current_time: int) -> None:
        """Standalone hedge adapter; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed OptionMMZOHAgent hedges must use MarketGateway")
        for index_id, underlying in self.underlying_markets.items():
            delta = float(self.greeks_agg[index_id]["delta"])
            if underlying.is_tradable:
                # Stock units are indivisible; preserve the existing truncation.
                self._submit_hedge_adjustment(
                    market=underlying, desired=-int(delta), current_time=current_time
                )
                continue

            matching = [
                future
                for future in self.hedge_futures.values()
                if future.underlying.asset_id == index_id
            ]
            active = [
                future
                for future in matching
                if future.is_tradable
                and future.status == "active"
                and int(future.expiration) > self.current_day
            ]
            if not active:
                for future in matching:
                    if future.order_book is not None:
                        self._cancel_pending_hedges(future, current_time=current_time)
                if abs(delta) > 0.5:
                    self.logger.warning(
                        f"No active future for index {underlying.short_name}; "
                        f"unhedged option delta={delta:.2f}"
                    )
                continue

            # Prefer the earliest expiration; other futures positions still
            # contribute to the total delta exposure, including across rolls.
            selected = min(active, key=lambda f: (int(f.expiration), f.asset_id))
            waiting_for_roll = False
            for future in matching:
                if future.asset_id != selected.asset_id and future.order_book is not None:
                    if self._cancel_pending_hedges(future, current_time=current_time):
                        waiting_for_roll = True
            if waiting_for_roll:
                # Avoid simultaneously filling an old-series and new-series hedge.
                continue
            futures_delta = sum(
                self.futures_position.get(future.asset_id, 0) * float(future.multiplier)
                for future in matching
            )
            multiplier = float(selected.multiplier)
            if not math.isfinite(multiplier) or multiplier <= 0:
                raise ValueError(f"Invalid hedge futures multiplier: {selected.short_name}")
            desired = round((-delta - futures_delta) / multiplier)
            self._submit_hedge_adjustment(
                market=selected, desired=desired, current_time=current_time
            )

    def sod(self):
        self._rebalance_by_underlying = {}
        expired_options = [
            m_id for m_id, market in self.option_markets.items() if market.status == "expired"
        ]
        for option_id in expired_options:
            self.option_markets.pop(option_id)
        super().sod()
