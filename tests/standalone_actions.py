"""Test-only adapters for pre-gateway mock-market regression fixtures.

These are deliberately not imported by application code. They preserve the old
fixture contract for parity and focused mathematical regression tests; integration
and causality tests must use Agent.take_action through the real gateway.
"""

import math
from types import SimpleNamespace
from unittest.mock import Mock

from marketsim.agent import hbl_agent
from marketsim.agent.arbitrageur import IndexFuturesArbitrageAgent
from marketsim.agent.hbl_agent import HBLAgent
from marketsim.agent.helpers.option_liquidity import option_otm_distance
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
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.utils.tick_phases import TickContext


class StandaloneActions:
    """Only for test doubles that intentionally do not model an exchange."""

    @staticmethod
    def coordinator_agents(*, markets: dict, actors: dict) -> dict:
        """Register fixture-only resting counterparties with the coordinator.

        Their mocked portfolios still receive real settlement calls. They take
        no decision action and cannot introduce additional orders.
        """
        result = dict(actors)
        for market in markets.values():
            for identity, member in market.agents.items():
                if identity in result:
                    continue
                peer = SimpleNamespace(
                    agent_id=identity,
                    group=member.group,
                    portfolio=Mock(agent_id=identity),
                    on_execution=Mock(),
                )
                peer.position = {}
                peer.futures_position = {}
                peer.futures_value = {}
                peer.cash = {}
                peer.base_currency = "PLN"
                peer.information_requirements = Mock(return_value=())
                peer.take_action = Mock()
                peer.record_valuation = Mock()
                result[identity] = peer
        return result

    @classmethod
    def run(cls, agent, current_time: int):
        for agent_type, adapter in (
            (IndexFuturesArbitrageAgent, cls.arbitrageur),
            (HBLAgent, cls.hbl_agent),
            (MMZOHAgent, cls.market_maker_zoh),
            (MomentumAgent, cls.momentum),
            (NoiseAgent, cls.noise_agent),
            (OptionMMZOHAgent, cls.option_market_maker_zoh),
            (PassiveAgent, cls.passive_agent),
            (RegimeTraderAgent, cls.regime_trader),
            (RelativeMomentumAgent, cls.relative_momentum_agent),
            (SpoofingAgent, cls.spoofing),
            (WashTradingAgent, cls.washtrading),
            (ZIAgentNotInformed, cls.zi_not_informed),
        ):
            if isinstance(agent, agent_type):
                return adapter(agent, current_time)
        raise TypeError("StandaloneActions requires an explicit concrete test agent")

    @classmethod
    def at(cls, agent, *, day: int, tick: int):
        with logical_tick(day=day, tick=tick):
            return cls.run(agent, tick)

    @staticmethod
    def arbitrageur(self, current_time: int) -> None:
        """Standalone compatibility; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed arbitrage decisions must use MarketGateway")
        self._reset_submission_day(self.current_day)
        self._rebalance_all_stock_hedges(current_time=current_time)
        for asset_id, future in self.markets.items():
            if future.instrument_class != "future" or future.status != "active":
                continue
            if self._on_cooldown(asset_id, current_time):
                continue
            if hasattr(future, "calculate_theoretical_value"):
                fair_value = float(future.calculate_theoretical_value())
            else:
                fair_value = float(future.underlying.calculate_value())
            if not math.isfinite(fair_value) or fair_value <= 0:
                continue
            instruction = self._future_order(
                asset_id=asset_id,
                fair_value=fair_value,
                best_bid=future.order_book.get_best_bid(),
                best_ask=future.order_book.get_best_ask(),
                position=int(self.futures_position.get(asset_id, 0)),
            )
            if instruction is None:
                continue
            side, quantity, price = instruction
            future.withdraw_all(agent_id=self.agent_id)
            if price <= 0:
                continue
            future.add_orders(
                [
                    Order(
                        order_id=self.next_order_id(),
                        price=price,
                        quantity=quantity,
                        agent_id=self.agent_id,
                        day=self.current_day,
                        time=current_time,
                        order_type=side,
                        asset_id=asset_id,
                        valid_until=current_time + self.validity_period,
                    )
                ]
            )
            self._record_submission(asset_id, quantity, current_time)

    @staticmethod
    def hbl_agent(self, current_time: int, seed: int = 0) -> None:
        """Standalone compatibility only; no legacy dispatch during managed ticks."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed HBL decisions must use MarketGateway")
        for asset_id, market in self.markets.items():
            if market.status != "active" or not market.is_tradable:
                continue
            side = hbl_agent.choice(self, [BUY, SELL], purpose="order_side", asset_id=asset_id)
            optimum = None
            if (
                len(market.matched_orders) >= 2 * self.L
                and market.order_book.buy_unmatched.peek_order() is not None
                and market.order_book.sell_unmatched.peek_order() is not None
            ):
                optimum = self.determine_optimal_price(
                    side=side, current_time=current_time, asset_id=asset_id
                )
            quote = self._quote(
                side=side,
                asset_id=asset_id,
                estimate=market.last_traded_price,
                position=self.position[asset_id],
                optimum=optimum,
            )
            if quote is not None:
                price, quantity = quote
                market.add_orders(
                    [
                        Order(
                            order_id=self.next_order_id(),
                            price=price,
                            quantity=quantity,
                            agent_id=self.agent_id,
                            day=self.current_day,
                            time=current_time,
                            order_type=side,
                            asset_id=asset_id,
                        )
                    ]
                )

    @staticmethod
    def market_maker_zoh(self, current_time: int) -> None:
        """Standalone compatibility adapter; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed MMZOHAgent decisions must use MarketGateway")
        for asset_id, market in self.markets.items():
            if not getattr(market, "is_tradable", True):
                continue
            if self.volume_by_asset.get(asset_id, 0) <= 0:
                continue
            orders = []
            if self.should_rebalance(current_time):
                market.withdraw_all(agent_id=self.agent_id)
                estimate = market.last_traded_price
                amplitude = 0.0
                if market.instrument_class == "stock":
                    amplitude = self.get_recent_amplitude(market)
                elif market.instrument_class == "future":
                    underlying = market.underlying
                    estimate = (
                        market.calculate_theoretical_value()
                        if underlying.instrument_class == "index"
                        else Price(underlying.last_traded_price)
                    )
                schedule = None
                if getattr(market, "price_rule_set", None) is not None:
                    dates = getattr(market, "simulation_dates", None)
                    as_of = (
                        dates[self.current_day] if dates and self.current_day < len(dates) else None
                    )
                    schedule = market.load_price_rule_schedule(as_of=as_of)
                for side, price, quantity in self._quote_ladder(
                    asset_id=asset_id,
                    instrument_class=market.instrument_class,
                    estimate=estimate,
                    best_bid=market.order_book.get_best_bid(),
                    best_ask=market.order_book.get_best_ask(),
                    amplitude=amplitude,
                    schedule=schedule,
                ):
                    orders.append(
                        Order(
                            order_id=self.next_order_id(),
                            price=price,
                            quantity=quantity,
                            agent_id=self.agent_id,
                            day=self.current_day,
                            time=current_time,
                            order_type=side,
                            asset_id=asset_id,
                        )
                    )
            market.add_orders(orders)

    @staticmethod
    def momentum(self, current_time: int) -> None:
        """Standalone compatibility; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed MomentumAgent decisions must use MarketGateway")
        self._decide(
            current_time=current_time,
            day=self.current_day,
            markets=self.markets,
            positions=self.position,
        )

    @staticmethod
    def noise_agent(self, current_time: int) -> None:
        """Compatibility for standalone strategy fixtures, not managed simulation ticks."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed NoiseAgent decisions must use MarketGateway")
        NoiseAgent._decide(
            self,
            current_time=current_time,
            day=self.current_day,
            markets=self.markets,
            positions=getattr(self, "position", {}),
            futures_positions=getattr(self, "futures_position", {}),
        )

    @staticmethod
    def option_market_maker_zoh(self, current_time: int):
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

    @staticmethod
    def passive_agent(self, current_time: int) -> None:
        """Standalone compatibility; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed PassiveAgent decisions must use MarketGateway")
        return None

    @staticmethod
    def regime_trader(self, current_time: int) -> None:
        """Standalone compatibility; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed RegimeTraderAgent decisions must use MarketGateway")
        self._decide(
            current_time=current_time,
            day=self.current_day,
            markets=self.markets,
            positions=getattr(self, "position", {}),
        )

    @staticmethod
    def relative_momentum_agent(self, current_time: int) -> None:
        """Standalone compatibility; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed RelativeMomentumAgent decisions must use MarketGateway")
        if not self.rebalance_due(day=self.current_day, tick=current_time):
            return
        self._last_rebalance_day = self.current_day
        histories, symbols, as_of = self._histories()
        self._rebalance(
            histories=histories,
            symbols=symbols,
            as_of=as_of,
            positions=self.position,
            cash=self.get_cash_balance(currency=self.base_currency),
            current_time=current_time,
            day=self.current_day,
        )

    @staticmethod
    def spoofing(self, current_time: int) -> None:
        """Standalone compatibility; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed SpoofingAgent decisions must use MarketGateway")
        self._decide(
            current_time=current_time,
            day=self.current_day,
            markets=self.markets,
            positions=getattr(self, "position", {}),
        )

    @staticmethod
    def washtrading(self, current_time: int) -> None:
        """Standalone compatibility; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed WashTradingAgent decisions must use MarketGateway")
        self._decide(
            current_time=current_time,
            day=self.current_day,
            markets=self.markets,
            positions=getattr(self, "position", {}),
        )

    @staticmethod
    def zi_not_informed(self, current_time: int) -> None:
        """Standalone compatibility; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed ZIAgentNotInformed decisions must use MarketGateway")
        self._decide(
            current_time=current_time,
            day=self.current_day,
            markets=self.markets,
            positions=getattr(self, "position", {}),
        )
