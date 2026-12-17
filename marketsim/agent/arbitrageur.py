from __future__ import annotations

import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.index_arbitrage_portfolio import (
    FuturesHedgePortfolio,
    index_hedge_quantities,
)
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.utils.tick_phases import TickContext

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.instruments.security import Security
    from marketsim.market.market_data.market_view import MarketView
    from marketsim.market.market_data.participant_view import ParticipantView


class IndexFuturesArbitrageAgent(Agent):
    """Trade futures deviations from the same carry-adjusted fair value as makers.

    Orders stay in the exchange; no direct price modifications. The existing
    daily futures contract cap now limits repeated order replacements, which
    otherwise caused thousands of one-sided submissions on day zero.
    """

    requires_arbitrage_inputs = True

    def __init__(
        self,
        *,
        markets: list[Security],
        repository,
        configuration: dict | None = None,
        group: str = "ARBITRAGE",
        output_dir: Path | str = "tmp",
    ) -> None:
        defaults = {
            "entry_threshold": 0.003,
            "exit_threshold": 0.0005,
            "transaction_cost": 0.0002,
            "order_quantity": 2,
            "max_position": 20,
            "validity_period": 1,
            "min_time_between_orders": 1,
            "future_max_daily_contracts": 10,
        }
        cfg = defaults | (configuration or {})
        super().__init__(
            markets=markets,
            repository=repository,
            configuration=cfg,
            group=group,
            output_dir=output_dir,
        )
        self.entry_threshold = float(cfg["entry_threshold"])
        self.exit_threshold = float(cfg["exit_threshold"])
        self.transaction_cost = float(cfg["transaction_cost"])
        self.order_quantity = int(cfg["order_quantity"])
        self.max_position = int(cfg["max_position"])
        self.validity_period = int(cfg["validity_period"])
        self.min_time_between_orders = int(cfg["min_time_between_orders"])
        self.max_order_quantity = int(cfg.get("max_order_quantity", self.order_quantity))
        self.volume_aggression = float(cfg.get("volume_aggression", 0.0))
        self.future_max_daily_contracts = int(cfg["future_max_daily_contracts"])
        if self.max_order_quantity < self.order_quantity:
            raise ValueError("max_order_quantity must be >= order_quantity")
        if not math.isfinite(self.volume_aggression) or self.volume_aggression < 0:
            raise ValueError("volume_aggression must be finite and non-negative")
        if not (
            0 <= self.exit_threshold < self.entry_threshold
            and self.transaction_cost >= 0
            and self.order_quantity > 0
            and self.max_position > 0
            and self.validity_period > 0
            and self.min_time_between_orders > 0
            and self.future_max_daily_contracts > 0
        ):
            raise ValueError("Invalid arbitrage configuration")
        self.last_order_time: dict[int, int] = {}
        self.future_daily_submitted: dict[int, int] = {}
        self._submission_day: int | None = None

    def get_id(self) -> int:
        return self.agent_id

    def get_pos_value(self) -> float:
        return 0.0

    def _reset_submission_day(self, day: int) -> None:
        if self._submission_day != day:
            self.future_daily_submitted.clear()
            self.last_order_time.clear()
            self._submission_day = day

    def _on_cooldown(self, asset_id: int, tick: int) -> bool:
        previous = self.last_order_time.get(asset_id)
        return previous is not None and tick - previous < self.min_time_between_orders

    def _future_order(
        self,
        *,
        asset_id: int,
        fair_value: float,
        best_bid: Decimal | float | None,
        best_ask: Decimal | float | None,
        position: int,
    ) -> tuple[int, int, Price] | None:
        """Compute an instruction's side, size and limit without live market access."""
        if not math.isfinite(fair_value) or fair_value <= 0:
            return None
        bid = float(best_bid) if best_bid is not None else None
        ask = float(best_ask) if best_ask is not None else None
        if bid is not None and (not math.isfinite(bid) or bid <= 0):
            bid = None
        if ask is not None and (not math.isfinite(ask) or ask <= 0):
            ask = None

        sell_basis = (bid - fair_value) / fair_value if bid is not None else None
        buy_basis = (ask - fair_value) / fair_value if ask is not None else None
        entry = self.entry_threshold + self.transaction_cost
        exit_band = self.exit_threshold

        side = None
        quantity = 0
        limit_price = None
        is_closing = False
        if position > 0 and bid is not None:
            if sell_basis >= -exit_band:
                side = SELL
                quantity = min(self.order_quantity, position)
                limit_price = bid
                is_closing = True
        elif position < 0 and ask is not None:
            if buy_basis <= exit_band:
                side = BUY
                quantity = min(self.order_quantity, -position)
                limit_price = ask
                is_closing = True

        if side is None and sell_basis is not None:
            if sell_basis > entry and position > -self.max_position:
                side = SELL
                quantity = min(self.order_quantity, self.max_position + position)
                limit_price = bid
        if side is None and buy_basis is not None:
            if buy_basis < -entry and position < self.max_position:
                side = BUY
                quantity = min(self.order_quantity, self.max_position - position)
                limit_price = ask
        if side is None or quantity <= 0:
            return None

        basis = sell_basis if side == SELL else buy_basis
        excess_basis = max(0.0, abs(basis) - (self.entry_threshold + self.transaction_cost))
        scale = 1.0 + self.volume_aggression * (excess_basis / max(self.entry_threshold, 1e-9))
        desired_quantity = min(
            self.max_order_quantity,
            max(self.order_quantity, int(self.order_quantity * scale)),
        )
        capacity = self.max_position - position if side == BUY else self.max_position + position
        if is_closing:
            quantity = min(self.order_quantity, abs(position))
        else:
            quantity = min(desired_quantity, max(0, capacity))

        remaining = self.future_max_daily_contracts - self.future_daily_submitted.get(asset_id, 0)
        quantity = min(quantity, max(0, remaining))
        if quantity <= 0:
            return None

        return side, quantity, Price(limit_price)

    def _record_submission(self, asset_id: int, quantity: int, tick: int) -> None:
        self.future_daily_submitted[asset_id] = (
            self.future_daily_submitted.get(asset_id, 0) + quantity
        )
        self.last_order_time[asset_id] = tick

    def take_action(self, current_time: int) -> None:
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

    def decide_with_gateway(
        self,
        *,
        market_views: Mapping[int, MarketView],
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        inputs = participant_view.arbitrage_inputs
        if inputs is None:
            raise RuntimeError("Missing arbitrage replication inputs")
        self._reset_submission_day(gateway.day)
        positions = {p.asset_id: p.quantity for p in participant_view.positions}
        futures_positions = {p.asset_id: p.futures_quantity for p in participant_view.positions}

        # All stock requirements are derived from settled futures positions,
        # not speculative fills of instructions produced in this decision.
        targets = defaultdict(int)
        for future in inputs.futures:
            hedge = FuturesHedgePortfolio.quantities(
                contracts=futures_positions.get(future.asset_id, 0),
                multiplier=future.multiplier,
                coefficients=future.coefficients,
            )
            for asset_id, quantity in hedge.items():
                targets[asset_id] += quantity
        deltas = self._stock_hedge_deltas(targets, inputs.stock_ids, positions)
        max_stock_order = self._max_stock_order()
        stock_ids = frozenset(inputs.stock_ids)
        for asset_id, delta in deltas.items():
            if asset_id not in stock_ids or asset_id not in gateway.asset_ids:
                continue
            stock = market_views[asset_id]
            self._cancel_old(gateway, asset_id)
            instruction = self._stock_order(delta, stock.best_bid, stock.best_ask, max_stock_order)
            if instruction is not None:
                self._submit_instruction(gateway, asset_id, instruction)

        for future in inputs.futures:
            asset_id = future.asset_id
            if asset_id not in gateway.asset_ids or self._on_cooldown(asset_id, gateway.tick):
                continue
            view = market_views[asset_id]
            if view.theoretical_price is None:
                raise RuntimeError("Missing carry-adjusted futures fair value")
            instruction = self._future_order(
                asset_id=asset_id,
                fair_value=float(view.theoretical_price),
                best_bid=view.best_bid,
                best_ask=view.best_ask,
                position=futures_positions.get(asset_id, 0),
            )
            if instruction is None:
                continue
            self._cancel_old(gateway, asset_id)
            if instruction[2] <= 0:
                continue
            self._submit_instruction(gateway, asset_id, instruction)
            self._record_submission(asset_id, instruction[1], gateway.tick)

    @staticmethod
    def _cancel_old(gateway: MarketGateway, asset_id: int) -> None:
        gateway.cancel_all(
            asset_id=asset_id,
            request_id="withdraw-old-quotes",
            resting_before_tick=gateway.tick,
        )

    def _submit_instruction(
        self, gateway: MarketGateway, asset_id: int, instruction: tuple[int, int, Price]
    ) -> None:
        side, quantity, price = instruction
        gateway.submit_order(
            asset_id=asset_id,
            order_id=self.next_order_id(),
            order_type=side,
            quantity=quantity,
            price=price,
            valid_until=gateway.tick + self.validity_period,
        )

    def __str__(self):
        return f"IndexFuturesArbitrage_{self.agent_id}"

    def get_combined_stock_hedge_deltas(self) -> dict[int, int]:
        """Calculate net stock requirements across all futures."""
        targets = defaultdict(int)
        for future in self.markets.values():
            if future.instrument_class != "future":
                continue
            contracts = int(self.futures_position.get(future.asset_id, 0))
            hedge = index_hedge_quantities(future, contracts)
            for asset_id, quantity in hedge.items():
                targets[asset_id] += quantity

        return self._stock_hedge_deltas(
            targets,
            (a for a, m in self.markets.items() if m.instrument_class == "stock"),
            self.position,
        )

    @staticmethod
    def _stock_hedge_deltas(
        targets: Mapping[int, int], stock_ids: Iterable[int], positions: Mapping[int, int]
    ) -> dict[int, int]:
        # Include residual stocks so the basket is unwound even when the last
        # future expires or its settled position becomes zero.
        ids = set(targets)
        ids.update(asset_id for asset_id in stock_ids if positions.get(asset_id, 0) != 0)
        return {
            asset_id: targets.get(asset_id, 0) - int(positions.get(asset_id, 0)) for asset_id in ids
        }

    def _max_stock_order(self) -> int:
        limit = int(self.configuration.get("max_stock_order_quantity", 5000))
        if limit <= 0:
            raise ValueError("max_stock_order_quantity must be positive")
        return limit

    @staticmethod
    def _stock_order(
        delta: int,
        best_bid: Decimal | float | None,
        best_ask: Decimal | float | None,
        max_stock_order: int,
    ) -> tuple[int, int, Price] | None:
        if delta == 0:
            return None
        side = BUY if delta > 0 else SELL
        quote = best_ask if side == BUY else best_bid
        if quote is None or not math.isfinite(float(quote)) or float(quote) <= 0:
            return None
        price = Price(float(quote))
        quantity = min(abs(int(delta)), max_stock_order)
        if quantity <= 0 or price <= 0:
            return None
        return side, quantity, price

    def _rebalance_all_stock_hedges(self, *, current_time: int) -> None:
        """Legacy adapter for one net stock hedge per tick."""
        deltas = self.get_combined_stock_hedge_deltas()
        max_stock_order = self._max_stock_order()
        for asset_id, delta in deltas.items():
            stock = self.markets.get(asset_id)
            if stock is None or stock.status != "active":
                continue
            stock.withdraw_all(agent_id=self.agent_id)
            if delta == 0:
                continue
            side = BUY if delta > 0 else SELL
            book = stock.order_book
            instruction = self._stock_order(
                delta,
                book.get_best_bid() if side == SELL else None,
                book.get_best_ask() if side == BUY else None,
                max_stock_order,
            )
            if instruction is None:
                continue
            side, quantity, price = instruction
            stock.add_orders(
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
