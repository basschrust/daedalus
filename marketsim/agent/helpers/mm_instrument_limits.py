"""Historical-volume-based limits, tracked independently for every traded asset."""

from __future__ import annotations

from marketsim.market.historical_volume import historical_volume
from marketsim.settlement.execution import ExecutionLeg, SettlementTerms


class InstrumentLimitMixin:
    def initialize_instrument_limits(self, markets: dict, config: dict) -> None:
        self.q_max_by_asset = {}
        self.daily_volume_limit_by_asset = {}
        self.daily_executed_volume_by_asset = {}
        self.blocked_quote_calls_by_asset = {}
        for asset_id, market in markets.items():
            if not getattr(market, "is_tradable", True):
                continue
            kind = market.instrument_class
            history = historical_volume(market)
            # q_max is a global ceiling; effective inventory limits are per asset.
            overrides = config.get("q_max_by_asset", {})
            if not isinstance(overrides, dict):
                raise ValueError("q_max_by_asset must be a mapping")
            candidates = (
                str(asset_id),
                getattr(market, "symbol", None),
                getattr(market, "name", None),
            )
            override = next(
                (overrides[key] for key in candidates if key is not None and key in overrides), None
            )
            max_inventory = int(
                override
                if override is not None
                else config.get(f"{kind}_q_max", config.get("q_max", 1000))
            )
            inventory_fraction = float(
                config.get(f"{kind}_inventory_fraction", config.get("inventory_fraction", 0.10))
            )
            daily_fraction = float(
                config.get(
                    f"{kind}_daily_volume_fraction", config.get("daily_volume_fraction", 0.15)
                )
            )
            if max_inventory < 1 or not 0 < inventory_fraction <= 1 or not 0 < daily_fraction <= 1:
                raise ValueError("Invalid market-maker inventory or volume limit configuration")
            if (
                kind == "option"
                and config.get("option_quote_untraded", False)
                and (history is None or history == 0)
            ):
                # Explicit permission for previously untraded options remains
                # required. Quoted liquidity is not equivalent to executed volume.
                zero_inventory = int(config.get("option_untraded_inventory_limit", 30))
                zero_daily = int(config.get("option_untraded_daily_volume_limit", 60))
                if zero_inventory < 1 or zero_daily < 1:
                    raise ValueError("Invalid untraded option quote limits")
                inventory = min(max_inventory, zero_inventory)
                daily = zero_daily
            elif history is None:
                inventory = max_inventory
                daily = int(config.get(f"{kind}_daily_volume_limit", max_inventory))
            elif history == 0:
                inventory = daily = 0
            else:
                inventory = (
                    max_inventory
                    if override is not None
                    else min(max_inventory, max(1, int(history * inventory_fraction)))
                )
                daily = max(2 * int(config.get("K", 3)), int(history * daily_fraction))
                if kind == "option" and history <= 2:
                    # Historical option prints of ~0-2 contracts/day cannot
                    # determine quote depth to integer precision. Maintain a
                    # modest *inventory/quote capacity*, not artificial trades.
                    # The normal limit and explicit per-asset overrides still cap it.
                    if override is None:
                        inventory = min(max_inventory, max(8, inventory))
                    daily = max(daily, 12)
            self.q_max_by_asset[asset_id] = inventory
            self.daily_volume_limit_by_asset[asset_id] = daily
            self.daily_executed_volume_by_asset[asset_id] = 0
            self.blocked_quote_calls_by_asset[asset_id] = 0

    def effective_quote_levels(
        self, asset_id: int, maximum: int, *, position: int | None = None
    ) -> int:
        """Use fewer futures ladder levels when native-contract capacity is thin.

        Preserve the existing symmetric daily turnover reservation and per-side
        inventory constraints. The less constrained side can still quote when
        the other side has reached its inventory boundary.
        """
        if maximum <= 0:
            return 0
        limit = self.q_max_by_asset.get(asset_id, 0)
        if limit <= 0:
            return 0
        if position is None:
            # Standalone and not-yet-migrated makers retain the existing API.
            position = (
                self.futures_position.get(asset_id, 0)
                if asset_id in self.futures_position
                else self.position.get(asset_id, 0)
            )
        available = max(
            0,
            self.daily_volume_limit_by_asset[asset_id]
            - self.daily_executed_volume_by_asset[asset_id],
        )
        side_budget = available // 2
        capacities = (max(0, limit - position), max(0, limit + position))
        positive = [capacity for capacity in capacities if capacity > 0]
        if not positive:
            return 0
        return min(maximum, side_budget, min(positive))

    def limited_quote_sizes(self, asset_id: int, desired, levels, *, position: int | None = None):
        """Conservative capacity: every level on either side could execute."""
        limit = self.q_max_by_asset.get(asset_id, 0)
        if levels <= 0 or limit <= 0:
            return 0, 0
        if position is None:
            # Standalone and not-yet-migrated makers retain the existing API.
            position = (
                self.futures_position.get(asset_id, 0)
                if asset_id in self.futures_position
                else self.position.get(asset_id, 0)
            )
        available = max(
            0,
            self.daily_volume_limit_by_asset[asset_id]
            - self.daily_executed_volume_by_asset[asset_id],
        )
        side_budget = available // 2
        buy = min(int(desired), max(0, (limit - position) // levels), side_budget // levels)
        sell = min(int(desired), max(0, (limit + position) // levels), side_budget // levels)
        if buy <= 0 or sell <= 0:
            self.blocked_quote_calls_by_asset[asset_id] = (
                self.blocked_quote_calls_by_asset.get(asset_id, 0) + 1
            )
        return max(0, buy), max(0, sell)

    def apply_execution(self, *, execution: ExecutionLeg, terms: SettlementTerms) -> None:
        super().apply_execution(execution=execution, terms=terms)
        if execution.asset_id in self.daily_executed_volume_by_asset:
            self.daily_executed_volume_by_asset[execution.asset_id] += execution.quantity

    def record_trade(self, matched_order):
        super().record_trade(matched_order)
        asset_id = matched_order.order.asset_id
        if asset_id in self.daily_executed_volume_by_asset:
            self.daily_executed_volume_by_asset[asset_id] += int(matched_order.order.quantity)

    def record_futures_trade(self, matched_order):
        super().record_futures_trade(matched_order)
        asset_id = matched_order.order.asset_id
        if asset_id in self.daily_executed_volume_by_asset:
            self.daily_executed_volume_by_asset[asset_id] += int(matched_order.order.quantity)

    def sod(self):
        super().sod()
        for asset_id in self.daily_executed_volume_by_asset:
            self.daily_executed_volume_by_asset[asset_id] = 0
            self.blocked_quote_calls_by_asset[asset_id] = 0
