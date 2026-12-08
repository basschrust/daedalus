from __future__ import annotations

import math
import random  # noqa: F401 - legacy test patch target
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np  # noqa: F401 - legacy test patch target

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.fundamental_signal import fundamental_reference
from marketsim.agent.helpers.option_liquidity import option_otm_distance, otm_penalty
from marketsim.agent.rng import choice, normal, poisson, random_value
from marketsim.market import FXRateProvider
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.historical_volume import historical_volume
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price
from marketsim.market.private_values.private_values import PrivateValues

if TYPE_CHECKING:
    from database.connectors.duckdb_storage import Repository


# WIG20 futures turnover is principally a liquidity problem: historical-volume
# shares that work for equities do not yield enough futures order flow.
# This factor applies only to futures with observed historical volume.  It is
# deliberately internal, keeping the scenario YAML unchanged.
_FUTURES_PARTICIPATION_FACTOR = 6.0
_FUTURES_ACTIVITY_FACTOR = 3.0


class NoiseAgent(Agent):
    """
    Noise agent - aware only of last traded price and his own position (but this also only roughly)
    """

    def __init__(
        self,
        *,
        markets: list[Security],
        repository: Repository,
        configuration: dict | None = None,
        group: str = "Noise",
        output_dir: Path | str = "tmp",
        fx_rate_provider: FXRateProvider | None = None,
    ) -> None:
        default_configuration = {
            "q_max": 10000,
            "lam": 0.2,
            "mean_volume": 50.0,
            "mean_spread": Price(0.8),
            "withdraw_old": False,
            "validity_period": 3,
            "use_historical_volatility": True,
            "historical_volatility_scale": 0.1,
            "max_price_deviation": 0.02,
            "volume_lookback": 20,
            "future_lam_multiplier": 0.25,
            "future_mean_contracts": 1.5,
            "future_max_order_contracts": 5,
            "future_max_position_contracts": 20,
            "future_max_daily_contracts": 10,
            "volume_activity_sensitivity": 0.40,
            "volume_activity_min_multiplier": 0.35,
            "volume_activity_max_multiplier": 2.5,
            "option_otm_threshold": 0.75,
            "option_otm_activity_strength": 0.0,
            "option_otm_size_strength": 0.0,
        }
        self.configuration = default_configuration | (
            configuration if configuration is not None else {}
        )
        super().__init__(
            markets=markets,
            repository=repository,
            configuration=self.configuration,
            group=group,
            output_dir=output_dir,
            fx_rate_provider=fx_rate_provider,
        )

        self.q_max = self.configuration["q_max"]
        self.lam = self.configuration["lam"]
        self.mean_volume = self.configuration["mean_volume"]
        self.mean_spread = self.configuration["mean_spread"]
        self.withdraw_old = self.configuration["withdraw_old"]
        self.validity_period = self.configuration["validity_period"]
        # Dimensionless private marginal values; historical order-price dispersion
        # converts them into the price units of each stock. One offset per asset.
        self.private_values = PrivateValues(q_max=max(1, int(self.q_max)), val_var=1.0)
        # Only explicit YAML limits should override historical futures calibration.
        self.future_explicit_limits = set(configuration or {})
        self.future_daily_volume: dict[int, int] = {}
        self.future_historical_volume = {
            asset_id: historical_volume(market)
            for asset_id, market in self.markets.items()
            if market.instrument_class == "future"
        }
        self.option_daily_orders: dict[int, int] = {}
        self.option_historical_volume = {
            asset_id: historical_volume(market)
            for asset_id, market in self.markets.items()
            if market.instrument_class == "option"
        }

    def get_id(self) -> int:
        return self.agent_id

    def estimate_fundamental(self, current_time: int) -> Price:
        raise  # should not be used for noise agent

    def take_action(self, current_time: int) -> None:
        for asset_id, market in self.markets.items():
            if market.instrument_class == "index":
                continue

            orders = []
            activity = self.lam
            otm_distance = 0.0
            option_daily = self.option_historical_volume.get(asset_id)
            sparse_index_option = (
                market.instrument_class == "option"
                and getattr(getattr(market, "underlying", None), "instrument_class", None)
                == "index"
                and (option_daily is None or option_daily <= 2.0)
                and getattr(market, "status", "active") == "active"
            )
            if market.instrument_class == "option":
                active_otm_policy = (
                    float(self.configuration["option_otm_activity_strength"]) > 0
                    or float(self.configuration["option_otm_size_strength"]) > 0
                )
                if active_otm_policy:
                    otm_distance = option_otm_distance(market)
                activity_penalty = otm_penalty(
                    otm_distance,
                    threshold=float(self.configuration["option_otm_threshold"]),
                    strength=float(self.configuration["option_otm_activity_strength"]),
                )
                activity /= activity_penalty
                if sparse_index_option:
                    # Thin WIG20 options: model sporadic *one-contract arrivals*,
                    # not a Poisson quantity with a mean rounded to zero.
                    # Each series gets ~0.08-0.68 orders per session across
                    # all noise agents, before the existing deep-OTM penalty.
                    peers = max(
                        1,
                        sum(
                            agent.group == self.group
                            for agent in getattr(market, "agents", {}).values()
                        ),
                    )
                    observed = max(0.0, float(option_daily or 0.0))
                    daily_orders = 0.08 + 0.30 * min(2.0, observed)
                    activity = daily_orders / ((self.sim_time or 40) * peers)
                    activity /= activity_penalty
            if market.instrument_class == "future":
                activity *= float(self.configuration["future_lam_multiplier"])
                if (
                    self.future_historical_volume.get(asset_id) is not None
                    and "future_lam_multiplier" not in self.future_explicit_limits
                ):
                    # Increase real-market futures arrivals without changing
                    # the public default or explicit synthetic-market settings.
                    activity *= _FUTURES_ACTIVITY_FACTOR
            # The shared daily volume regime changes participation as well
            # as order size. Order-size scaling remains in Agent.get_order_mean_volume.
            regime = getattr(self, "volume_regime", None)
            if regime is not None and market.instrument_class == "stock":
                factor = regime.factor(self.current_day, asset_id)
                sensitivity = float(self.configuration["volume_activity_sensitivity"])
                lower = float(self.configuration["volume_activity_min_multiplier"])
                upper = float(self.configuration["volume_activity_max_multiplier"])
                if not math.isfinite(sensitivity) or sensitivity < 0:
                    raise ValueError("volume_activity_sensitivity must be nonnegative")
                if not (0 < lower <= upper and math.isfinite(upper)):
                    raise ValueError("Invalid volume activity multiplier bounds")
                activity *= min(upper, max(lower, factor**sensitivity))
            activity = min(1.0, max(0.0, activity))
            if random_value(self) >= activity:
                continue

            if self.withdraw_old:
                market.withdraw_all(agent_id=self.agent_id)

            side = choice(self, [BUY, SELL])

            if market.instrument_class == "option" and sparse_index_option:
                # At most one submitted contract per agent/series/session.
                # A small inventory cap prevents long-run accumulation.
                position = int(self.position.get(asset_id, 0))
                allowance = 3 - position if side == BUY else 3 + position
                quantity = min(1, self.q_max, max(0, allowance))
                if self.option_daily_orders.get(asset_id, 0):
                    quantity = 0
            elif market.instrument_class == "option":
                # No market history (e.g. a synthetic scenario): allow a single
                # exploratory contract, never a stock-sized fallback order.
                daily = self.option_historical_volume.get(asset_id)
                if daily is None:
                    quantity = min(1, self.q_max)
                else:
                    # A zero-volume observation is evidence of no trading.
                    # Share the existing volume_fraction across group members.
                    fraction = float(self.configuration.get("volume_fraction", 0.0))
                    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
                        raise ValueError("Invalid option volume_fraction")
                    peers = max(
                        1, sum(agent.group == self.group for agent in market.agents.values())
                    )
                    budget = daily * fraction / peers
                    if budget <= 0:
                        continue
                    daily_limit = math.ceil(budget)
                    remaining = daily_limit - self.option_daily_orders.get(asset_id, 0)
                    if remaining <= 0:
                        continue
                    # Apportion the historical-volume budget across expected
                    # arrivals; position and submitted volume share this cap.
                    expected_orders = (self.sim_time or 40) * self.lam
                    if expected_orders <= 0:
                        continue
                    quantity = min(
                        int(poisson(self, budget / expected_orders)),
                        remaining,
                        self.q_max,
                    )
                    position = int(self.position.get(asset_id, 0))
                    if side == BUY:
                        quantity = min(quantity, max(0, daily_limit - position))
                    else:
                        quantity = min(quantity, max(0, daily_limit + position))
            elif market.instrument_class == "future":
                mean_contracts = float(self.configuration["future_mean_contracts"])
                max_order = int(self.configuration["future_max_order_contracts"])
                daily_limit = int(self.configuration["future_max_daily_contracts"])
                daily = self.future_historical_volume.get(asset_id)
                fraction = self.configuration.get("volume_fraction")
                if daily is not None and fraction is not None:
                    # The existing fraction is a GROUP share of observed volume.
                    # Divide the daily contracts deterministically among its agents.
                    fraction = float(fraction)
                    if not math.isfinite(fraction) or not 0 < fraction <= 1:
                        raise ValueError("Invalid futures volume_fraction")
                    members = sorted(
                        {self.agent_id}
                        | {
                            agent.agent_id
                            for agent in getattr(market, "agents", {}).values()
                            if agent.group == self.group
                        }
                    )
                    # Futures require deeper two-sided noise flow than the
                    # equity participation share alone provides.  Preserve
                    # group-level sharing and explicit per-agent limits.
                    participation = fraction
                    if "future_lam_multiplier" not in self.future_explicit_limits:
                        # Automatic liquidity recovery only: callers opting
                        # into explicit futures activity retain legacy budgets.
                        participation = min(1.0, fraction * _FUTURES_PARTICIPATION_FACTOR)
                    group_budget = int(daily * participation)
                    slot = members.index(self.agent_id)
                    allowance = group_budget // len(members) + int(
                        slot < group_budget % len(members)
                    )
                    daily_limit = allowance
                    if "future_max_daily_contracts" in self.future_explicit_limits:
                        daily_limit = min(
                            daily_limit, int(self.configuration["future_max_daily_contracts"])
                        )
                    # Match order sizes to the *actual* arrival rate, rather
                    # than keeping the 1.5-contract synthetic-market fallback.
                    arrivals = (self.sim_time or 40) * max(activity, 1e-9)
                    calibrated_mean = allowance / arrivals
                    mean_contracts = (
                        min(mean_contracts, calibrated_mean)
                        if "future_mean_contracts" in self.future_explicit_limits
                        else calibrated_mean
                    )
                    if "future_max_order_contracts" not in self.future_explicit_limits:
                        max_order = max(max_order, math.ceil(3 * mean_contracts))
                quantity = min(int(poisson(self, mean_contracts)), max_order)
                position = int(self.futures_position.get(asset_id, 0))
                max_position = int(self.configuration["future_max_position_contracts"])
                if (
                    daily is not None
                    and fraction is not None
                    and "future_max_position_contracts" not in self.future_explicit_limits
                ):
                    max_position = max(max_position, 2 * max_order)
                if side == BUY:
                    quantity = min(quantity, max(0, max_position - position))
                else:
                    quantity = min(quantity, max(0, max_position + position))
                used = self.future_daily_volume.get(asset_id, 0)
                quantity = min(quantity, max(0, daily_limit - used))
            else:
                quantity = self.get_order_quantity(
                    asset_id,
                    fallback=self.mean_volume,
                    max_quantity=self.q_max,
                )

            if market.instrument_class == "option" and quantity > 0:
                size_penalty = otm_penalty(
                    otm_distance,
                    threshold=float(self.configuration["option_otm_threshold"]),
                    strength=float(self.configuration["option_otm_size_strength"]),
                )
                quantity = max(1, int(quantity / size_penalty))

            if quantity <= 0:
                continue

            best_bid = market.order_book.get_best_bid()
            best_ask = market.order_book.get_best_ask()

            best_bid = (
                float(best_bid) if best_bid is not None and math.isfinite(float(best_bid)) else None
            )
            best_ask = (
                float(best_ask) if best_ask is not None and math.isfinite(float(best_ask)) else None
            )
            last_price = float(market.last_traded_price)
            if not math.isfinite(last_price) or last_price <= 0:
                continue

            if side == BUY:
                reference = best_ask if best_ask is not None else last_price
            else:
                reference = best_bid if best_bid is not None else last_price

            if market.instrument_class == "future":
                reference = float(market.calculate_theoretical_value())
            elif market.instrument_class == "option":
                # Don't anchor today's options order flow to the final trade
                # of the historical cutoff day or a stale previous EoD.
                reference = float(market.get_theoretical_price())
            else:
                reference = fundamental_reference(self, market, reference)

            if not math.isfinite(reference) or reference <= 0:
                continue

            offset_std = self.get_order_price_std(
                asset_id,
                fallback=float(self.mean_spread),
            )
            raw_offset = float(normal(self, loc=0.0, scale=max(0.0, offset_std)))
            if market.instrument_class == "stock" and offset_std > 0:
                # Evaluate the entire proposed order at the actual filled inventory.
                # Inventory aversion is monotone, while the persistent private
                # valuation offset is known only to this agent.
                private_value = self.private_values.value_for_order(
                    position=int(self.position.get(asset_id, 0)),
                    order_type=side,
                    quantity=quantity,
                    asset_id=asset_id,
                )
                raw_offset += private_value * offset_std
            max_deviation = float(self.configuration.get("max_price_deviation", 0.02))
            if not math.isfinite(max_deviation) or max_deviation < 0:
                raise ValueError("max_price_deviation must be finite and non-negative")
            max_offset = reference * max_deviation
            offset = max(-max_offset, min(max_offset, raw_offset))
            price = reference + offset
            if sparse_index_option and random_value(self) < 0.65:
                # A minority of sparse orders execute against the maker's
                # resting quote. Reject implausibly distant or missing quotes.
                opposing = best_ask if side == BUY else best_bid
                if (
                    opposing is not None
                    and opposing > 0
                    and abs(opposing - reference) <= max(0.03, 0.35 * reference)
                ):
                    price = max(price, opposing) if side == BUY else min(price, opposing)
            if (
                market.instrument_class == "future"
                and self.future_historical_volume.get(asset_id) is not None
                and offset_std > 0
                and "future_lam_multiplier" not in self.future_explicit_limits
                and random_value(self) < 0.25
            ):
                # A minority of noise orders take available liquidity.  The
                # opposite quote must be reasonably close to fair value; the
                # rest remain passive and continue providing book depth.
                opposing = best_ask if side == BUY else best_bid
                if (
                    opposing is not None
                    and opposing > 0
                    and abs(opposing - reference) <= max_offset
                ):
                    price = max(price, opposing) if side == BUY else min(price, opposing)
            if not math.isfinite(price) or price <= 0:
                continue
            # A positive sub-tick premium may round to zero in Price.
            # Skip it rather than submitting an invalid or artificial quote.
            order_price = Price(price)
            if order_price <= 0:
                continue

            order = Order(
                price=order_price,
                quantity=quantity,
                agent_id=self.agent_id,
                day=self.current_day,
                time=current_time,
                order_type=side,
                asset_id=market.asset_id,
                valid_until=current_time + self.validity_period,
            )
            orders.append(order)
            market.add_orders(orders)
            if market.instrument_class == "future":
                self.future_daily_volume[asset_id] = (
                    self.future_daily_volume.get(asset_id, 0) + quantity
                )
            elif market.instrument_class == "option":
                self.option_daily_orders[asset_id] = (
                    self.option_daily_orders.get(asset_id, 0) + quantity
                )

    def __str__(self) -> str:
        return f"Noise_{self.agent_id}"

    def get_pos_value(self) -> Price:
        return self.cash + sum(
            [
                market.last_traded_price * self.position[asset_id]
                for asset_id, market in self.markets.items()
            ]
        )

    def sod(self):
        super().sod()
        self.future_daily_volume.clear()
        self.option_daily_orders.clear()

    def get_order_volume_multiplier(self, asset_id: int) -> float:
        market = self.markets[asset_id]

        if market.instrument_class != "stock":
            return 1.0

        coverage = float(self.configuration.get("stock_coverage_fraction", 1.0))
        scale = float(self.configuration.get("stock_volume_coverage_scale", 1.0))

        if not math.isfinite(coverage) or not 0 < coverage <= 1:
            raise ValueError("Invalid stock_coverage_fraction")

        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid stock_volume_coverage_scale")

        return scale / coverage
