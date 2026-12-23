from __future__ import annotations

import math
import random  # noqa: F401 - legacy test patch target
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np  # noqa: F401 - legacy test patch target

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.fundamental_signal import fundamental_reference
from marketsim.agent.helpers.option_liquidity import option_otm_distance, otm_penalty
from marketsim.agent.helpers.rng import choice, normal, poisson, random_value
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.market.historical_volume import historical_volume
from marketsim.market.market_data.lifecycle_view import InstrumentLifecycleView
from marketsim.market.market_data.market_view import MarketView
from marketsim.market.market_data.observation_requirements import (
    ObservationChannel,
    ObservationRequest,
)
from marketsim.market.price import Price
from marketsim.market.private_values.private_values import PrivateValues

if TYPE_CHECKING:
    from collections.abc import Mapping

    from database.connectors.duckdb_storage import Repository

    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.instruments.security import Security
    from marketsim.market.market_data.participant_view import ParticipantView


# WIG20 futures have high noise-order fill rates but too few submitted contracts.
# Raise both group-level historical-volume participation and order-arrival
# opportunities.  Changing only one would mostly redistribute order sizes.
# These factors apply only to futures with observed history and without an
# explicitly configured futures activity multiplier.  Synthetic scenarios and
# explicit futures settings retain their existing behavior; no YAML change.
_FUTURES_PARTICIPATION_FACTOR = 8.5
_FUTURES_ACTIVITY_FACTOR = 4.0

# Automatic front-curve recovery, expressed relative to the *other active*
# futures rather than hard-coding contract names, dates, or GPW symbols.
# A dominant near-term contract receives more noise flow and more opportunities
# to take reasonably priced quotes. Far maturities keep their old calibration.
_FRONT_FUTURE_VOLUME_DOMINANCE = 2.0
_FRONT_FUTURE_PARTICIPATION = 1.8
_NEXT_FUTURE_PARTICIPATION = 1.3
_FRONT_FUTURE_TAKE_PROBABILITY = 0.60
_NEXT_FUTURE_TAKE_PROBABILITY = 0.42


def _futures_liquidity_tier(agent, asset_id: int, *, markets=None, day=None) -> int:
    """0: dominant nearest expiry, 1: dominant next expiry, 2: unchanged.

    Use only historical, active futures available to this agent. The result
    rolls to the next listed contract automatically after expiry. Requiring
    *relative* liquidity dominance protects already realistic thin maturities.
    """
    contracts = []
    day = int(getattr(agent, "current_day", 0)) if day is None else day
    markets = agent.markets if markets is None else markets
    for market in markets.values():
        if market.instrument_class != "future" or getattr(market, "status", "active") != "active":
            continue
        expiration = (
            market.instrument.expiration_day
            if isinstance(market, MarketView)
            else getattr(market, "expiration", None)
        )
        volume = agent.future_historical_volume.get(market.asset_id)
        if (
            not isinstance(expiration, int)
            or expiration < day
            or volume is None
            or not math.isfinite(float(volume))
            or volume <= 0
        ):
            continue
        contracts.append((expiration, market.asset_id, float(volume)))
    contracts.sort()
    if len(contracts) < 2:
        return 2
    first, second = contracts[:2]
    if asset_id == first[1] and first[2] >= _FRONT_FUTURE_VOLUME_DOMINANCE * second[2]:
        return 0
    if (
        asset_id == second[1]
        and len(contracts) > 2
        and second[2] >= _FRONT_FUTURE_VOLUME_DOMINANCE * contracts[2][2]
    ):
        return 1
    return 2


class NoiseAgent(Agent):
    """
    Noise agent - aware only of last traded price and his own position (but this also only roughly)
    """

    decision_configuration_fields = Agent.decision_configuration_fields + (
        "q_max",
        "lam",
        "mean_volume",
        "mean_spread",
        "withdraw_old",
        "validity_period",
        "future_explicit_limits",
        "future_historical_volume",
        "option_historical_volume",
    )
    decision_state_fields = Agent.decision_state_fields + (
        "private_values",
        "future_daily_volume",
        "option_daily_orders",
    )

    def information_requirements(self) -> tuple[ObservationRequest, ...]:
        return (ObservationRequest(ObservationChannel.TRADING_CALIBRATION),)

    def __init__(
        self,
        *,
        markets: list[Security | InstrumentLifecycleView],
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

    def take_action(
        self,
        *,
        market_views: Mapping[int, MarketView],
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        """Make a managed decision exclusively from detached public/private inputs."""
        if (participant_view.agent_id, participant_view.day, participant_view.tick) != (
            gateway.agent_id,
            gateway.day,
            gateway.tick,
        ) or gateway.agent_id != self.agent_id:
            raise RuntimeError("NoiseAgent decision inputs belong to another actor or tick")
        parameters = {p.asset_id: p for p in participant_view.trading_parameters}
        # The publisher preserves the actor's subscription traversal order, not
        # set iteration order: root-order allocation must remain deterministic.
        markets = {asset_id: market_views[asset_id] for asset_id in parameters}
        if any(
            asset_id not in gateway.asset_ids
            or not view.is_tradable
            or (view.day, view.tick) != (gateway.day, gateway.tick)
            for asset_id, view in markets.items()
        ):
            raise RuntimeError("NoiseAgent received an unauthorized or stale market view")
        self._decide(
            current_time=gateway.tick,
            day=gateway.day,
            markets=markets,
            positions={p.asset_id: p.quantity for p in participant_view.positions},
            futures_positions={p.asset_id: p.futures_quantity for p in participant_view.positions},
            parameters=parameters,
            gateway=gateway,
        )

    def _decide(
        self,
        *,
        current_time: int,
        day: int,
        markets,
        positions,
        futures_positions,
        parameters=None,
        gateway=None,
    ) -> None:
        """Place stock/futures noise orders and calibrated one-contract option orders.

        Option arrival intensity varies smoothly with historical option volume.
        It is *not* passed through a small-mean Poisson quantity, which used to
        suppress almost every order above the old 2-contract/day threshold.
        """
        if gateway is not None and parameters is None:
            raise RuntimeError("Gateway decisions require detached trading parameters")
        for asset_id, market in markets.items():
            if market.instrument_class == "index":
                continue
            calibration = None if parameters is None else parameters[asset_id]
            activity = self.lam
            otm_distance = 0.0
            option_daily = self.option_historical_volume.get(asset_id)
            option_flow = (
                calibration.index_option_flow
                if calibration is not None
                else market.instrument_class == "option"
                and (
                    getattr(getattr(market, "underlying", None), "instrument_class", None)
                    == "index"
                    and getattr(market, "status", "active") == "active"
                )
            )
            daily_option_target = 0.0
            if market.instrument_class == "option":
                active_otm_policy = (
                    float(self.configuration["option_otm_activity_strength"]) > 0
                    or float(self.configuration["option_otm_size_strength"]) > 0
                )
                if active_otm_policy:
                    otm_distance = (
                        calibration.option_otm_distance
                        if calibration is not None
                        else option_otm_distance(market)
                    )
                activity_penalty = otm_penalty(
                    otm_distance,
                    threshold=float(self.configuration["option_otm_threshold"]),
                    strength=float(self.configuration["option_otm_activity_strength"]),
                )
                if option_flow:
                    # One-contract orders express OTM size penalties through a
                    # lower arrival rate rather than a fractional contract.
                    size_penalty = otm_penalty(
                        otm_distance,
                        threshold=float(self.configuration["option_otm_threshold"]),
                        strength=float(self.configuration["option_otm_size_strength"]),
                    )
                    # Arrivals across a group, not per agent: preserve low-volume
                    # behavior through 2/day, then increase continuously.
                    # Bounded initial calibration: at most 12 one-contract
                    # arrivals per group/series/day before OTM filtering.
                    observed = float(option_daily or 0.0)
                    if not math.isfinite(observed) or observed < 0:
                        raise ValueError("Invalid historical option volume")
                    daily_option_target = min(
                        12.0,
                        0.08 + 0.30 * min(observed, 2.0) + 0.65 * max(0.0, observed - 2.0),
                    )
                    peers = (
                        calibration.group_size
                        if calibration is not None
                        else max(
                            1,
                            sum(
                                agent.group == self.group
                                for agent in getattr(market, "agents", {}).values()
                            ),
                        )
                    )
                    activity = daily_option_target / ((self.sim_time or 40) * peers)
                    activity /= activity_penalty * size_penalty
                else:
                    # Preserve the old behavior for non-index/synthetic options.
                    activity /= activity_penalty
            future_regime_factor = 1.0
            future_liquidity_tier = 2
            if market.instrument_class == "future":
                activity *= float(self.configuration["future_lam_multiplier"])
                automatic_futures = (
                    self.future_historical_volume.get(asset_id) is not None
                    and "future_lam_multiplier" not in self.future_explicit_limits
                )
                if automatic_futures:
                    future_liquidity_tier = _futures_liquidity_tier(
                        self, asset_id, markets=markets, day=day
                    )
                    # Historical futures use automatic participation calibration.
                    # Explicit futures activity settings remain opt-outs.
                    activity *= _FUTURES_ACTIVITY_FACTOR
                    if self.configuration.get("volume_fraction") is not None:
                        if calibration is not None:
                            factor = calibration.volume_factor
                        else:
                            regime = getattr(self, "volume_regime", None)
                            factor = (
                                float(regime.factor(day, asset_id)) if regime is not None else None
                            )
                        if factor is not None:
                            future_regime_factor = factor
                            if not math.isfinite(future_regime_factor) or future_regime_factor <= 0:
                                raise ValueError("Invalid futures volume regime factor")
                            # Vary opportunities and budget together. Order size
                            # below divides the daily budget by *actual* arrivals,
                            # avoiding a second multiplication of the shock.
                            activity *= math.sqrt(future_regime_factor)
            # The shared daily volume regime changes participation as well
            # as order size. Order-size scaling remains in Agent.get_order_mean_volume.
            factor = None
            if market.instrument_class == "stock":
                if calibration is not None:
                    factor = calibration.volume_factor
                else:
                    regime = getattr(self, "volume_regime", None)
                    if regime is not None:
                        factor = regime.factor(day, asset_id)
            if factor is not None and market.instrument_class == "stock":
                sensitivity = float(self.configuration["volume_activity_sensitivity"])
                lower = float(self.configuration["volume_activity_min_multiplier"])
                upper = float(self.configuration["volume_activity_max_multiplier"])
                if not math.isfinite(sensitivity) or sensitivity < 0:
                    raise ValueError("volume_activity_sensitivity must be nonnegative")
                if not (0 < lower <= upper and math.isfinite(upper)):
                    raise ValueError("Invalid volume activity multiplier bounds")
                activity *= min(upper, max(lower, factor**sensitivity))
            activity = min(1.0, max(0.0, activity))
            if random_value(self, purpose="activity", asset_id=asset_id) >= activity:
                continue

            if self.withdraw_old:
                if gateway is not None:
                    gateway.cancel_all(
                        asset_id=asset_id,
                        request_id="withdraw-old-quotes",
                        resting_before_tick=current_time,
                    )
                else:
                    market.withdraw_all(agent_id=self.agent_id)

            side = choice(self, [BUY, SELL], purpose="order_side", asset_id=asset_id)

            if market.instrument_class == "option" and option_flow:
                # One native contract per arrival, irrespective of how much
                # historical volume the option happens to have.
                position = int(positions.get(asset_id, 0))
                inventory_limit = 3
                # The per-agent cap scales with target flow but remains small;
                # no agent can flood one series with thousands of contracts.
                # Preserve the established one-contract daily cap for sparse
                # index options.  More active contracts may submit repeatedly;
                # the smoothly calibrated arrival probability is unchanged.
                max_per_agent = (
                    1
                    if option_daily is None or float(option_daily) <= 2.0
                    else max(1, math.ceil(daily_option_target / peers) + 1)
                )
                if self.option_daily_orders.get(asset_id, 0) >= max_per_agent:
                    continue
                if side == BUY and position >= inventory_limit:
                    side = SELL
                elif side == SELL and position <= -inventory_limit:
                    side = BUY
                allowance = (
                    inventory_limit - position if side == BUY else inventory_limit + position
                )
                quantity = min(1, int(self.q_max), max(0, allowance))
            elif market.instrument_class == "option":
                # Preserve existing synthetic/non-index option calibration.
                daily = self.option_historical_volume.get(asset_id)
                if daily is None:
                    quantity = min(1, self.q_max)
                else:
                    fraction = float(self.configuration.get("volume_fraction", 0.0))
                    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
                        raise ValueError("Invalid option volume_fraction")
                    peers = (
                        calibration.group_size
                        if calibration is not None
                        else max(
                            1, sum(agent.group == self.group for agent in market.agents.values())
                        )
                    )
                    budget = daily * fraction / peers
                    if budget <= 0:
                        continue
                    daily_limit = math.ceil(budget)
                    remaining = daily_limit - self.option_daily_orders.get(asset_id, 0)
                    if remaining <= 0:
                        continue
                    expected_orders = (self.sim_time or 40) * self.lam
                    if expected_orders <= 0:
                        continue
                    quantity = min(
                        int(
                            poisson(
                                self,
                                budget / expected_orders,
                                purpose="order_quantity",
                                asset_id=asset_id,
                            )
                        ),
                        remaining,
                        self.q_max,
                    )
                    position = int(positions.get(asset_id, 0))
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
                    if calibration is not None:
                        member_count = calibration.group_size
                        slot = calibration.group_slot
                    else:
                        members = sorted(
                            {self.agent_id}
                            | {
                                agent.agent_id
                                for agent in getattr(market, "agents", {}).values()
                                if agent.group == self.group
                            }
                        )
                        member_count = len(members)
                        slot = members.index(self.agent_id)
                    # Futures require deeper two-sided noise flow than the
                    # equity participation share alone provides.  Preserve
                    # group-level sharing and explicit per-agent limits.
                    participation = fraction
                    if "future_lam_multiplier" not in self.future_explicit_limits:
                        # Automatic liquidity recovery only: callers opting
                        # into explicit futures activity retain legacy budgets.
                        participation = min(1.0, fraction * _FUTURES_PARTICIPATION_FACTOR)
                    # Same persistent market/instrument regime for every
                    # member of this group and every tick of this session.
                    # Explicit futures activity configuration keeps its former
                    # deterministic volume budget (factor remains 1.0).
                    if future_liquidity_tier == 0:
                        participation = min(1.0, participation * _FRONT_FUTURE_PARTICIPATION)
                    elif future_liquidity_tier == 1:
                        participation = min(1.0, participation * _NEXT_FUTURE_PARTICIPATION)
                    group_budget = int(daily * participation * future_regime_factor)
                    allowance = group_budget // member_count + int(
                        slot < group_budget % member_count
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
                quantity = min(
                    int(poisson(self, mean_contracts, purpose="order_quantity", asset_id=asset_id)),
                    max_order,
                )
                position = int(futures_positions.get(asset_id, 0))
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
                if calibration is not None:
                    mean = calibration.mean_order_quantity
                    if mean is None:
                        raise RuntimeError("Missing NoiseAgent order-size calibration")
                    quantity = (
                        max(
                            0,
                            min(
                                int(self.q_max),
                                int(
                                    poisson(self, mean, purpose="order_quantity", asset_id=asset_id)
                                ),
                            ),
                        )
                        if mean > 0
                        else 0
                    )
                else:
                    quantity = self.get_order_quantity(
                        asset_id,
                        fallback=self.mean_volume,
                        max_quantity=self.q_max,
                    )

            if market.instrument_class == "option" and quantity > 0 and not option_flow:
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
            # Index options are priced from today's theoretical mark below.
            # A zero historical last trade must not suppress a valid quote;
            # nonpositive *theoretical* prices are still rejected later.
            if not math.isfinite(last_price) or (last_price <= 0 and not option_flow):
                continue

            if side == BUY:
                reference = best_ask if best_ask is not None else last_price
            else:
                reference = best_bid if best_bid is not None else last_price

            if calibration is not None:
                if market.instrument_class in ("future", "option"):
                    if market.theoretical_price is None:
                        raise RuntimeError("Missing derivative model price in MarketView")
                    reference = float(market.theoretical_price)
                elif calibration.fundamental_price is not None:
                    reference = calibration.fundamental_price
            elif market.instrument_class == "future":
                reference = float(market.calculate_theoretical_value())
            elif market.instrument_class == "option":
                # Don't anchor today's options order flow to the final trade
                # of the historical cutoff day or a stale previous EoD.
                reference = float(market.get_theoretical_price())
            else:
                reference = fundamental_reference(self, market, reference)

            if not math.isfinite(reference) or reference <= 0:
                continue

            offset_std = (
                calibration.price_std
                if calibration is not None
                else self.get_order_price_std(asset_id, fallback=float(self.mean_spread))
            )
            raw_offset = float(
                normal(
                    self,
                    loc=0.0,
                    scale=max(0.0, offset_std),
                    purpose="price_offset",
                    asset_id=asset_id,
                )
            )
            if market.instrument_class == "stock" and offset_std > 0:
                # Evaluate the entire proposed order at the actual filled inventory.
                # Inventory aversion is monotone, while the persistent private
                # valuation offset is known only to this agent.
                private_value = self.private_values.value_for_order(
                    position=int(positions.get(asset_id, 0)),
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
            if (
                option_flow
                and random_value(self, purpose="option_liquidity_take", asset_id=asset_id) < 0.65
            ):
                # Take resting option liquidity at most 15% away from model value;
                # don't force matching at arbitrary prices, including stale marks.
                opposing = best_ask if side == BUY else best_bid
                if (
                    opposing is not None
                    and opposing > 0
                    and abs(opposing - reference) <= max(0.03, 0.15 * reference)
                ):
                    price = max(price, opposing) if side == BUY else min(price, opposing)
            if (
                market.instrument_class == "future"
                and self.future_historical_volume.get(asset_id) is not None
                and offset_std > 0
                and "future_lam_multiplier" not in self.future_explicit_limits
                and random_value(self, purpose="future_liquidity_take", asset_id=asset_id)
                < (
                    _FRONT_FUTURE_TAKE_PROBABILITY
                    if future_liquidity_tier == 0
                    else _NEXT_FUTURE_TAKE_PROBABILITY
                    if future_liquidity_tier == 1
                    else 0.25
                )
            ):
                # Front-curve noise orders take fairly priced resting liquidity
                # more often; distant maturities retain the earlier 25% rate.  The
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

            if gateway is not None:
                gateway.submit_order(
                    asset_id=asset_id,
                    order_id=self.next_order_id(),
                    price=order_price,
                    quantity=int(quantity),
                    order_type=int(side),
                    valid_until=current_time + self.validity_period,
                )
            else:
                order = Order(
                    order_id=self.next_order_id(),
                    price=order_price,
                    quantity=quantity,
                    agent_id=self.agent_id,
                    day=day,
                    time=current_time,
                    order_type=side,
                    asset_id=market.asset_id,
                    valid_until=current_time + self.validity_period,
                )
                market.add_orders([order])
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
