"""Deep-OTM options must be less liquid without damaging ATM or other markets."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from marketsim.agent.helpers.option_liquidity import option_otm_distance, otm_penalty
from marketsim.agent.noise_agent import NoiseAgent
from marketsim.market import Price
from tests.market_test_session import MarketTestSession
from tests.standalone_actions import StandaloneActions


def option(
    *, side: str = "CALL", spot: float = 100, strike: float = 100, maturity: int = 63
) -> SimpleNamespace:
    return SimpleNamespace(
        instrument_class="option",
        option_side=side,
        underlying=SimpleNamespace(last_traded_price=Price(spot)),
        strike=Price(strike),
        volatility=0.20,
        expiration=maturity,
        current_day=0,
    )


def test_otm_distance_is_side_sensitive_and_maturity_adjusted() -> None:
    assert option_otm_distance(option(side="CALL", strike=95)) == 0
    assert option_otm_distance(option(side="PUT", strike=105)) == 0
    assert option_otm_distance(option(strike=100)) == 0
    assert option_otm_distance(option(side="CALL", strike=125, maturity=20)) > 2
    assert option_otm_distance(option(side="PUT", strike=80, maturity=20)) > 2
    assert option_otm_distance(option(strike=120, maturity=20)) > option_otm_distance(
        option(strike=120, maturity=200)
    )


def test_smooth_penalty_and_disabled_default() -> None:
    assert otm_penalty(0, threshold=0.75, strength=1.5) == 1
    assert otm_penalty(0.75, threshold=0.75, strength=1.5) == 1
    assert otm_penalty(3, threshold=0.75, strength=1.5) > 8
    assert otm_penalty(3, threshold=0.75, strength=0) == 1


def test_invalid_option_data_fails_instead_of_silently_trading() -> None:
    bad = option()
    bad.volatility = 0
    with pytest.raises(ValueError, match="positive finite"):
        option_otm_distance(bad)


def _noise_market(strike: float) -> SimpleNamespace:
    market = option(strike=strike, maturity=20)
    market.asset_id = 101
    market.last_traded_price = Price(1)
    market.order_book = SimpleNamespace(
        get_best_bid=MagicMock(return_value=Price(1)),
        get_best_ask=MagicMock(return_value=Price(1.05)),
    )
    market.get_theoretical_price = MagicMock(return_value=Price(1))
    market.add_orders = MagicMock()
    market.withdraw_all = MagicMock()
    return market


def test_far_otm_noise_arrivals_are_thinned_but_atm_stays_active(tmp_path: Path) -> None:
    configuration = {
        "lam": 0.20,
        "option_otm_threshold": 0.75,
        "option_otm_activity_strength": 1.2,
        "option_otm_size_strength": 0.8,
    }
    for strike, should_trade in ((100, True), (125, False)):
        market = _noise_market(strike)
        with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
            agent = NoiseAgent(
                markets=[market],
                repository=MagicMock(),
                configuration=configuration,
                output_dir=tmp_path,
            )
        with (
            patch("marketsim.agent.noise_agent.random.random", return_value=0.10),
            patch("marketsim.agent.noise_agent.random.choice", return_value=1),
            patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
            patch.object(agent, "get_order_quantity", return_value=12),
        ):
            StandaloneActions.run(agent, current_time=1)
        assert market.add_orders.called is should_trade


def test_maker_quotes_wider_and_smaller_for_far_otm(agent_option_mm) -> None:
    maker = agent_option_mm
    market = next(iter(maker.option_markets.values()))
    if maker.agent_id not in market.agents:
        MarketTestSession.register(market=market, agents=[maker])
    maker.configuration.update(
        option_otm_threshold=0.75,
        option_otm_spread_strength=1.5,
        option_otm_size_strength=0.8,
    )
    maker.omega = Price(0.02)
    maker.xi = Price(0.01)
    maker.volume_by_asset[market.asset_id] = 15
    maker.K = 3
    market.option_side = "CALL"
    market.expiration = 20
    market.current_day = 0
    market.underlying.last_traded_price = Price(100)
    market.volatility = 0.20
    market.get_theoretical_price = MagicMock(return_value=Price(1))
    maker.should_rebalance = MagicMock(return_value=True)
    maker.calculate_greeks = MagicMock()
    maker.hedge = MagicMock()
    maker.limited_quote_sizes = MagicMock(
        side_effect=lambda _id, desired, levels: (desired, desired)
    )
    market.order_book.get_best_bid = MagicMock(return_value=float("-inf"))
    market.order_book.get_best_ask = MagicMock(return_value=float("inf"))
    market.add_orders = MagicMock()

    market.strike = Price(100)
    StandaloneActions.at(maker, day=maker.current_day, tick=0)
    atm_orders = market.add_orders.call_args.args[0]
    atm_bid = max(float(o.price) for o in atm_orders if o.order_type == 1)
    atm_ask = min(float(o.price) for o in atm_orders if o.order_type == -1)
    atm_qty = max(o.quantity for o in atm_orders)

    # Quotes are mocked, but the withdrawal is a real exchange instruction.
    # Drain the first decision batch and use a distinct logical tick.
    market.event_queue.get_activities(current_time=0)
    market.strike = Price(125)
    StandaloneActions.at(maker, day=maker.current_day, tick=1)
    otm_orders = market.add_orders.call_args.args[0]
    otm_bid = max((float(o.price) for o in otm_orders if o.order_type == 1), default=0.0)
    otm_ask = min(float(o.price) for o in otm_orders if o.order_type == -1)
    otm_qty = max(o.quantity for o in otm_orders)

    assert otm_ask - otm_bid > atm_ask - atm_bid
    assert otm_qty < atm_qty
