"""Option-only sizing and quoting regression tests: no additional YAML parameters."""

from decimal import Decimal
from types import SimpleNamespace

import numpy as np

from marketsim.agent.noise_agent import NoiseAgent
from marketsim.agent.option_market_maker_zoh import OptionMMZOHAgent
from marketsim.market.fourheap.constants import BUY
from marketsim.utils.distributed_ids import OwnedOrderIds


class Book:
    def get_best_bid(self):
        return None

    def get_best_ask(self):
        return None


class OptionMarket:
    def __init__(self, daily=20):
        self.instrument_class = "option"
        self.asset_id = 7
        self.order_book = Book()
        self.last_traded_price = 40
        self.underlying = SimpleNamespace(last_traded_price=4000)
        self.strike = 4000
        self.volatility = 0.2
        self.expiration = 60
        self.option_side = "CALL"
        self.r = 0.0
        self.orders = []
        self.agents = {i: SimpleNamespace(group="noise_wide") for i in range(8)}

    def get_theoretical_price(self):
        return 40.0

    def add_orders(self, orders):
        self.orders.extend(orders)

    def withdraw_all(self, *, agent_id):
        pass


def noise_stub(market, daily):
    agent = SimpleNamespace(
        markets={7: market},
        option_historical_volume={7: daily},
        option_daily_orders={},
        configuration={
            "option_otm_activity_strength": 0.0,
            "option_otm_size_strength": 0.0,
            "option_otm_threshold": 0.75,
            "max_price_deviation": 0.02,
            "volume_fraction": 0.003,
        },
        q_max=10000,
        mean_volume=250,
        lam=0.2,
        sim_time=40,
        group="noise_wide",
        agent_id=8,
        next_order_id=OwnedOrderIds(owner_id=8).next_root,
        current_day=0,
        position={7: 0},
        withdraw_old=False,
        validity_period=3,
        mean_spread=4.0,
        get_order_price_std=lambda *args, **kwargs: 0.0,
    )
    return agent


def test_noise_options_without_history_never_fallback_to_stock_order(monkeypatch):
    monkeypatch.setattr("marketsim.agent.noise_agent.random.random", lambda: 0)
    market = OptionMarket()
    NoiseAgent.take_action(noise_stub(market, 0), 0)
    assert market.orders == []


def test_noise_synthetic_option_with_no_history_gets_one_contract(monkeypatch):
    monkeypatch.setattr("marketsim.agent.noise_agent.random.random", lambda: 0)
    monkeypatch.setattr("marketsim.agent.noise_agent.random.choice", lambda choices: BUY)
    monkeypatch.setattr("marketsim.agent.noise_agent.np.random.normal", lambda **kw: 0)
    market = OptionMarket()
    agent = noise_stub(market, None)
    NoiseAgent.take_action(agent, 0)
    assert len(market.orders) == 1
    assert market.orders[0].quantity == 1


def test_noise_option_submitted_size_is_bounded_by_group_share(monkeypatch):
    monkeypatch.setattr("marketsim.agent.noise_agent.random.random", lambda: 0)
    monkeypatch.setattr("marketsim.agent.noise_agent.random.choice", lambda choices: BUY)
    monkeypatch.setattr(np.random, "poisson", lambda mean: 1000)
    monkeypatch.setattr("marketsim.agent.noise_agent.np.random.normal", lambda **kwargs: 0)
    market = OptionMarket()
    agent = noise_stub(market, 20)
    NoiseAgent.take_action(agent, 0)
    NoiseAgent.take_action(agent, 1)
    # 20 historical contracts/day * 0.3% group share / 8 agents;
    # ceil allowance is one per agent, never the stock-sized 250 fallback.
    assert len(market.orders) == 1
    assert market.orders[0].quantity == 1
    assert agent.option_daily_orders[7] == 1


def test_option_mm_concentrates_thin_book_and_derives_spread_from_option_risk():
    market = OptionMarket()
    market.agents = {}
    logger = SimpleNamespace(info=lambda *args: None)
    calls = []

    def limited(asset_id, desired, levels):
        calls.append((asset_id, desired, levels))
        return 3, 3

    mm = SimpleNamespace(
        option_markets={7: market},
        agent_id=11,
        next_order_id=OwnedOrderIds(owner_id=11).next_root,
        logger=logger,
        current_day=0,
        configuration={
            "option_otm_threshold": 0.75,
            "option_otm_spread_strength": 0.0,
            "option_otm_size_strength": 0.0,
        },
        volume_by_asset={7: 1},
        daily_volume_limit_by_asset={7: 6},
        daily_executed_volume_by_asset={7: 0},
        omega=Decimal("0.02"),
        xi=Decimal("0.01"),
        K=3,
        sim_time=40,
        rebalance_period=5,
        should_rebalance=lambda **kwargs: True,
        limited_quote_sizes=limited,
        calculate_greeks=lambda: None,
        hedge=lambda **kwargs: None,
    )
    OptionMMZOHAgent.take_action(mm, 0)
    assert calls == [(7, 3, 1)]
    assert len(market.orders) == 2  # one bid and one ask, not six tiny orders
    assert all(o.quantity == 3 for o in market.orders)
    bids = [o for o in market.orders if o.order_type == BUY]
    asks = [o for o in market.orders if o.order_type != BUY]
    assert bids and asks
    assert float(asks[0].price - bids[0].price) > 0.02
