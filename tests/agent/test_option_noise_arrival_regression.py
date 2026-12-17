"""Index option arrival calibration must remain continuous through 2 contracts/day."""

from types import SimpleNamespace

import pytest

from marketsim.agent import noise_agent as noise_module
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import OwnedOrderIds
from tests.standalone_actions import StandaloneActions


class Book:
    def __init__(self, *, bid=9.90, ask=10.10):
        self.bid = bid
        self.ask = ask

    def get_best_bid(self):
        return self.bid

    def get_best_ask(self):
        return self.ask


class Market:
    asset_id = 7
    instrument_class = "option"
    status = "active"
    last_traded_price = Price(10)

    def __init__(self):
        self.underlying = SimpleNamespace(instrument_class="index")
        self.order_book = Book()
        self.orders = []
        self.agents = {i: SimpleNamespace(group="noise_wide") for i in range(8)}

    def get_theoretical_price(self):
        return Price(10)

    def add_orders(self, orders):
        self.orders.extend(orders)


class NoiseFixture:
    """Use the strategy regression adapter without a DB-backed Agent."""

    def __init__(self, market, historical):
        self.markets = {7: market}
        self.group = "noise_wide"
        self.agent_id = 1
        self.next_order_id = OwnedOrderIds(owner_id=self.agent_id).next_root
        self.validity_period = 20
        self.current_day = 0
        self.sim_time = 40
        self.lam = 0.2
        self.mean_spread = Price(0.8)
        self.q_max = 100
        self.position = {7: 0}
        self.withdraw_old = False
        self.option_historical_volume = {7: historical}
        self.option_daily_orders = {}
        self.future_historical_volume = {}
        self.future_explicit_limits = set()
        self.configuration = {
            "option_otm_activity_strength": 0.0,
            "option_otm_size_strength": 0.0,
            "option_otm_threshold": 0.75,
            "max_price_deviation": 0.02,
        }

    def get_order_price_std(self, asset_id, *, fallback):
        return 0.2

    def act(self):
        StandaloneActions.noise_agent(self, 0)


def _stub_random(monkeypatch, first=0.0, second=0.0):
    seen = []

    def draw(_agent, **kwargs):
        seen.append(1)
        return first if len(seen) == 1 else second

    monkeypatch.setattr(noise_module, "random_value", draw)
    monkeypatch.setattr(noise_module, "choice", lambda _agent, choices, **kwargs: BUY)
    monkeypatch.setattr(noise_module, "normal", lambda _agent, **kwargs: 0.0)
    return seen


def test_arrival_does_not_collapse_above_two_contracts(monkeypatch):
    # At 1.8/day, target arrivals are 0.62 across the group;
    # at 2.2/day they are 0.81.  0.0022 falls between the tick-level odds.
    _stub_random(monkeypatch, first=0.0022, second=0.99)
    m1 = Market()
    NoiseFixture(m1, 1.8).act()
    assert m1.orders == []

    _stub_random(monkeypatch, first=0.0022, second=0.99)
    m2 = Market()
    a2 = NoiseFixture(m2, 2.2)
    a2.act()
    assert len(m2.orders) == 1
    assert m2.orders[0].quantity == 1
    assert a2.option_daily_orders[7] == 1


def test_liquid_option_takes_competitive_resting_offer(monkeypatch):
    _stub_random(monkeypatch, first=0.0, second=0.0)
    market = Market()
    agent = NoiseFixture(market, 26.7)
    agent.act()
    assert len(market.orders) == 1
    order = market.orders[0]
    assert order.order_type == BUY
    assert order.quantity == 1
    assert order.price >= Price(10.10)


def test_rejects_unreasonable_ask_and_respects_daily_cap(monkeypatch):
    _stub_random(monkeypatch, first=0.0, second=0.0)
    market = Market()
    market.order_book.ask = 20.0
    agent = NoiseFixture(market, 26.7)
    agent.act()
    assert len(market.orders) == 1
    assert market.orders[0].price < Price(20.0)

    # Per-agent cap at 26.7/day: ceil(12/8)+1 = 3.
    market.orders.clear()
    agent.option_daily_orders[7] = 3
    _stub_random(monkeypatch, first=0.0, second=0.0)
    agent.act()
    assert market.orders == []


def test_inventory_limit_reverses_side(monkeypatch):
    _stub_random(monkeypatch, first=0.0, second=0.99)
    market = Market()
    agent = NoiseFixture(market, 26.7)
    agent.position[7] = 3
    agent.act()
    assert len(market.orders) == 1
    assert market.orders[0].order_type == SELL
    assert market.orders[0].quantity == 1


def test_invalid_historical_option_volume_rejected(monkeypatch):
    market = Market()
    with pytest.raises(ValueError, match="Invalid historical option volume"):
        NoiseFixture(market, -1.0).act()


def test_zero_last_trade_uses_positive_theoretical_value(monkeypatch):
    _stub_random(monkeypatch, first=0.0, second=0.99)
    market = Market()
    market.last_traded_price = Price(0)
    agent = NoiseFixture(market, 10.0)
    agent.act()
    assert len(market.orders) == 1
    assert market.orders[0].price > 0


def test_otm_penalty_reduces_one_contract_arrivals(monkeypatch):
    _stub_random(monkeypatch, first=0.01, second=0.99)
    monkeypatch.setattr(noise_module, "option_otm_distance", lambda market: 3.0)
    market = Market()
    agent = NoiseFixture(market, 26.7)
    agent.configuration["option_otm_activity_strength"] = 1.0
    agent.configuration["option_otm_size_strength"] = 1.0
    agent.act()
    assert market.orders == []


def test_sparse_series_still_has_one_contract_per_agent_daily_cap(monkeypatch):
    _stub_random(monkeypatch, first=0.0, second=0.0)
    market = Market()
    agent = NoiseFixture(market, 2.0)
    agent.act()
    agent.act()
    assert len(market.orders) == 1
    assert market.orders[0].quantity == 1
    assert agent.option_daily_orders[7] == 1


def test_above_sparse_threshold_allows_multiple_arrivals(monkeypatch):
    _stub_random(monkeypatch, first=0.0, second=0.0)
    market = Market()
    agent = NoiseFixture(market, 2.2)
    agent.act()
    agent.act()
    assert len(market.orders) == 2
    assert all(order.quantity == 1 for order in market.orders)
    assert agent.option_daily_orders[7] == 2
