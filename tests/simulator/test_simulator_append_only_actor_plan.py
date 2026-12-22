"""Exercise the real Simulator construction and registration with small actors."""

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.simulator import simulator as simulator_module
from marketsim.simulator.simulator import Simulator
from marketsim.utils.distributed_ids import StableIdPlan, agent_actor_key, market_actor_key
from marketsim.utils.id_generator import id_generator
from marketsim.utils.seed import derive_seed, philox_rng


class Market:
    def __init__(self, *, kind, name=None, historical_ohlcv=None, **kwargs):
        self.asset_id = id_generator.next_market()
        self.child_ids = id_generator.child_ids_for(self.asset_id)
        self.name = name
        self.short_name = name
        self.instrument_class = kind
        self.is_tradable = kind != "index"
        self.status = "active"
        self.currency = "PLN"
        self.last_traded_price = Decimal(100)
        self.simulation_dates = None
        self.historical_ohlcv = historical_ohlcv
        self.agents = {}
        self.underlying = kwargs.get("underlying")
        self.components = kwargs.get("components", {})
        self.strike = kwargs.get("derivatives_config", {}).get("strike")

    def register_participant(self, *, agent_id: int, group: str) -> None:
        self.agents[agent_id] = RegisteredParticipant(agent_id=agent_id, group=group)


class Agent:
    def __init__(self, *, markets, configuration, group, **kwargs):
        self.agent_id = id_generator.next_agent()
        self.order_ids = id_generator.root_ids_for(self.agent_id)
        self.markets = {market.asset_id: market for market in markets}
        self.market_knowledge = {}
        self.configuration = configuration
        self.group = group

    def get_id(self):
        return self.agent_id

    def bind_market_lifecycle(self, *, views: dict) -> None:
        self.markets = {asset_id: views[asset_id] for asset_id in self.markets}


@pytest.fixture
def lightweight(monkeypatch):
    monkeypatch.setattr(simulator_module, "create_repository", lambda **kw: Mock())
    for symbol in ("Stock", "Index", "Future", "Option"):
        monkeypatch.setattr(
            simulator_module, symbol, lambda kind=symbol.lower(), **kw: Market(kind=kind, **kw)
        )
    for symbol in ("NoiseAgent", "MMZOHAgent", "OptionMMZOHAgent", "WashTradingAgent"):
        monkeypatch.setattr(simulator_module, symbol, Agent)
    monkeypatch.setattr(simulator_module, "FXRateProvider", lambda: SimpleNamespace())
    monkeypatch.setattr(simulator_module, "VolumeRegime", lambda **kw: SimpleNamespace())


def _group(number, *, cls="NoiseAgent", classes=None):
    result = {
        "agent_class": cls,
        "number": number,
        "config": {"stock_coverage_fraction": 1.0, "min_noise_agents_per_stock": 1},
    }
    if classes is not None:
        result["instrument_classes"] = classes
    return result


def test_real_simulator_preserves_dense_ids_and_skips_empty_groups(tmp_path, lightweight):
    markets = {"PKO": {"name": "PKO", "agent_groups": {"local": _group(1)}}, "PZU": {"name": "PZU"}}
    groups = {"no_options": _group(2, classes=["option"]), "noise": _group(99)}
    left = Simulator(sim_time=1, markets=markets, agents=groups, output_dir=tmp_path / "a")
    right = Simulator(
        sim_time=1,
        markets=markets,
        agents={**groups, "manipulator": _group(1, cls="WashTradingAgent")},
        output_dir=tmp_path / "b",
    )
    assert list(left.markets) == list(right.markets) == [0, 1]
    assert list(left.agents) == list(range(100))
    assert list(right.agents) == list(range(101))
    left_plan = StableIdPlan.read(tmp_path / "a" / "actor_id_plan.json")
    right_plan = StableIdPlan.read(tmp_path / "b" / "actor_id_plan.json")
    right_plan.require_extension_of(left_plan)
    assert left_plan.id_for("agent", agent_actor_key("local", 0, market_name="PKO")) == 0
    assert right_plan.id_for("agent", agent_actor_key("manipulator", 0)) == 100
    for i, a in left.agents.items():
        b = right.agents[i]
        assert a.actor_key == b.actor_key
        assert a.order_ids.next_root() == b.order_ids.next_root()
        assert a.rng.random() == b.rng.random() == philox_rng(derive_seed(67, "agent", i)).random()


def test_market_local_option_groups_use_actual_strike_keys(tmp_path, lightweight):
    markets = {
        "PKO": {"name": "PKO"},
        "SERIES": {
            "name": "SERIES",
            "instrument_class": "option",
            "derivatives_config": {"underlying": "PKO", "strikes": [100, 120]},
            "agent_groups": {"mm": _group(1, cls="OptionMMZOHAgent")},
        },
    }
    sim = Simulator(sim_time=1, markets=markets, output_dir=tmp_path)
    assert list(sim.markets) == [0, 1, 2]
    assert list(sim.agents) == [0, 1]
    for asset_id, strike in enumerate([100, 120], start=1):
        key = market_actor_key("SERIES", strike=strike)
        assert sim.markets[asset_id].actor_key == key
        assert sim.agents[asset_id - 1].actor_key == agent_actor_key("mm", 0, market_key=key)
    assert "strike" not in markets["SERIES"]["derivatives_config"]


def test_runtime_new_group_appends_and_updates_audit_file(tmp_path, lightweight):
    sim = Simulator(
        sim_time=1,
        markets={"PKO": {"name": "PKO"}},
        agents={"noise": _group(2)},
        output_dir=tmp_path,
    )
    original = StableIdPlan.read(tmp_path / "actor_id_plan.json")
    sim.create_agents(agent_group=_group(1, cls="WashTradingAgent"), group_name="new")
    extended = StableIdPlan.read(tmp_path / "actor_id_plan.json")
    extended.require_extension_of(original)
    assert list(sim.agents) == [0, 1, 2]
    with pytest.raises(ValueError, match="previously declared agent group"):
        sim.create_agents(agent_group=_group(3), group_name="noise")
