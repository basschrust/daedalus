"""The public strategy contract has exactly one decision entry point."""

import inspect

import pytest

from marketsim.agent.agent import Agent
from marketsim.agent.arbitrageur import IndexFuturesArbitrageAgent
from marketsim.agent.hbl_agent import HBLAgent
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


def test_action_is_an_abstract_keyword_only_contract():
    assert Agent.take_action.__isabstractmethod__
    signature = inspect.signature(Agent.take_action)
    assert tuple(signature.parameters) == ("self", "market_views", "participant_view", "gateway")
    for name in ("market_views", "participant_view", "gateway"):
        parameter = signature.parameters[name]
        assert parameter.kind == inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty
    assert not hasattr(Agent, "decide_with_gateway")


@pytest.mark.parametrize(
    "agent_type",
    [
        HBLAgent,
        IndexFuturesArbitrageAgent,
        MMZOHAgent,
        MomentumAgent,
        NoiseAgent,
        OptionMMZOHAgent,
        PassiveAgent,
        RegimeTraderAgent,
        RelativeMomentumAgent,
        SpoofingAgent,
        WashTradingAgent,
        ZIAgentNotInformed,
    ],
)
def test_concrete_agents_expose_only_the_managed_signature(agent_type):
    signature = inspect.signature(agent_type.take_action)
    assert signature == inspect.signature(Agent.take_action)
    assert not hasattr(agent_type, "decide_with_gateway")
    actor = object.__new__(agent_type)
    with pytest.raises(TypeError):
        actor.take_action(current_time=0)
