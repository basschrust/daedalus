"""The public strategy contract has exactly one decision entry point."""

import inspect

import pytest

from marketsim.agent import (
    Agent,
    HBLAgent,
    IndexFuturesArbitrageAgent,
    MMZOHAgent,
    MomentumAgent,
    NoiseAgent,
    OptionMMZOHAgent,
    PassiveAgent,
    RelativeMomentumAgent,
    SpoofingAgent,
    WashTradingAgent,
    ZIAgentNotInformed,
)
from marketsim.agent.regime_trader import RegimeTraderAgent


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
