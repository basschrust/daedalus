"""Regression: option MM must have quote capacity even with zero observed fills."""

from types import SimpleNamespace

import pandas as pd
import pytest

from marketsim.agent.helpers.mm_instrument_limits import InstrumentLimitMixin


class Dummy(InstrumentLimitMixin):
    futures_position = {}
    position = {1: 0}


@pytest.mark.parametrize("observed", [0, None])
def test_options_have_controlled_quoting_capacity(*, observed) -> None:
    history = None if observed is None else pd.DataFrame({"volume": [0, 0, 0]})
    market = SimpleNamespace(
        asset_id=1,
        name="OW20X",
        instrument_class="option",
        is_tradable=True,
        historical_ohlcv=history,
    )
    agent = Dummy()
    agent.initialize_instrument_limits(
        {1: market},
        {
            "K": 3,
            "q_max": 300,
            "option_quote_untraded": True,
            "option_untraded_inventory_limit": 30,
            "option_untraded_daily_volume_limit": 60,
        },
    )
    assert agent.limited_quote_sizes(1, 2, 3) == (2, 2)
    agent.daily_executed_volume_by_asset[1] = agent.daily_volume_limit_by_asset[1]
    assert agent.limited_quote_sizes(1, 2, 3) == (0, 0)


def test_zero_volume_equity_remains_blocked() -> None:
    market = SimpleNamespace(
        asset_id=1,
        name="MAN.WA",
        instrument_class="stock",
        is_tradable=True,
        historical_ohlcv=pd.DataFrame({"volume": [0, 0]}),
    )
    agent = Dummy()
    agent.initialize_instrument_limits(
        {1: market}, {"K": 3, "q_max": 300, "option_quote_untraded": True}
    )
    assert agent.limited_quote_sizes(1, 2, 3) == (0, 0)


def test_option_zero_volume_requires_explicit_permission() -> None:
    market = SimpleNamespace(
        asset_id=1,
        name="OW20X",
        instrument_class="option",
        is_tradable=True,
        historical_ohlcv=pd.DataFrame({"volume": [0]}),
    )
    agent = Dummy()
    agent.initialize_instrument_limits({1: market}, {"K": 3, "q_max": 300})
    assert agent.limited_quote_sizes(1, 2, 3) == (0, 0)
