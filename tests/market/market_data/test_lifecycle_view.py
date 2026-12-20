"""Lifecycle publications are detached from both venue and participant objects."""

import pickle
from dataclasses import FrozenInstanceError, replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import (
    InstrumentLifecycleView,
    MarketClosingMetrics,
    RegisteredParticipant,
)


def test_lifecycle_snapshot_is_immutable_and_does_not_alias_history() -> None:
    history = pd.DataFrame({"close": [100.0], "volume": [20]})
    market = SimpleNamespace(
        asset_id=7,
        instrument_class="stock",
        name="Stock",
        short_name="STK",
        currency="PLN",
        symbol="STK",
        is_tradable=True,
        status="active",
        last_traded_price=Decimal(100),
        simulation_dates=[date(2026, 12, 18)],
        historical_ohlcv=history,
        completed_daily_closes=[99.0],
    )
    views = InstrumentLifecycleView.capture(markets={7: market})
    old = views[7]
    public_copy = old.historical_ohlcv
    public_copy.loc[0, "close"] = 1
    history.loc[0, "close"] = 2
    market.last_traded_price = Decimal(101)
    market.completed_daily_closes.append(101.0)
    market.traded_prices_df = pd.DataFrame({"close": [101.0], "volume": [5]})
    refreshed = InstrumentLifecycleView.capture(
        markets={7: market}, previous=views, completed=True
    )[7]
    assert old.last_traded_price == Decimal(100)
    assert old.historical_ohlcv.loc[0, "close"] == 100
    assert old.completed_daily_closes == (99.0,)
    assert refreshed.last_traded_price == Decimal(101)
    assert refreshed.completed_daily_closes == (99.0, 101.0)
    assert refreshed.traded_prices_df.loc[0, "close"] == 101
    with pytest.raises(FrozenInstanceError):
        old.status = "expired"
    assert pickle.loads(pickle.dumps(refreshed)) == refreshed


def test_registration_and_closing_metrics_keep_only_detached_values() -> None:
    market = object.__new__(Security)
    market.asset_id = 7
    market.current_day = 0
    market.instrument_class = "future"
    market.agents = {}
    market.agent_groups = set()
    market.logger = Mock()
    market.register_participant(agent_id=1, group="maker")
    market.register_participant(agent_id=2, group="noise")
    assert market.agents == {
        1: RegisteredParticipant(agent_id=1, group="maker"),
        2: RegisteredParticipant(agent_id=2, group="noise"),
    }
    assert not hasattr(market, "add_agents")
    with pytest.raises(RuntimeError, match="must be published"):
        market.derivative_open_interest_row(day=0)
    with pytest.raises(ValueError, match="already registered"):
        market.register_participant(agent_id=1, group="maker")
    agents = {
        1: SimpleNamespace(
            group="maker",
            futures_position={7: 3},
            q_max_by_asset={7: 5},
            daily_executed_volume_by_asset={7: 3},
            daily_volume_limit_by_asset={7: 10},
            blocked_quote_calls_by_asset={7: 1},
        ),
        2: SimpleNamespace(group="noise", futures_position={7: -3}),
    }
    metrics = MarketClosingMetrics.capture(
        asset_id=7,
        day=0,
        instrument_class="future",
        participants=agents,
    )
    market.publish_participant_metrics(metrics=metrics)
    agents[1].futures_position[7] = 100
    assert market.derivative_open_interest_row(day=0)["open_interest"] == 3
    assert metrics.executed_volume == 3
    assert metrics.inventory_limit == 5
    assert metrics.daily_volume_limit == 10
    assert metrics.blocked_quote_calls == 1
    assert metrics.maker_groups == frozenset({"maker"})
    assert not hasattr(metrics, "participants")


def test_closing_requires_current_metrics_before_any_persistence(tmp_path: Path) -> None:
    repository = Mock()
    market = Security(repository=repository, output_dir=tmp_path)
    market.sod()
    market.close_session()
    repository.reset_mock()

    # Even a venue without participants requires an explicit empty aggregate.
    with pytest.raises(RuntimeError, match="must be published"):
        market.persist_eod()
    assert market.current_day == 0
    assert market.eod_status == "closing"
    assert repository.mock_calls == []

    metrics = MarketClosingMetrics.capture(
        asset_id=market.asset_id, day=0, instrument_class="stock", participants={}
    )
    with pytest.raises(ValueError, match="venue/session/membership"):
        market.publish_participant_metrics(metrics=replace(metrics, day=1))
    with pytest.raises(ValueError, match="venue/session/membership"):
        market.publish_participant_metrics(metrics=replace(metrics, participant_ids=(99,)))
    market.publish_participant_metrics(metrics=metrics)

    # A change in registry after publication cannot reuse a stale aggregate.
    market.register_participant(agent_id=1, group="test")
    with pytest.raises(ValueError, match="venue/session/membership"):
        market.persist_eod()
    assert market.current_day == 0
    assert market.eod_status == "closing"
    assert repository.mock_calls == []
