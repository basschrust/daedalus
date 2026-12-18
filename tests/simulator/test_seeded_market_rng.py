"""Independent, deterministic RNG domains for market activity and order shuffling."""

import random
from unittest.mock import MagicMock

from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.volume_regime import VolumeRegime
from marketsim.simulator.simulator import Simulator
from marketsim.utils.seed import derive_seed
from marketsim.utils.session_phases import SessionContext, SessionPhase


class _Market:
    """Independent stock venue implementing the session-opening hooks."""

    instrument_class = "stock"

    def __init__(self, symbol: str) -> None:
        self.short_name = symbol
        self.event_queue = None

    def initialize_session(self) -> None:
        SessionContext.require(SessionPhase.INSTRUMENT_INITIALIZATION)
        self.event_queue = EventQueue()

    def prepare_session_reference_data(self) -> None:
        SessionContext.require(SessionPhase.REFERENCE_DATA)
        assert self.event_queue is not None


def _queues(root_seed, day=0, reverse=False):
    simulator = Simulator.__new__(Simulator)
    simulator.seed = root_seed
    simulator.logger = MagicMock()
    markets = [_Market("STOCK_A"), _Market("STOCK_B")]
    if reverse:
        markets.reverse()
    simulator.markets = {index + 1: market for index, market in enumerate(markets)}
    simulator.agents = {}
    simulator.sod(day)
    return {market.short_name: market.event_queue.rand.getstate() for market in markets}


def test_event_queue_streams_repeat_with_same_root_seed():
    assert _queues(1234) == _queues(1234)


def test_event_queue_streams_differ_between_root_seeds_and_days():
    assert _queues(1234) != _queues(1235)
    assert _queues(1234, day=0) != _queues(1234, day=1)


def test_event_queue_streams_do_not_depend_on_market_creation_order():
    assert _queues(1234) == _queues(1234, reverse=True)


def test_event_queue_streams_are_distinct_between_markets():
    queues = _queues(1234)
    assert queues["STOCK_A"] != queues["STOCK_B"]


def test_event_queue_shuffle_is_independent_of_global_random_draws():
    random.seed(23)
    left = _queues(1234)
    for _ in range(500):
        random.random()
    right = _queues(1234)
    assert left == right


def test_volume_regime_is_repeatable_and_changes_with_root_seed():
    def factors(seed):
        regime = VolumeRegime(seed=derive_seed(seed, "volume_regime", "shared"))
        return tuple(regime.factor(day, 101) for day in range(12))

    assert factors(81) == factors(81)
    assert factors(81) != factors(82)
