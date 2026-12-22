"""Causal dependency publication, independent of exchange completion order."""

from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

from marketsim.market.fourheap import Order
from marketsim.market.instruments.index import Index
from marketsim.market.market_data.price_publication import MarketPricePublisher
from marketsim.market.price import Price
from marketsim.simulator.simulator import Simulator
from marketsim.utils.tick_phases import TickContext, TickController, TickPhase


def scenario(*, output_dir: Path) -> Simulator:
    def option(underlying: str, *, strike: int, expiry: int, side: str = "CALL") -> dict:
        return {
            "instrument_class": "option",
            "market_type": "continuous",
            "derivatives_config": {
                "underlying": underlying,
                "strike": strike,
                "expiration": expiry,
                "option_side": side,
                "volatility_source": "fixed",
                "multiplier": 10,
            },
        }

    return Simulator(
        sim_time=3,
        days=2,
        seed=67,
        output_dir=output_dir,
        lob_plot_interval=100,
        markets={
            "A": {"reference_price": 100, "market_type": "continuous"},
            "B": {"reference_price": 200, "market_type": "continuous"},
            "I": {
                "instrument_class": "index",
                "base_index_level": 4000,
                "components": [
                    {"security": "A", "weight": 0.6, "base_price": 100},
                    {"security": "B", "weight": 0.4, "base_price": 200},
                ],
            },
            "I2": {
                "instrument_class": "index",
                "components": [{"security": "I", "weight": 0.5}, {"security": "A", "weight": 0.5}],
            },
            "F": {
                "instrument_class": "future",
                "underlying": "I",
                "expiration": 4,
                "margin_rate": 0.1,
                "multiplier": 20,
            },
            "C": option("I", strike=3950, expiry=5),
            "P": option("I", strike=4100, expiry=0, side="PUT"),
            "CF": option("F", strike=4000, expiry=5),
            "C2": option("I2", strike=2000, expiry=5),
        },
        agents={
            "passive": {
                "agent_class": "PassiveAgent",
                "number": 2,
                "config": {"initial_cash": {"PLN": 1000000}},
            }
        },
    )


def run_dependencies(
    *, root: Path, reverse: bool, monkeypatch: pytest.MonkeyPatch, workers: int = 1
) -> dict:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", str(workers))
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    sim = scenario(output_dir=root)
    market = {name: sim.markets[identity] for name, identity in sim.market_map.items()}
    i, i2, f, c, p, cf, c2 = (market[name] for name in ("I", "I2", "F", "C", "P", "CF", "C2"))
    snapshots = []
    counters = {name: [] for name in ("I", "I2", "F", "C", "P", "CF", "C2")}

    # Verify inputs used in the actual model calls, not merely final prices.
    for name in counters:
        venue = market[name]
        method = (
            "calculate_value"
            if venue.instrument_class == "index"
            else "calculate_theoretical_value"
            if venue.instrument_class == "future"
            else "get_theoretical_price"
        )
        original = getattr(venue, method)

        def observe(*args, original=original, name=name, **kwargs):
            context = TickContext.current()
            if context is not None:
                assert context.phase is TickPhase.PUBLICATION
                counters[name].append((context.day, context.tick, kwargs.get("spot_override")))
            return original(*args, **kwargs)

        monkeypatch.setattr(venue, method, observe)

    def dispatch(*, controller: TickController, observations, tick: int, public_views) -> None:
        expected_index = Price(4000 if sim.day == 0 and tick == 0 else 4160)
        assert public_views[i.asset_id].last_traded_price == expected_index
        assert i.last_traded_price == expected_index
        for name in ("F", "C", "CF", "C2"):
            venue = market[name]
            assert public_views[venue.asset_id].theoretical_price == Decimal(
                str(venue.traded_prices[max(0, tick - 1)]["theoretical"])
            )
        snapshots.append(public_views)
        with pytest.raises(RuntimeError, match="requires PUBLICATION"):
            Index.calculate_value(i)
        with pytest.raises(RuntimeError, match="requires PUBLICATION"):
            i.publish_tick_mark(prices={}, tick=tick)
        with pytest.raises(RuntimeError, match="requires PUBLICATION"):
            MarketPricePublisher.publish(markets=sim.markets, order=tuple(sim.markets), tick=tick)
        if sim.day != 0 or tick != 0:
            return
        # All three markets receive orders before any execution, as does a
        # derivative with a price deliberately unrelated to its model value.
        for name, price in (("A", 110), ("B", 190), ("F", 4190), ("C", 77)):
            venue = market[name]
            for actor_id, side in zip(venue.agents, (1, -1), strict=True):
                actor = sim.agents[actor_id]
                with controller.actor(actor_id):
                    venue.add_orders(
                        [
                            Order(
                                order_id=actor.next_order_id(),
                                agent_id=actor_id,
                                asset_id=venue.asset_id,
                                day=sim.day,
                                time=tick,
                                order_type=side,
                                price=Price(price),
                                quantity=1,
                            )
                        ]
                    )

    monkeypatch.setattr(sim, "_dispatch_decisions", dispatch)
    try:
        for day in range(2):
            sim.sod(day=day)
            if reverse:
                sim.markets = dict(reversed(list(sim.markets.items())))
            for tick in range(sim.sim_time):
                sim.step()
                assert i.last_traded_price == Price(4160)
                assert i2.last_traded_price == Price(2135)
                assert f.last_traded_price == Price(4190)
                if day == 0:
                    assert c.last_traded_price == Price(77)
                    assert p.traded_prices[tick]["volume"] == 0
                    assert p.traded_prices[tick]["theoretical"] == p.get_theoretical_price(
                        as_of_day=day, spot_override=Price(4160)
                    )
                assert cf.traded_prices[tick]["volume"] == 0
                assert cf.traded_prices[tick]["theoretical"] == cf.get_theoretical_price(
                    as_of_day=day, spot_override=Price(4190)
                )
                assert c2.traded_prices[tick]["theoretical"] == c2.get_theoretical_price(
                    as_of_day=day, spot_override=Price(2135)
                )
                assert f.traded_prices[tick]["theoretical"] == f.calculate_theoretical_value(
                    day_override=day, spot_override=Price(4160)
                )
                assert c.traded_prices[tick]["theoretical"] == c.get_theoretical_price(
                    as_of_day=day, spot_override=Price(4160)
                )
            sim.eod(day=day)
            assert p.status == "expired"
        # The old frozen view survived later publication, another day and expiry.
        assert snapshots[0][i.asset_id].last_traded_price == Decimal(4000)
        assert snapshots[1][i.asset_id].last_traded_price == Decimal(4160)
        assert len(counters["I"]) == len(counters["I2"]) == 6
        for name in ("F", "C", "CF", "C2"):
            assert len(counters[name]) == 6
        assert len(counters["P"]) == 3
        assert all(spot == Decimal(4160) for _, _, spot in counters["F"] + counters["C"])
        assert all(spot == Decimal(4190) for _, _, spot in counters["CF"])
        connection = sim.repository.connection
        index_rows = connection.execute("""
            SELECT day, time_tick, index_id, open, high, low, close FROM market_index_values
            ORDER BY day, time_tick, index_id
        """).fetchall()
        assert len(index_rows) == 12  # two indices, three ticks, two sessions
        assert all(row[-1] == (4160 if row[2] == i.asset_id else 2135) for row in index_rows)
        assert index_rows[0][3:] == (4000, 4160, 4000, 4160)
        assert connection.execute("SELECT count(*) FROM eod_index_values").fetchone()[0] == 4
        assert (
            connection.execute("SELECT exercise_price FROM market_option_expiration").fetchone()[0]
            == 4160
        )
        assert (
            connection.execute(
                """
            SELECT count(*) FROM market_prices WHERE asset_id IN (?, ?, ?) AND theoretical IS NULL
        """,
                [f.asset_id, c.asset_id, cf.asset_id],
            ).fetchone()[0]
            == 0
        )
        return {
            "index": index_rows,
            "derivatives": connection.execute(
                """
                SELECT day, time_tick, asset_id, close, volume, theoretical FROM market_prices
                WHERE asset_id IN (?, ?, ?, ?, ?) ORDER BY day, time_tick, asset_id
            """,
                [f.asset_id, c.asset_id, p.asset_id, cf.asset_id, c2.asset_id],
            ).fetchall(),
            "eod": connection.execute(
                "SELECT * FROM eod_index_values ORDER BY day, index_id"
            ).fetchall(),
        }
    finally:
        sim._close_workers()
        sim.repository.connection.close()


def test_dependency_publication_independent_of_market_execution_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run_dependencies(
        root=tmp_path / "forward", reverse=False, monkeypatch=monkeypatch
    ) == run_dependencies(root=tmp_path / "reverse", reverse=True, monkeypatch=monkeypatch)


def test_parallel_publication_preserves_dependency_marks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run_dependencies(
        root=tmp_path / "serial", reverse=False, monkeypatch=monkeypatch
    ) == run_dependencies(
        root=tmp_path / "parallel", reverse=True, workers=3, monkeypatch=monkeypatch
    )


def test_execution_input_does_not_count_as_completed_matching() -> None:
    controller = TickController(day=0, tick=0, asset_ids=(1, 2))
    for phase in (TickPhase.PREPARATION, TickPhase.DECISION, TickPhase.SEAL):
        with controller.phase(phase):
            pass
    for identity in (1, 2):
        with controller.execution_input(asset_id=identity):
            assert TickContext.current().asset_id == identity
    with pytest.raises(RuntimeError, match="every sealed market"):
        with controller.phase(TickPhase.PUBLICATION):
            pass
    for identity in (1, 2):
        with controller.phase(TickPhase.EXECUTION, asset_id=identity):
            pass
    with controller.phase(TickPhase.PUBLICATION):
        pass


def test_publication_requires_all_sealed_markets_and_cannot_reenter_execution() -> None:
    controller = TickController(day=0, tick=0, asset_ids=(1, 2))
    for phase in (TickPhase.PREPARATION, TickPhase.DECISION, TickPhase.SEAL):
        with controller.phase(phase):
            pass
    with controller.phase(TickPhase.EXECUTION, asset_id=2):
        pass
    with pytest.raises(RuntimeError, match="every sealed market"):
        with controller.phase(TickPhase.PUBLICATION):
            pass
    with pytest.raises(RuntimeError, match="Invalid tick transition"):
        with controller.phase(TickPhase.SETTLEMENT, asset_id=2):
            pass
    with controller.phase(TickPhase.EXECUTION, asset_id=1):
        pass
    with controller.phase(TickPhase.PUBLICATION):
        pass
    with pytest.raises(RuntimeError, match="Invalid tick transition"):
        with controller.phase(TickPhase.EXECUTION, asset_id=1):
            pass
    for identity in (2, 1):
        with controller.phase(TickPhase.SETTLEMENT, asset_id=identity):
            pass
    assert not controller.completed
    with controller.phase(TickPhase.VALUATION):
        assert not controller.completed
    assert controller.completed


def test_missing_or_stale_mark_rejected() -> None:
    market = Mock(status="active", instrument_class="option", asset_id=7)
    market._published_mark_clock = (0, 2)
    market.traded_prices = {2: {"theoretical": 0}}
    MarketPricePublisher.require_completed(markets={7: market}, day=0, tick=2)
    with pytest.raises(RuntimeError, match="Missing completed mark"):
        MarketPricePublisher.require_completed(markets={7: market}, day=0, tick=3)
    market.traded_prices[2].clear()
    with pytest.raises(RuntimeError, match="Missing theoretical value"):
        MarketPricePublisher.require_completed(markets={7: market}, day=0, tick=2)


def test_mismatched_index_bar_rejected() -> None:
    market = Mock(status="active", instrument_class="index", asset_id=7)
    market._published_mark_clock = (0, 3)
    market.last_traded_price = Price(100)
    market.traded_prices = {3: {"close": Price(101)}}
    with pytest.raises(RuntimeError, match="Index close disagrees"):
        MarketPricePublisher.require_completed(markets={7: market}, day=0, tick=3)
