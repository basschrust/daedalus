"""Verify EoD option and agent scenario Greeks are transactionally persisted."""

from types import SimpleNamespace

import duckdb
import pytest

from marketsim.database.risk.scenario_greeks_queries import (
    ensure_scenario_greek_tables,
    load_scenario_greek_history,
    persist_scenario_greek_results,
)
from marketsim.risk.eod_greeks import write_eod_greeks


class GreeksRepository:
    def __init__(self, connection):
        self.connection = connection
        self.existing_greeks = []

    def load_greek_sigmas(self, _calibration_id):
        return [("WIG20", 0.2)]

    def ensure_greek_tables(self):
        pass

    def save_greek_inputs(self, *_):
        pass

    def save_eod_greek_results(self, _day, _id, options, agents):
        self.existing_greeks.append((options, agents))


def test_greeks_store_shocked_and_shadow_values_per_agent(tmp_path):
    db_path = tmp_path / "daedalus.duckdb"
    with duckdb.connect(str(db_path)) as connection:
        repo = GreeksRepository(connection)
        underlying = SimpleNamespace(
            asset_id=1, symbol="WIG20", last_traded_price=4000, currency="PLN"
        )
        option = SimpleNamespace(
            asset_id=3,
            instrument_class="option",
            underlying=underlying,
            strike=3900,
            option_side="PUT",
            expiration=60,
            multiplier=10,
            currency="PLN",
        )
        simulator = SimpleNamespace(
            markets={3: option},
            agents={1: SimpleNamespace(agent_id=1, position={3: -2})},
            repository=repo,
        )
        config = {
            "calibration_id": "CAL",
            "short_rates": {"PLN": 0},
            "dividend_yields": {"WIG20": 0},
        }
        write_eod_greeks(simulator, 0, config)
        # Repeated EoD write from a checkpoint is idempotent.
        write_eod_greeks(simulator, 0, config)
    options, agents = load_scenario_greek_history(db_path=db_path)
    assert len(options) == 9
    assert len(agents) == 9
    assert set(options.calibration_id) == {"CAL"}
    for _, row in options.iterrows():
        matching = agents.loc[agents.shock_pct == row.shock_pct].iloc[0]
        assert matching.shadow_gamma_equivalent == pytest.approx(-20 * row.shadow_gamma)
        assert matching.shocked_gamma_equivalent == pytest.approx(-20 * row.shocked_gamma)
        assert matching.scenario_pnl_equivalent == pytest.approx(-20 * row.price_change)
    zero = options.loc[options.shock_pct == 0].iloc[0]
    assert zero.shadow_gamma == pytest.approx(zero.base_gamma)
    assert zero.shocked_gamma == pytest.approx(zero.base_gamma)
    assert repo.existing_greeks[-1][0][0][5] == pytest.approx(zero.base_gamma)


def test_scenario_tables_allow_empty_agent_positions(tmp_path):
    db = tmp_path / "daedalus.duckdb"
    with duckdb.connect(str(db)) as connection:
        repo = GreeksRepository(connection)
        ensure_scenario_greek_tables(repository=repo)
        persist_scenario_greek_results(
            repository=repo, day=0, calibration_id="CAL", option_rows=[], agent_rows=[]
        )
    options, agents = load_scenario_greek_history(db_path=db)
    assert options.empty and agents.empty


def test_old_run_without_scenario_tables_is_ignored(tmp_path):
    db = tmp_path / "daedalus.duckdb"
    with duckdb.connect(str(db)) as connection:
        connection.execute("CREATE TABLE old_greeks(day INTEGER)")
    options, agents = load_scenario_greek_history(db_path=db)
    assert options.empty and agents.empty
