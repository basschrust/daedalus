"""Risk parity is independent of trading hashes and physical insertion order."""

from contextlib import closing
from datetime import date
from hashlib import sha256
from math import inf, nextafter
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import duckdb
import pytest

from marketsim.database.connectors.duckdb_storage import Repository
from marketsim.database.risk.performance_store import PerformanceStore
from marketsim.database.risk.risk_queries import ensure_daily_calibration_tables
from marketsim.database.risk.scenario_greeks_queries import ensure_scenario_greek_tables
from marketsim.database.risk_replay import RISK_TABLES, RiskReplay
from marketsim.risk.spot_shock_greeks import SPOT_SHOCK_PCTS

CONFIG = {
    "risk_var": {"enabled": True, "confidence_levels": [0.95, 0.99], "horizons_days": [1, 5]},
    "risk_greeks": {
        "enabled": True,
        "calibration_id": "initial",
        "short_rates": {"PLN": 0.04},
        "dividend_yields": {"I": 0.0},
    },
}


@pytest.fixture(scope="module")
def risk_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Populate real repository layouts once, including the nine-shock grid."""
    directory = tmp_path_factory.mktemp("risk_seed")
    repo = Repository(output_dir=directory)
    conn = repo.connection
    try:
        ensure_daily_calibration_tables(repo)
        repo.ensure_greek_tables()
        ensure_scenario_greek_tables(repository=repo)
        PerformanceStore(repo).prepare()
        conn.execute(
            "INSERT INTO securities_definition (asset_id, instrument_class, name) "
            "VALUES (0, 'stock', 'A'), (2, 'option', 'O')"
        )
        conn.execute("INSERT INTO securities_indices VALUES (1, 'I', 'I')")
        conn.execute(
            "INSERT INTO eod_agent_positions (day, agent_id, asset_id, position) VALUES (0, 0, 2, 2)"
        )
        for day, ident in ((-1, "initial"), (0, "day0")):
            repo.publish_risk_calibration(
                ident,
                [(ident, "A", 0.001, 0.02), (ident, "I", 0.002, 0.01)],
                [(ident, "A", "I", 0.0001)],
                day=day,
                as_of_date=date(2026, 1, 2 + day),
                first_session=date(2025, 12, 1),
                observations=20,
                lookback_sessions=21,
                source="IKAROS" if day == -1 else "SIMULATED",
            )
        repo.save_greek_inputs("initial", {"PLN": 0.04}, {"I": 0.0}, {"I": 0.16})
        repo.save_eod_greek_results(
            0,
            "initial",
            [(0, 2, 1, "BLACK_SCHOLES", 0.5, 0.1, 0.1, 0.1, 0.1, 10.0, "initial")],
            [(0, 0, 2, 1, 2, 0.5, 10.0, 10.0, "initial", 2.0, 2.0, 2.0, 2.0)],
        )
        for shock in SPOT_SHOCK_PCTS:
            conn.execute(
                "INSERT INTO eod_option_scenario_greeks VALUES "
                "(0, 2, 1, 'initial', ?, 100, 100, 0.16, 0.5, 0.1, 0.5, 0.1, 0.1, 0, 0, 10, 'BLACK_SCHOLES')",
                (shock,),
            )
            conn.execute(
                "INSERT INTO eod_agent_option_scenario_greeks VALUES "
                "(0, 0, 2, 1, 'initial', ?, 2, 10, 2, 2, 0, 0)",
                (shock,),
            )
        for agent in range(2):
            for method in ("parametric", "historical", "montecarlo"):
                for horizon in CONFIG["risk_var"]["horizons_days"]:
                    for confidence in CONFIG["risk_var"]["confidence_levels"]:
                        conn.execute(
                            f"INSERT INTO eod_agent_var_{method} VALUES "
                            "(0, ?, ?, ?, 50, 10000, 'PLN', 100, 0, 'day0')",
                            (agent, confidence, horizon),
                        )
            conn.execute(
                "INSERT INTO eod_agent_performance (day, agent_id, equity, status) "
                "VALUES (0, ?, 10000, 'FIRST_EOD')",
                (agent,),
            )
            for basis in ("APL", "HPL"):
                conn.execute(
                    "INSERT INTO eod_agent_performance_metrics "
                    "(day, agent_id, pnl_basis, observations, benchmark_observations, status) "
                    "VALUES (0, ?, ?, 0, 0, 'INSUFFICIENT_HISTORY')",
                    (agent, basis),
                )
    finally:
        conn.close()
    return directory / "daedalus.duckdb"


@pytest.fixture
def risk_files(tmp_path: Path, risk_seed: Path) -> tuple[Path, Path]:
    # Each test owns its two writable files; the seed remains immutable.
    paths = (tmp_path / "baseline.duckdb", tmp_path / "candidate.duckdb")
    for path in paths:
        copyfile(risk_seed, path)
    return paths


def compare(paths: tuple[Path, Path], *, candidate_agents: int = 2):
    with (
        closing(duckdb.connect(str(paths[0]), read_only=True)) as left,
        closing(duckdb.connect(str(paths[1]), read_only=True)) as right,
    ):
        return RiskReplay.compare(
            left,
            right,
            config=CONFIG,
            days=1,
            original_agents=2,
            candidate_agents=candidate_agents,
        )


@pytest.mark.parametrize(
    ("table", "column", "value"),
    [
        ("risk_l2_instrument_statistics", "daily_sigma", 0.03),
        ("risk_l2_pair_statistics", "covariance_daily", 0.0002),
        ("risk_calibration_history", "observations", 19),
        ("risk_greeks_short_rates", "annual_rate", 0.05),
        ("risk_greeks_dividend_yields", "annual_yield", 0.01),
        ("risk_greeks_volatilities", "annual_sigma", 0.17),
        ("eod_agent_var_parametric", "var_amount", nextafter(50.0, inf)),
        ("eod_agent_var_historical", "covered_exposure", 99),
        ("eod_agent_var_montecarlo", "excluded_exposure", 1),
        ("eod_option_greeks", "gamma", 0.2),
        ("eod_agent_option_greeks", "gamma_equivalent", 3.0),
        ("eod_option_scenario_greeks", "shadow_gamma", 0.2),
        ("eod_agent_option_scenario_greeks", "scenario_pnl_equivalent", 1.0),
        ("eod_agent_performance", "apl", 0.0),
        ("eod_agent_performance_metrics", "sharpe", 0.0),
    ],
)
def test_each_risk_table_detects_changed_values(
    risk_files: tuple[Path, Path], table: str, column: str, value: object
) -> None:
    with duckdb.connect(str(risk_files[1])) as conn:
        conn.execute(f"UPDATE {table} SET {column} = ?", (value,))
    result = compare(risk_files)
    assert not result.matches
    assert result.baseline.sha256 != result.candidate.sha256
    assert len(result.differences) == 1
    assert result.differences[0].table == table
    assert result.differences[0].columns == (column,)
    assert result.differences[0].key


def test_reordered_rows_signed_zero_and_read_only(risk_files: tuple[Path, Path]) -> None:
    table = "eod_agent_option_scenario_greeks"
    with duckdb.connect(str(risk_files[1])) as conn:
        conn.execute(f"UPDATE {table} SET scenario_pnl_equivalent = -0.0")
        conn.execute(
            f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM {table} ORDER BY shock_pct DESC"
        )
    digests = [sha256(p.read_bytes()).hexdigest() for p in risk_files]
    result = compare(risk_files)
    assert result.matches and not result.differences
    assert len(result.baseline.tables) == len(RISK_TABLES) == 15
    assert [sha256(p.read_bytes()).hexdigest() for p in risk_files] == digests


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("DROP TABLE eod_agent_var_historical", "required risk table missing"),
        ("DELETE FROM eod_agent_var_historical WHERE agent_id=0", "expected 8 rows"),
        ("DELETE FROM eod_option_scenario_greeks WHERE shock_pct=5", "expected 9 rows"),
        ("DELETE FROM eod_agent_option_greeks", "expected 1 rows"),
        (
            "DELETE FROM risk_l2_pair_statistics WHERE calibration_id='day0'",
            "incomplete covariance",
        ),
        ("UPDATE eod_agent_var_parametric SET var_amount='NaN'::DOUBLE", "Nonfinite"),
        ("UPDATE eod_option_greeks SET gamma='Infinity'::DOUBLE", "Nonfinite"),
        ("UPDATE eod_agent_performance SET day=NULL", "out-of-range day"),
        ("UPDATE eod_agent_performance SET agent_id=2", "unknown agent"),
        ("UPDATE eod_agent_performance SET day=1", "out-of-range day"),
        (
            "INSERT INTO eod_agent_performance SELECT * FROM eod_agent_performance WHERE agent_id=0",
            "duplicate logical key",
        ),
        (
            "ALTER TABLE eod_agent_var_parametric DROP COLUMN portfolio_value",
            "unexpected risk table schema",
        ),
        (
            "ALTER TABLE eod_agent_var_parametric ALTER COLUMN var_amount TYPE FLOAT",
            "unexpected risk column types",
        ),
        (
            "UPDATE eod_agent_var_parametric SET calibration_id='initial'",
            "invalid VaR grid or calibration",
        ),
    ],
)
def test_equally_corrupt_runs_are_invalid(
    risk_files: tuple[Path, Path], sql: str, message: str
) -> None:
    for path in risk_files:
        with duckdb.connect(str(path)) as conn:
            conn.execute(sql)
    with pytest.raises(ValueError, match=message):
        compare(risk_files)


def test_passive_scope_and_zero_option_positions(risk_files: tuple[Path, Path]) -> None:
    # Added participant's portfolio risk is intentionally not required to equal
    # nonexistent baseline rows. Existing participants' risk must be exact.
    with duckdb.connect(str(risk_files[1])) as conn:
        for table in RISK_TABLES:
            if table.scoped:
                conn.execute(
                    f"INSERT INTO {table.name} SELECT * REPLACE (2 AS agent_id) "
                    f"FROM {table.name} WHERE agent_id=0"
                )
    assert compare(risk_files, candidate_agents=3).matches
    for path in risk_files:
        with duckdb.connect(str(path)) as conn:
            conn.execute("DELETE FROM eod_agent_positions")
            conn.execute("DELETE FROM eod_agent_option_greeks")
            conn.execute("DELETE FROM eod_agent_option_scenario_greeks")
    assert compare(risk_files, candidate_agents=3).matches


def test_disabled_and_asymmetric_optional_tables(tmp_path: Path) -> None:
    repo = Repository(output_dir=tmp_path)
    try:
        PerformanceStore(repo).prepare()
        repo.connection.execute(
            "INSERT INTO eod_agent_performance (day, agent_id, equity, status) "
            "VALUES (0, 0, 1, 'FIRST_EOD')"
        )
        repo.connection.execute(
            "INSERT INTO eod_agent_performance_metrics (day, agent_id, pnl_basis) "
            "VALUES (0, 0, 'APL'), (0, 0, 'HPL')"
        )
    finally:
        repo.connection.close()
    base = tmp_path / "daedalus.duckdb"
    other = tmp_path / "other.duckdb"
    copyfile(base, other)
    with (
        closing(duckdb.connect(str(base), read_only=True)) as a,
        closing(duckdb.connect(str(other))) as b,
    ):
        # Greeks enabled but no options: no mandatory Greek output tables.
        config = {"risk_greeks": {"enabled": True}}
        result = RiskReplay.compare(
            a, b, config=config, days=1, original_agents=1, candidate_agents=1
        )
        assert result.matches and result.baseline.rows == 3
        assert any(t.coverage == "absent" for t in result.baseline.tables)
        assert any(t.coverage == "empty" for t in result.baseline.tables)
        ensure_scenario_greek_tables(repository=SimpleNamespace(connection=b))
        result = RiskReplay.compare(
            a, b, config=config, days=1, original_agents=1, candidate_agents=1
        )
        assert not result.matches
        assert all(d.kind == "different schema or presence" for d in result.differences)


def test_single_factor_has_no_covariance_pairs(risk_files: tuple[Path, Path]) -> None:
    for path in risk_files:
        with duckdb.connect(str(path)) as conn:
            conn.execute("DELETE FROM securities_definition WHERE instrument_class='stock'")
            conn.execute("DELETE FROM risk_l2_instrument_statistics WHERE symbol='A'")
            conn.execute("DELETE FROM risk_l2_pair_statistics")
    result = compare(risk_files)
    assert result.matches
    assert result.baseline.tables[1].coverage == "empty"


def test_greeks_only_can_use_external_calibration(risk_files: tuple[Path, Path]) -> None:
    for path in risk_files:
        with duckdb.connect(str(path)) as conn:
            for method in ("parametric", "historical", "montecarlo"):
                conn.execute(f"DELETE FROM eod_agent_var_{method}")
            conn.execute("DROP TABLE risk_calibration_history")
            conn.execute("DELETE FROM risk_l2_pair_statistics")
            conn.execute("DELETE FROM risk_l2_instrument_statistics WHERE calibration_id='day0'")
    with (
        closing(duckdb.connect(str(risk_files[0]), read_only=True)) as a,
        closing(duckdb.connect(str(risk_files[1]), read_only=True)) as b,
    ):
        result = RiskReplay.compare(
            a,
            b,
            config={"risk_greeks": CONFIG["risk_greeks"]},
            days=1,
            original_agents=2,
            candidate_agents=2,
        )
        assert result.matches
        assert result.baseline.tables[2].coverage == "absent"
