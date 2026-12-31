"""EoD 5.d: persisted economics, risk, barriers, and checkpoint compatibility."""

import json
from collections import Counter
from functools import partial
from pathlib import Path

import pytest

from marketsim.database.connectors.duckdb_batch import DuckDBBatch
from marketsim.database.risk_replay import RiskReplay
from marketsim.risk.daily_calibration import DailyCalibratedSimulator
from marketsim.simulator.checkpoint import load_checkpoint, save_checkpoint
from tests.reference_snapshot import ReferenceSnapshot
from tests.simulator import test_process_decisions as mixed


def run_mixed(
    *,
    root: Path,
    mode: str,
    workers: int,
    audited: bool,
    resume: bool,
    monkeypatch: pytest.MonkeyPatch,
    resume_matching: str | None = None,
    resume_workers: int = 1,
) -> tuple:
    monkeypatch.setenv("DAEDALUS_EOD_MODE", mode)
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "auto")
    monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", "auto")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", str(workers))
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", str(workers))
    monkeypatch.setenv("DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT", "auto")
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "false")
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    with monkeypatch.context() as factory:
        factory.setattr(
            mixed,
            "Simulator",
            partial(
                DailyCalibratedSimulator,
                risk_var={
                    "enabled": True,
                    "lookback_sessions": 20,
                    "historical_min_scenarios": 10,
                    "confidence_levels": [0.95, 0.99],
                    "horizons_days": [1, 5],
                    "montecarlo_scenarios": 1500,
                },
                risk_greeks={
                    "enabled": True,
                    "short_rates": {"PLN": 0.04},
                    "dividend_yields": {"I": 0.0},
                },
            ),
        )
        sim = mixed.mixed_simulator(output_dir=root)
    opening_matching = sim._matching_backend_spec.name
    sim.risk_greeks["calibration_id"] = sim.current_risk_calibration_id
    # Start with balanced long/short option positions so nonempty agent-level
    # Greeks are exercised even when no option trades match in ten ticks.
    for option in sim.markets.values():
        if option.instrument_class == "option" and option.expiration > 0:
            holders = list(option.agents)
            assert len(holders) >= 2
            sim.agents[holders[0]].position[option.asset_id] = 2
            sim.agents[holders[1]].position[option.asset_id] = -2
    for market in sim.markets.values():
        market.reconcile_order_flow = audited
    try:
        for day in range(2):
            sim.sod(day=day)
            for _ in range(sim.sim_time):
                sim.step()
            sim.eod(day=day)
            if day == 0 and resume:
                spec = sim._matching_backend_spec
                executor = sim._market_execution_executor
                books = {key: market.order_book for key, market in sim.markets.items()}
                boundary = save_checkpoint(simulator=sim, next_day=1)
                manifest = json.loads((boundary / "manifest.json").read_text())
                assert manifest["matching_backend_by_day"] == [opening_matching]
                # Serialization must not modify the live simulator or stop its workers.
                assert sim._matching_backend_spec is spec
                assert sim._market_execution_executor is executor
                assert all(sim.markets[key].order_book is book for key, book in books.items())
                sim._close_workers()
                sim.close_loggers()
                # Deployment can change only for the reloaded simulator.
                monkeypatch.setenv("DAEDALUS_EOD_MODE", "optimized")
                monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", str(resume_workers))
                monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", str(resume_workers))
                if resume_matching is not None:
                    monkeypatch.setenv("DAEDALUS_MATCHING_BACKEND", resume_matching)
                sim, next_day = load_checkpoint(run_dir=root)
                assert next_day == 1
                assert sim._matching_backend_spec is None
                assert sim._market_execution_executor is None
                assert sim._agent_decision_executor is None
                assert all(
                    market.order_book is None
                    and market.event_queue is None
                    and market._session_matching_backend is None
                    for market in sim.markets.values()
                )
                assert sim._matching_backend_history == [opening_matching]
        assert sim._matching_backend_history == [
            opening_matching,
            resume_matching if resume and resume_matching else opening_matching,
        ]
        conn = sim.repository.connection
        tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
        # DuckDB storage compression at a checkpoint can change the sign bit
        # of a numeric zero. Compare every nonzero number exactly and treat
        # +0.0/-0.0 as economically identical (also DuckDB SQL equality).
        data = {
            table: Counter(
                repr(tuple(0.0 if isinstance(v, float) and v == 0 else v for v in row))
                for row in conn.execute(f'SELECT * FROM "{table}"').fetchall()
            )
            for table in tables
        }
        for table in (
            "market_executions",
            "eod_agent_var_parametric",
            "eod_agent_var_historical",
            "eod_agent_var_montecarlo",
            "eod_option_greeks",
            "eod_agent_option_greeks",
            "eod_option_scenario_greeks",
            "eod_agent_option_scenario_greeks",
        ):
            assert data[table], table
        ids = {
            identity: (agent.order_ids.snapshot(), agent.rng_streams.snapshot())
            for identity, agent in sim.agents.items()
        }
        risk = RiskReplay.fingerprint(
            conn,
            config={"risk_var": sim.risk_var, "risk_greeks": sim.risk_greeks},
            days=2,
            original_agents=len(sim.agents),
            total_agents=len(sim.agents),
        )
        assert len(risk.tables) == 15 and all(t.rows for t in risk.tables)
        return data, ids, (root / "accounting_reconciliation.csv").read_bytes(), risk
    finally:
        sim._close_workers()
        sim.close_loggers()
        sim.repository.connection.close()


class LegacyReferences:
    def __init__(self, *, path_factory: pytest.TempPathFactory) -> None:
        self._path_factory = path_factory
        self._references: dict[bool, ReferenceSnapshot[tuple]] = {}

    def get(self, *, audited: bool) -> tuple:
        if audited not in self._references:
            root = self._path_factory.mktemp("legacy_audited" if audited else "legacy_unaudited")
            with pytest.MonkeyPatch.context() as settings:
                result = run_mixed(
                    root=root,
                    mode="legacy",
                    workers=1,
                    audited=audited,
                    resume=False,
                    monkeypatch=settings,
                )
            self._references[audited] = ReferenceSnapshot.capture(result=result)
        return self._references[audited].restore()


@pytest.fixture(scope="module")
def legacy_references(tmp_path_factory: pytest.TempPathFactory) -> LegacyReferences:
    return LegacyReferences(path_factory=tmp_path_factory)


@pytest.mark.parametrize("audited", [False, True])
def test_eod_modes_match_all_database_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    audited: bool,
    legacy_references: LegacyReferences,
) -> None:
    legacy = legacy_references.get(audited=audited)
    optimized = run_mixed(
        root=tmp_path / "optimized",
        mode="optimized",
        workers=2,
        audited=audited,
        resume=False,
        monkeypatch=monkeypatch,
    )
    assert optimized == legacy


def test_eod_mode_is_not_checkpoint_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_references: LegacyReferences
) -> None:
    baseline = legacy_references.get(audited=False)
    resumed = run_mixed(
        root=tmp_path / "resumed",
        mode="legacy",
        workers=2,
        audited=False,
        resume=True,
        monkeypatch=monkeypatch,
    )
    assert resumed[0].keys() == baseline[0].keys()
    for table in resumed[0]:
        assert resumed[0][table] == baseline[0][table], table
    assert resumed[1:] == baseline[1:]


def test_participant_phase_rolls_back_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_EOD_MODE", "optimized")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "serial")
    monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", "serial")
    sim = mixed.mixed_simulator(output_dir=tmp_path)
    try:
        sim.sod(day=0)
        for _ in range(sim.sim_time):
            sim.step()
        second = list(sim.agents.values())[1]

        def fail() -> None:
            raise RuntimeError("participant persistence failed")

        monkeypatch.setattr(second, "persist_eod", fail)
        with pytest.raises(RuntimeError, match="participant persistence failed"):
            sim.eod(day=0)
        assert sim._session_state == "failed"
        conn = sim.repository.connection
        assert conn.execute("SELECT COUNT(*) FROM eod_agent_portfolio_value").fetchone()[0] == 0
        # The earlier market phase completed independently.
        assert conn.execute("SELECT COUNT(*) FROM market_executions").fetchone()[0] > 0
        with DuckDBBatch.transaction(connection=conn):
            assert conn.execute("SELECT 1").fetchone() == (1,)
    finally:
        sim._close_workers()
        sim.close_loggers()
        sim.repository.connection.close()


def test_market_phase_rolls_back_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_EOD_MODE", "optimized")
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "serial")
    monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", "serial")
    sim = mixed.mixed_simulator(output_dir=tmp_path)
    try:
        sim.sod(day=0)
        for _ in range(sim.sim_time):
            sim.step()
        # The first stock has already persisted by the time the second fails.
        stocks = [market for market in sim.markets.values() if market.instrument_class == "stock"]

        def fail() -> None:
            raise RuntimeError("market persistence failed")

        monkeypatch.setattr(stocks[1], "persist_eod", fail)
        with pytest.raises(RuntimeError, match="market persistence failed"):
            sim.eod(day=0)
        assert sim._session_state == "failed"
        conn = sim.repository.connection
        assert conn.execute("SELECT COUNT(*) FROM eod_prices").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM market_executions").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM eod_agent_portfolio_value").fetchone()[0] == 0
    finally:
        sim._close_workers()
        sim.close_loggers()
        sim.repository.connection.close()
