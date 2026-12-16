"""Read-only validation of completed run artifacts, with deliberate divergences."""

from __future__ import annotations

import json
import sqlite3
from hashlib import sha256
from pathlib import Path

import pytest
import yaml

from marketsim.analysis import counterfactual as cf
from marketsim.utils.distributed_ids import StableIdPlan, plan_from_scenario

ROOT = 1 << 40


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _refresh(run):
    path = run / "checkpoints/day_0001/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["db_sha256"] = _digest(path.with_name("daedalus.duckdb"))
    path.write_text(json.dumps(manifest), encoding="utf-8")


def _db(run):
    return run / "checkpoints/day_0001/daedalus.duckdb"


def _config(run):
    return yaml.safe_load((run / "market_structure.yaml").read_text())


def _save_config(run, cfg):
    (run / "market_structure.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def _edit(run, sql, params=()):
    connection = sqlite3.connect(_db(run))
    try:
        connection.execute(sql, params)
        connection.commit()
    finally:
        connection.close()
    _refresh(run)


def _make_run(path: Path, *, cls=None, added_order=False, history=b"same\n"):
    checkpoint = path / "checkpoints/day_0001"
    checkpoint.mkdir(parents=True)
    config = {
        "seed": 67,
        "days": 1,
        "sim_time": 5,
        "markets": {"PKO": {"name": "PKO", "reference_price": 100}},
        "agents": {"noise": {"agent_class": "NoiseAgent", "number": 2}},
        "historical_prices": {"enabled": True, "path": "inputs/historical_ohlcv.csv"},
    }
    if cls:
        config["agents"]["extra"] = {"agent_class": cls, "number": 1, "markets": "ALL"}
    _save_config(path, config)
    (path / "inputs").mkdir()
    (path / "inputs/historical_ohlcv.csv").write_bytes(history)
    plan = plan_from_scenario(markets=config["markets"], agents=config["agents"])
    plan.write(path / "actor_id_plan.json")
    con = sqlite3.connect(_db(path))
    try:
        con.executescript("""
            CREATE TABLE agent_definitions (agent_id INTEGER, group_name VARCHAR);
            CREATE TABLE securities_definition (asset_id INTEGER);
            CREATE TABLE securities_indices (index_id INTEGER);
            CREATE TABLE securities_futures (contract_id INTEGER);
            CREATE TABLE market_prices (asset_id INTEGER, day INTEGER, time_tick INTEGER,
                open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE);
            CREATE TABLE market_executions (asset_id INTEGER, day INTEGER, event_seq BIGINT,
                time_tick INTEGER, quantity BIGINT, buy_order_id BIGINT, sell_order_id BIGINT,
                buy_agent_id INTEGER, sell_agent_id INTEGER, price DOUBLE, arrival_seq BIGINT,
                aggressor_side VARCHAR, trading_phase VARCHAR, execution_id BIGINT);
            CREATE TABLE market_orders (asset_id INTEGER, day INTEGER, order_id BIGINT,
                time INTEGER, agent_id INTEGER, order_type INTEGER, quantity INTEGER,
                price DOUBLE, executed_price DOUBLE, executed_mode VARCHAR, parent_id BIGINT,
                root_order_id BIGINT, seq_num INTEGER, matched_with BIGINT, valid_until INTEGER,
                status VARCHAR, cancel_reason VARCHAR, cancel_time INTEGER, executed_quantity INTEGER);
            CREATE TABLE eod_agent_positions (day INTEGER, agent_id INTEGER, asset_id INTEGER, position INTEGER);
            CREATE TABLE eod_agent_futures_position (day INTEGER, agent_id INTEGER, asset_id INTEGER, position INTEGER);
            CREATE TABLE eod_agent_futures_value (day INTEGER, agent_id INTEGER, asset_id INTEGER,
                position INTEGER, avg_initial_price DOUBLE, collateral DOUBLE, unsettled_pnl DOUBLE,
                settlement_price DOUBLE);
            CREATE TABLE eod_agent_cash (day INTEGER, agent_id INTEGER, currency VARCHAR, cash DOUBLE);
            CREATE TABLE eod_agent_portfolio_value (day INTEGER, agent_id INTEGER, portfolio_value DOUBLE);
        """)
        con.execute("INSERT INTO securities_definition VALUES (0)")
        for i in range(len(plan.agents)):
            con.execute(
                "INSERT INTO agent_definitions VALUES (?, ?)", (i, "noise" if i < 2 else "extra")
            )
            con.execute(
                "INSERT INTO eod_agent_portfolio_value VALUES (0, ?, ?)",
                (i, 1000.0 if i < 2 else 0.0),
            )
            con.execute(
                "INSERT INTO eod_agent_cash VALUES (0, ?, 'PLN', ?)", (i, 1000.0 if i < 2 else 0.0)
            )
        con.executemany(
            "INSERT INTO market_prices VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (0, 0, 0, 100.0, 100.0, 100.0, 100.0, 0.0),
                (0, 0, 1, 100.0, 102.0, 98.0, 101.0, 4.0),
            ],
        )
        for i, price in enumerate((100.0, 102.0, 98.0, 101.0)):
            con.execute(
                "INSERT INTO market_executions VALUES (0,0,?,1,1,?,?,0,1,?,?,'BUY','continuous',?)",
                (i + 1, ROOT + i, 2 * ROOT + i, price, i, i + 1),
            )
        for i in range(2 + int(added_order)):
            order_id = (i + 1) * ROOT
            con.execute(
                "INSERT INTO market_orders VALUES (0,0,?,1,?,1,1,100,NULL,NULL,NULL,?,0,NULL,5,'UNMATCHED',NULL,NULL,0)",
                (order_id, i, order_id),
            )
        con.commit()
    finally:
        con.close()
    manifest = {
        "format": 1,
        "boundary": "after_eod_before_sod",
        "next_day": 1,
        "total_days": 1,
        "source_sha256": "same-source",
        "python": "3.12",
        "packages": {"numpy": "same", "duckdb": "same"},
        "db_sha256": _digest(_db(path)),
    }
    (checkpoint / "manifest.json").write_text(json.dumps(manifest))
    (path / "checkpoints/checkpoint_latest.json").write_text(
        json.dumps(
            {
                "checkpoint": "day_0001",
                "next_day": 1,
                "status": "complete",
            }
        )
    )
    return path


@pytest.fixture
def pair(tmp_path, monkeypatch):
    # Exercise SQL queries against native file-backed SQLite with read-only URI.
    # A separate integration test covers the actual DuckDB simulation stack.
    monkeypatch.setattr(
        cf, "open_run_database", lambda p: sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)
    )
    monkeypatch.setattr(
        cf,
        "has_fundamentals",
        lambda c: bool(
            c.execute(
                "SELECT name FROM sqlite_master WHERE name='eod_fundamental_values'"
            ).fetchone()
        ),
    )
    return _make_run(tmp_path / "a"), _make_run(tmp_path / "b", cls="PassiveAgent")


def test_negative_control_and_read_only(pair):
    a, b = pair
    before = {p: _digest(p) for run in pair for p in run.rglob("*") if p.is_file()}
    report = cf.compare_runs(a, b)
    assert report.passed and report.matches == (True, True, True)
    assert report.added_agents == 1 and not report.added_orders
    assert report.accounting_checked and not report.differences
    assert "Original-agent EOD accounting: MATCH" in str(report)
    assert all(_digest(p) == digest for p, digest in before.items())


def test_replay(pair, tmp_path):
    a, _ = pair
    b = _make_run(tmp_path / "replay")
    assert cf.compare_runs(a, b, mode="replay").passed
    with pytest.raises(cf.CounterfactualError, match="requires an appended"):
        cf.compare_runs(a, b)


@pytest.mark.parametrize("setting,value", [("seed", 68), ("sim_time", 6), ("days", 2)])
def test_rejects_changed_settings(pair, setting, value):
    a, b = pair
    config = _config(b)
    config[setting] = value
    _save_config(b, config)
    with pytest.raises(cf.CounterfactualError, match="duration|outside agents"):
        cf.compare_runs(a, b)


def test_rejects_changed_original_group(pair):
    a, b = pair
    config = _config(b)
    config["agents"]["noise"]["config"] = {"lam": 0.5}
    _save_config(b, config)
    with pytest.raises(cf.CounterfactualError, match="Original agent group changed"):
        cf.compare_runs(a, b)


def test_rejects_reordered_groups(pair):
    a, b = pair
    config = _config(b)
    config["agents"] = dict(reversed(list(config["agents"].items())))
    _save_config(b, config)
    with pytest.raises(cf.CounterfactualError, match="ordered prefix|Effective global actor plan"):
        cf.compare_runs(a, b)


def test_rejects_renumbered_actor_plan(pair):
    a, b = pair
    plan = StableIdPlan.read(b / "actor_id_plan.json")
    StableIdPlan.build(markets=plan.markets, agents=plan.agents[::-1]).write(
        b / "actor_id_plan.json"
    )
    with pytest.raises(
        cf.CounterfactualError, match="append-only agent plan|Effective global actor plan"
    ):
        cf.compare_runs(a, b)


def test_rejects_different_history(pair):
    a, b = pair
    (b / "inputs/historical_ohlcv.csv").write_bytes(b"new history")
    with pytest.raises(cf.CounterfactualError, match="historical input differs"):
        cf.compare_runs(a, b)


@pytest.mark.parametrize(
    "key,value", [("source_sha256", "other"), ("python", "3.13"), ("packages", {"numpy": "other"})]
)
def test_rejects_changed_provenance(pair, key, value):
    a, b = pair
    manifest = b / "checkpoints/day_0001/manifest.json"
    data = json.loads(manifest.read_text())
    data[key] = value
    manifest.write_text(json.dumps(data))
    with pytest.raises(cf.CounterfactualError, match=key):
        cf.compare_runs(a, b)


def test_rejects_paused_run(pair):
    a, b = pair
    p = b / "checkpoints/checkpoint_latest.json"
    data = json.loads(p.read_text())
    data["status"] = "paused"
    p.write_text(json.dumps(data))
    with pytest.raises(cf.CounterfactualError, match="completed terminal"):
        cf.compare_runs(a, b)


def test_rejects_corrupted_checkpoint_database(pair):
    a, b = pair
    with _db(b).open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(cf.CounterfactualError, match="checksum mismatch"):
        cf.compare_runs(a, b)


def test_rejects_empty_market_output(pair):
    a, b = pair
    _edit(a, "DELETE FROM market_executions")
    with pytest.raises(cf.CounterfactualError, match="vacuous"):
        cf.compare_runs(a, b)


def test_rejects_missing_valuation(pair):
    a, b = pair
    _edit(b, "DELETE FROM eod_agent_portfolio_value WHERE agent_id=0")
    with pytest.raises(ValueError, match="Incomplete or duplicate EOD"):
        cf.compare_runs(a, b)


def test_detects_swapped_executions_even_with_equal_candles(pair):
    a, b = pair
    _edit(
        b,
        "UPDATE market_executions SET price=CASE event_seq WHEN 2 THEN 98.0 WHEN 3 THEN 102.0 ELSE price END",
    )
    report = cf.compare_runs(a, b)
    assert not report.passed and report.matches == (True, False, True)
    (diff,) = report.differences
    assert diff.table == "market_executions" and diff.key == (0, 1, 0, 2)
    assert diff.columns == ("price",) and diff.baseline == (102.0,) and diff.candidate == (98.0,)


def test_detects_original_accounting_change_with_equal_market_hashes(pair):
    a, b = pair
    _edit(b, "UPDATE eod_agent_cash SET cash=cash+1 WHERE agent_id=0")
    report = cf.compare_runs(a, b)
    assert not report.passed and all(report.matches)
    assert report.differences[0].table == "eod_agent_cash"


def test_passive_order_is_detected(pair):
    a, b = pair
    _edit(
        b,
        "INSERT INTO market_orders SELECT asset_id,day,?,time,2,order_type,quantity,price,executed_price,executed_mode,parent_id,?,seq_num,matched_with,valid_until,status,cancel_reason,cancel_time,executed_quantity FROM market_orders WHERE agent_id=0",
        (3 * ROOT, 3 * ROOT),
    )
    report = cf.compare_runs(a, b)
    assert not report.passed and report.added_orders == 1
    assert report.matches == (True, True, False)
    assert report.differences[0].kind == "extra in candidate"


def test_treatment_is_gated_on_passing_control(pair, tmp_path):
    a, b = pair
    c = _make_run(tmp_path / "c", cls="NoiseAgent", added_order=True)
    control, treatment = cf.validate_counterfactual(a, b, c)
    assert control.passed and treatment.status == "ORDER_FLOW_DIFFERENCE_ONLY"
    assert treatment.added_orders == 1
    _edit(b, "UPDATE market_prices SET close=99 WHERE time_tick=1")
    assert len(cf.validate_counterfactual(a, b, c)) == 1


def test_inactive_treatment_is_not_claimed_as_effect(pair, tmp_path):
    a, b = pair
    c = _make_run(tmp_path / "c", cls="NoiseAgent")
    assert cf.validate_counterfactual(a, b, c)[1].status == "NO_APPENDED_ORDER_ACTIVITY"


def test_cli_exit_codes(pair, capsys):
    a, b = pair
    assert cf.validation_cli([str(a), str(b)]) == 0
    assert "PASS" in capsys.readouterr().out
    _edit(b, "UPDATE market_prices SET close=99 WHERE time_tick=1")
    assert cf.validation_cli([str(a), str(b)]) == 1
    assert "FAIL" in capsys.readouterr().out
    assert cf.validation_cli([str(a), str(a)]) == 2
    assert "INVALID" in capsys.readouterr().out


def _fundamentals(run, *, value=100.0, close=101.0):
    _edit(
        run,
        "CREATE TABLE eod_fundamental_values (day INTEGER, asset_id INTEGER, "
        "symbol VARCHAR, fundamental_price DOUBLE, market_close DOUBLE, "
        "gap_pct DOUBLE, calibration_id VARCHAR, seed INTEGER)",
    )
    _edit(
        run, "INSERT INTO eod_fundamental_values VALUES (0,0,'PKO',?,?,0,'cal',67)", (value, close)
    )


def test_fundamental_path_compared_not_endogenous_close(pair):
    a, b = pair
    _fundamentals(a)
    _fundamentals(b, close=99.0)
    report = cf.compare_runs(a, b)
    assert report.passed and report.fundamental_checked
    _edit(b, "UPDATE eod_fundamental_values SET fundamental_price=101")
    with pytest.raises(cf.CounterfactualError, match="Exogenous fundamental path differs"):
        cf.compare_runs(a, b)


def test_missing_fundamental_path_rejected(pair):
    a, b = pair
    _fundamentals(a)
    with pytest.raises(cf.CounterfactualError, match="only one run"):
        cf.compare_runs(a, b)


def test_earliest_difference_is_chronological(pair):
    a, b = pair
    _edit(b, "UPDATE market_prices SET close=99 WHERE time_tick=0")
    _edit(b, "UPDATE market_prices SET high=103 WHERE time_tick=1")
    report = cf.compare_runs(a, b)
    assert report.differences[0].key == (0, 0, 0)
    assert "day=0, time_tick=0, asset_id=0" in str(report)


def test_database_agent_group_must_match_actor_plan(pair):
    a, b = pair
    _edit(b, "UPDATE agent_definitions SET group_name='wrong' WHERE agent_id=0")
    with pytest.raises(ValueError, match="Persisted agent IDs disagree"):
        cf.compare_runs(a, b)
