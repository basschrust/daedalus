"""Deterministic, process-isolated ensembles with frozen replay inputs."""

from __future__ import annotations

import copy
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from marketsim.ensemble import runner


def _project(tmp_path: Path) -> Path:
    (tmp_path / "input" / "market_data").mkdir(parents=True)
    (tmp_path / "output").mkdir()
    (tmp_path / "input" / "market_data" / "history.csv").write_text(
        "symbol,date,open,high,low,close,volume\nA,2026-12-01,10,10,10,10,100\n", encoding="utf-8"
    )
    return tmp_path


def _scenario() -> dict:
    return {
        "seed": 67,
        "days": 1,
        "start_date": "2026-12-02",
        "database": {"driver": "duckdb"},
        "markets": {"A": {"instrument_class": "stock", "price": 10}},
        "agents": {"noise": {"agent_class": "NoiseAgent", "number": 2}},
        "historical_prices": {
            "enabled": True,
            "path": "market_data/history.csv",
            "cutoff_date": "2026-12-01",
        },
    }


def test_member_configs_only_differ_in_root_seed(tmp_path):
    root = _project(tmp_path)
    config = _scenario()
    original = copy.deepcopy(config)
    output, members = runner.prepare_members(root=root, scenario=config, count=2, base_seed=10001)
    assert config == original
    assert [m["seed"] for m in members] == [10001, 10002]
    configs = [yaml.safe_load((root / "input" / m["config"]).read_text()) for m in members]
    assert configs[0]["seed"] == 10001
    assert configs[1]["seed"] == 10002
    assert {k: v for k, v in configs[0].items() if k != "seed"} == {
        k: v for k, v in configs[1].items() if k != "seed"
    }
    frozen_path = root / "input" / configs[0]["historical_prices"]["path"]
    assert frozen_path.is_file()
    assert frozen_path.read_bytes() == (root / "input" / "market_data" / "history.csv").read_bytes()
    assert len({m["run_dir"] for m in members}) == 2
    assert (output / "manifest.json").exists()


def test_original_history_can_change_without_mutating_frozen_ensemble(tmp_path):
    root = _project(tmp_path)
    _, members = runner.prepare_members(root=root, scenario=_scenario(), count=2, base_seed=1)
    path = root / "input" / "market_data" / "history.csv"
    path.write_text("updated", encoding="utf-8")
    cfg = yaml.safe_load((root / "input" / members[0]["config"]).read_text())
    frozen = root / "input" / cfg["historical_prices"]["path"]
    assert frozen.read_text().startswith("symbol,date,")


def test_rejects_bad_seed_range_or_shared_database(tmp_path):
    root = _project(tmp_path)
    with pytest.raises(ValueError, match="seed range"):
        runner.prepare_members(root=root, scenario=_scenario(), count=2, base_seed=2**32 - 1)
    scenario = _scenario()
    scenario["database"]["driver"] = "snowflake"
    with pytest.raises(ValueError, match="DuckDB"):
        runner.prepare_members(root=root, scenario=scenario, count=2, base_seed=67)


def test_parent_launches_isolated_python_process(monkeypatch, tmp_path):
    root = _project(tmp_path)
    _, members = runner.prepare_members(root=root, scenario=_scenario(), count=1, base_seed=67)
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["env"] = kwargs["env"]
        observed["cwd"] = kwargs["cwd"]
        kwargs["stdout"].write("worker started\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    name, code = runner._execute_member(root=root, member=members[0], python="python")
    assert name == "member_000001" and code == 0
    assert observed["command"][1:3] == ["-m", "run.simulation_main"]
    assert observed["command"][-2:] == ["--run-dir", members[0]["run_dir"]]
    assert observed["env"]["DAEDALUS_ENSEMBLE_WORKER"] == "1"
    assert observed["env"]["PYTHONHASHSEED"] == "0"
    assert observed["env"]["PYTHONIOENCODING"] == "utf-8"
    assert observed["env"]["PYTHONUTF8"] == "1"
    assert observed["cwd"] == root
    assert (Path(members[0]["run_dir"]) / "worker_console.log").read_text() == "worker started\n"


def test_two_worker_completion_persists_manifest(monkeypatch, tmp_path):
    root = _project(tmp_path)
    settings = _scenario()
    input_config = types.ModuleType("input.config")
    input_config.load_config = lambda _: copy.deepcopy(settings)
    historic_mod = types.ModuleType("marketsim.market.historical_prices")
    historic_mod.load_historical_prices = lambda config, config_dir: {"A": object()}
    historic_mod.load_simulation_dates = lambda config: ["2026-12-02"]
    monkeypatch.setitem(sys.modules, "input.config", input_config)
    monkeypatch.setitem(sys.modules, "marketsim.market.historical_prices", historic_mod)
    calls = []

    def pretend_worker(*, root, member, python):
        calls.append(member["seed"])
        directory = Path(member["run_dir"])
        (directory / "daedalus.duckdb").write_bytes(b"mock db")
        (directory / "checkpoints").mkdir()
        (directory / "checkpoints" / "checkpoint_latest.json").write_text(
            '{"status":"complete"}', encoding="utf-8"
        )
        return member["member"], 0

    monkeypatch.setattr(runner, "_execute_member", pretend_worker)
    path = runner.run_ensemble(
        root=root,
        config_file="example.yaml",
        size=2,
        workers=2,
        base_seed=1200,
        register_results=False,
    )
    manifest = json.loads((path / "manifest.json").read_text())
    assert sorted(calls) == [1200, 1201]
    assert all(m["status"] == "completed" for m in manifest["members"])
    assert manifest["workers"] == 2
    assert manifest["worker_pythonhashseed"] == "0"


def test_failed_worker_keeps_failed_state_and_other_member_result(monkeypatch, tmp_path):
    root = _project(tmp_path)
    settings = _scenario()
    input_config = types.ModuleType("input.config")
    input_config.load_config = lambda _: copy.deepcopy(settings)
    historic_mod = types.ModuleType("marketsim.market.historical_prices")
    historic_mod.load_historical_prices = lambda config, config_dir: {}
    historic_mod.load_simulation_dates = lambda config: []
    monkeypatch.setitem(sys.modules, "input.config", input_config)
    monkeypatch.setitem(sys.modules, "marketsim.market.historical_prices", historic_mod)

    def pretend_worker(*, root, member, python):
        if member["seed"] == 501:
            return member["member"], 1
        directory = Path(member["run_dir"])
        (directory / "daedalus.duckdb").write_bytes(b"mock db")
        (directory / "checkpoints").mkdir()
        (directory / "checkpoints" / "checkpoint_latest.json").write_text(
            '{"status":"complete"}', encoding="utf-8"
        )
        return member["member"], 0

    monkeypatch.setattr(runner, "_execute_member", pretend_worker)
    with pytest.raises(RuntimeError, match="1/2 members failed"):
        runner.run_ensemble(root=root, config_file="example.yaml", size=2, workers=2, base_seed=500)
    outputs = list((root / "output" / "ensembles").iterdir())
    manifest = json.loads((outputs[0] / "manifest.json").read_text())
    assert [m["status"] for m in manifest["members"]] == ["completed", "failed"]


def test_process_parallel_and_standalone_replay_match(monkeypatch, tmp_path):
    """Real child interpreters, not a thread-only mock of the executor."""
    root = _project(tmp_path)
    (root / "run").mkdir()
    (root / "run" / "__init__.py").write_text("", encoding="utf-8")
    (root / "run" / "simulation_main.py").write_text(
        "import argparse, json, os, random\n"
        "from pathlib import Path\n"
        "import yaml\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('config')\n"
        "p.add_argument('--run-dir', required=True)\n"
        "args=p.parse_args()\n"
        "cfg=yaml.safe_load((Path('input')/args.config).read_text())\n"
        "random.seed(cfg['seed'])\n"
        "out=Path(args.run_dir)\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out/'result.json').write_text(json.dumps([random.random() for _ in range(50)]))\n"
        "(out/'daedalus.duckdb').write_bytes(b'fake-db')\n"
        "(out/'checkpoints').mkdir(exist_ok=True)\n"
        "(out/'checkpoints'/'checkpoint_latest.json').write_text('{\\\"status\\\":\\\"complete\\\"}')\n",
        encoding="utf-8",
    )
    # The stub imitates only the existing entry-point contract; the real
    # repo integration must be checked with Daedalus's full test suite.
    settings = _scenario()
    input_config = types.ModuleType("input.config")
    input_config.load_config = lambda _: copy.deepcopy(settings)
    historic_mod = types.ModuleType("marketsim.market.historical_prices")
    historic_mod.load_historical_prices = lambda config, config_dir: {}
    historic_mod.load_simulation_dates = lambda config: []
    monkeypatch.setitem(sys.modules, "input.config", input_config)
    monkeypatch.setitem(sys.modules, "marketsim.market.historical_prices", historic_mod)

    serial = runner.run_ensemble(
        root=root,
        config_file="example.yaml",
        size=2,
        workers=1,
        base_seed=123,
        register_results=False,
    )
    parallel = runner.run_ensemble(
        root=root,
        config_file="example.yaml",
        size=2,
        workers=2,
        base_seed=123,
        register_results=False,
    )
    for i in (1, 2):
        member = f"member_{i:06d}"
        assert (serial / member / "result.json").read_bytes() == (
            parallel / member / "result.json"
        ).read_bytes()

    manifest = json.loads((parallel / "manifest.json").read_text())
    member = manifest["members"][0]
    replay = root / "output" / "standalone_replay"
    replay.mkdir()
    import subprocess

    env = runner.os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    result = subprocess.run(
        [sys.executable, "-m", "run.simulation_main", member["config"], "--run-dir", str(replay)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (replay / "result.json").read_bytes() == (
        parallel / member["member"] / "result.json"
    ).read_bytes()


def test_worker_unicode_progress_survives_windows_legacy_encoding(monkeypatch, tmp_path):
    """A redirected CP1250 worker must be able to print Unicode progress blocks."""
    root = _project(tmp_path)
    (root / "run").mkdir()
    (root / "run" / "__init__.py").write_text("", encoding="utf-8")
    (root / "run" / "simulation_main.py").write_text(
        "import sys\nsys.stdout.write('Progress: ' + chr(0x2588) * 40 + '\\n')\n",
        encoding="utf-8",
    )
    _, members = runner.prepare_members(root=root, scenario=_scenario(), count=1, base_seed=67)
    # Reproduce a legacy Windows console environment in the parent.
    monkeypatch.setenv("PYTHONIOENCODING", "cp1250")
    monkeypatch.setenv("PYTHONUTF8", "0")
    _, code = runner._execute_member(root=root, member=members[0], python=sys.executable)
    log = (Path(members[0]["run_dir"]) / "worker_console.log").read_text(encoding="utf-8")
    assert code == 0, log
    assert "\u2588" * 40 in log
    assert "UnicodeEncodeError" not in log


def test_progress_reader_parses_carriage_returns_and_partial_writes(tmp_path):
    log = tmp_path / "worker_console.log"
    monitor = runner._WorkerProgress(log, days=30)
    monitor.poll()  # Not yet created.
    log.write_bytes(b"Starting or resuming simulation...\nRunning day 1 out of 30\n")
    monitor.poll()
    assert monitor.day == 1 and monitor.fraction == 0
    assert monitor.describe() == "d1/30 0%"
    with log.open("ab") as stream:
        stream.write("\r|".encode() + "█".encode("utf-8") * 6 + b"|  50%   Steps completed: 40/80")
    monitor.poll()
    assert monitor.step == 40
    assert monitor.fraction == pytest.approx((0 + 0.5) / 30)
    with log.open("ab") as stream:
        stream.write(b"\r|#| 100%   Steps completed: 80/80\nRunning day 2 out of 30\n")
        stream.write(b"\r|#|  25%   Steps completed: 20/")
    monitor.poll()
    assert monitor.day == 2
    with log.open("ab") as stream:
        stream.write(b"80")
    monitor.poll()
    assert monitor.fraction == pytest.approx(1.25 / 30)
    assert monitor.describe() == "d2/30 25%"
    # No progress regressions when a later incremental read rechecks the tail.
    monitor.poll()
    assert monitor.fraction == pytest.approx(1.25 / 30)


def test_console_progress_is_ascii_only_and_includes_eta(tmp_path, capsys):
    root = _project(tmp_path)
    _, members = runner.prepare_members(root=root, scenario=_scenario(), count=2, base_seed=5)
    tracks = {
        m["member"]: runner._WorkerProgress(Path(m["run_dir"]) / "worker_console.log", days=2)
        for m in members
    }
    for member in members:
        path = Path(member["run_dir"]) / "worker_console.log"
        path.write_text(
            "Running day 1 out of 2\r|###|  40%   Steps completed: 4/10", encoding="utf-8"
        )
    runner._display_progress(
        output=root, members=members, tracks=tracks, started=runner.time.monotonic() - 10
    )
    message = capsys.readouterr().out
    assert "Ensemble [" in message
    assert "0/2 done" in message
    assert "01:d1/2 40%" in message
    assert "02:d1/2 40%" in message
    assert "ETA " in message
    message.encode("cp1250")  # The parent's console need not support block glyphs.


def test_progress_reader_reports_finalizing_after_last_trading_step(tmp_path):
    log = tmp_path / "worker_console.log"
    log.write_text(
        "Running day 30 out of 30\r|####| 100% Steps completed: 80/80\n",
        encoding="utf-8",
    )
    monitor = runner._WorkerProgress(log, days=30)
    monitor.poll()
    assert monitor.fraction == 1.0
    assert monitor.describe() == "finalizing"
