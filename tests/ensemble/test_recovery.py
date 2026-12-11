"""Crash recovery must never overwrite completed simulations or regenerate inputs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from marketsim.ensemble import runner


def _project(root: Path, count: int = 10):
    (root / "input" / "market_data").mkdir(parents=True)
    (root / "input" / "market_data" / "a.csv").write_text(
        "symbol,date,open,high,low,close,volume\nA,2026-01-01,1,1,1,1,1\n"
    )
    scenario = {
        "seed": 10001,
        "days": 30,
        "database": {"driver": "duckdb"},
        "markets": {"A": {"instrument_class": "stock"}},
        "historical_prices": {"enabled": True, "path": "market_data/a.csv"},
    }
    return runner.prepare_members(root=root, scenario=scenario, count=count, base_seed=10001)


def _complete(member):
    directory = Path(member["run_dir"])
    (directory / "daedalus.duckdb").write_bytes(b"complete-db")
    (directory / "checkpoints").mkdir()
    (directory / "checkpoints" / "checkpoint_latest.json").write_text(
        '{"checkpoint":"day_0030","status":"complete"}', encoding="utf-8"
    )


def test_recovery_skips_six_completed_and_restarts_four(monkeypatch, tmp_path):
    output, members = _project(tmp_path)
    for member in members[:6]:
        _complete(member)
    for member in members[6:8]:
        (Path(member["run_dir"]) / "worker_console.log").write_text("interrupted")
    calls = []

    def fake_worker(*, root, member, python):
        calls.append((member["member"], member["seed"], member.get("_checkpoint_every")))
        _complete(member)
        return member["member"], 0

    monkeypatch.setattr(runner, "_execute_member", fake_worker)
    result = runner.resume_ensemble(
        root=tmp_path, ensemble_dir=output, workers=2, register_results=False
    )
    assert result == output
    assert sorted(calls) == [(f"member_{i:06d}", 10000 + i, 10) for i in range(7, 11)]
    assert all(
        (Path(m["run_dir"]) / "daedalus.duckdb").read_bytes() == b"complete-db" for m in members
    )
    assert len(list((output / "recovery_archive").iterdir())) == 2
    manifest = json.loads((output / "manifest.json").read_text())
    assert all(m["status"] == "completed" for m in manifest["members"])
    assert manifest["checkpoint_every"] == 10
    calls.clear()
    runner.resume_ensemble(root=tmp_path, ensemble_dir=output, workers=2, register_results=False)
    assert calls == []


def test_paused_checkpoint_continues_in_place(monkeypatch, tmp_path):
    output, members = _project(tmp_path, count=1)
    member = members[0]
    folder = Path(member["run_dir"])
    (folder / "daedalus.duckdb").write_bytes(b"changed-after-snapshot")
    (folder / "checkpoints").mkdir()
    (folder / "checkpoints" / "checkpoint_latest.json").write_text(
        '{"checkpoint":"day_0010","status":"paused"}', encoding="utf-8"
    )
    seen = []

    def fake_worker(*, root, member, python):
        seen.append((bool(member.get("_resume_from_checkpoint")), member["_checkpoint_every"]))
        _complete_pointer = folder / "checkpoints" / "checkpoint_latest.json"
        _complete_pointer.write_text('{"status":"complete"}')
        return member["member"], 0

    monkeypatch.setattr(runner, "_execute_member", fake_worker)
    runner.resume_ensemble(
        root=tmp_path, ensemble_dir=output, workers=1, checkpoint_every=5, register_results=False
    )
    assert seen == [(True, 5)]
    assert not (output / "recovery_archive").exists()


def test_modified_frozen_config_refuses_before_mutation(tmp_path):
    output, members = _project(tmp_path, count=1)
    config = tmp_path / "input" / members[0]["config"]
    config.write_text(config.read_text() + "\n# mutation\n")
    with pytest.raises(ValueError, match="Frozen scenario was modified"):
        runner.resume_ensemble(root=tmp_path, ensemble_dir=output, workers=1)
    assert (output / "manifest.json").is_file()


def test_checkpoint_interval_validation(tmp_path):
    output, _ = _project(tmp_path, count=1)
    with pytest.raises(ValueError, match="nonnegative"):
        runner.resume_ensemble(root=tmp_path, ensemble_dir=output, checkpoint_every=-1)


def test_resume_worker_uses_existing_checkpoint_cli(monkeypatch, tmp_path):
    output, members = _project(tmp_path, count=1)
    member = members[0]
    member["_resume_from_checkpoint"] = True
    member["_checkpoint_every"] = 10
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["env"] = kwargs["env"]
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    runner._execute_member(root=tmp_path, member=member, python="python")
    assert observed["command"][-3:] == ["--continue", member["run_dir"], "--recover-checkpoint"]
    assert observed["env"]["DAEDALUS_CHECKPOINT_EVERY"] == "10"


def test_terminal_checkpoint_finishes_reports_in_place(monkeypatch, tmp_path):
    output, members = _project(tmp_path, count=1)
    member = members[0]
    folder = Path(member["run_dir"])
    (folder / "daedalus.duckdb").write_bytes(b"terminal data")
    (folder / "checkpoints").mkdir()
    (folder / "checkpoints" / "checkpoint_latest.json").write_text(
        '{"checkpoint":"day_0030","status":"terminal"}', encoding="utf-8"
    )
    seen = []

    def fake_worker(*, root, member, python):
        seen.append(member.get("_resume_from_checkpoint"))
        (folder / "checkpoints" / "checkpoint_latest.json").write_text('{"status":"complete"}')
        return member["member"], 0

    monkeypatch.setattr(runner, "_execute_member", fake_worker)
    runner.resume_ensemble(root=tmp_path, ensemble_dir=output, workers=1, register_results=False)
    assert seen == [True]
    assert not (output / "recovery_archive").exists()
