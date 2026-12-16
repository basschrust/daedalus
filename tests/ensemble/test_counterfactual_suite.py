"""Counterfactual suites reuse the ordinary ensemble lifecycle and validator."""

from __future__ import annotations

import copy
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from marketsim.ensemble import counterfactual_suite as suite, runner


@pytest.fixture
def scenario():
    return {
        "seed": 67,
        "days": 2,
        "markets": {"PKO": {"instrument_class": "stock", "price": 100}},
        "agents": {"noise": {"agent_class": "NoiseAgent", "number": 6}},
        "counterfactual_suite": {"enabled": True},
    }


def _manifest(output):
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))


def _report(output):
    return json.loads((output / suite.REPORT_NAME).read_text(encoding="utf-8"))


def _scenario_for(root, member):
    return yaml.safe_load((root / "input" / member["config"]).read_text(encoding="utf-8"))


def _pointer(directory, status, day):
    checkpoint = directory / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / "checkpoint_latest.json").write_text(
        json.dumps({"status": status, "next_day": day}), encoding="utf-8"
    )
    (directory / "daedalus.duckdb").write_bytes(b"mock db")


def _active(scenario):
    scenario["counterfactual_suite"]["treatment"] = {
        "agent_class": "NoiseAgent",
        "number": 1,
        "config": {"min_noise_agents_per_stock": 1},
    }


@pytest.mark.parametrize("treatment", [False, True])
def test_freezes_paired_scenarios_without_mutating_benchmark(tmp_path, scenario, treatment):
    if treatment:
        _active(scenario)
    history = tmp_path / "input" / "history.csv"
    history.parent.mkdir()
    history.write_text("frozen history\n", encoding="utf-8")
    scenario["historical_prices"] = {"enabled": True, "path": "history.csv"}
    original = copy.deepcopy(scenario)
    output, members = runner.prepare_members(
        root=tmp_path, scenario=scenario, count=2, base_seed=400
    )
    assert scenario == original
    pairs = suite.suite_pairs(_manifest(output))
    assert [seed for seed, _ in pairs] == [400, 401]
    roles = ["benchmark", "replay", "passive"] + (["treatment"] if treatment else [])
    assert [m["role"] for m in members] == roles * 2
    assert len({m["run_dir"] for m in members}) == len(members)
    for seed, group in pairs:
        baseline = _scenario_for(tmp_path, group["benchmark"])
        assert baseline["seed"] == seed
        assert baseline["agents"] == scenario["agents"]
        assert "counterfactual_suite" not in baseline
        assert _scenario_for(tmp_path, group["replay"]) == baseline
        assert group["replay"]["pause_after_day"] == 1
        passive = _scenario_for(tmp_path, group["passive"])
        assert list(passive["agents"]) == ["noise", suite.PASSIVE_GROUP]
        assert passive["agents"].pop(suite.PASSIVE_GROUP) == {
            "agent_class": "PassiveAgent",
            "number": 1,
            "markets": "ALL",
        }
        assert passive == baseline
        if treatment:
            active = _scenario_for(tmp_path, group["treatment"])
            assert list(active["agents"]) == ["noise", suite.TREATMENT_GROUP]
            assert (
                active["agents"].pop(suite.TREATMENT_GROUP)
                == original["counterfactual_suite"]["treatment"]
            )
            assert active == baseline
        frozen = tmp_path / "input" / baseline["historical_prices"]["path"]
        assert frozen.read_bytes() == history.read_bytes()
    assert runner._validate_recovery(tmp_path, output, _manifest(output)) == members


@pytest.mark.parametrize("enabled", [False, None])
def test_ordinary_ensembles_preserve_old_seed_policy(tmp_path, scenario, enabled):
    if enabled is None:
        scenario.pop("counterfactual_suite")
    else:
        scenario["counterfactual_suite"] = {"enabled": False}
    output, members = runner.prepare_members(
        root=tmp_path, scenario=scenario, count=2, base_seed=67
    )
    manifest = _manifest(output)
    assert [member["seed"] for member in members] == [67, 68]
    assert "counterfactual_suite" not in manifest
    assert suite.validate_suite(output, manifest) is None
    assert not (output / suite.REPORT_NAME).exists()
    assert all("role" not in member for member in members)
    assert all("counterfactual_suite" not in _scenario_for(tmp_path, m) for m in members)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"days": 1}, "at least two"),
        ({"agents": {"passive": {"agent_class": "PassiveAgent", "number": 1}}}, "Disable"),
        ({"counterfactual_suite": {"enabled": "true"}}, "boolean"),
        (
            {"counterfactual_suite": {"treatment": {"agent_class": "PassiveAgent", "number": 1}}},
            "non-passive",
        ),
        ({"counterfactual_suite": {"unknown": True}}, "accepts only"),
    ],
)
def test_rejects_bad_suite_before_creating_output(tmp_path, scenario, change, message):
    scenario.update(change)
    with pytest.raises(ValueError, match=message):
        runner.prepare_members(root=tmp_path, scenario=scenario, count=1, base_seed=67)
    assert not (tmp_path / "output").exists()


def test_seed_range_counts_seed_groups_not_workers(tmp_path, scenario):
    _, members = runner.prepare_members(
        root=tmp_path, scenario=scenario, count=1, base_seed=2**32 - 1
    )
    assert len(members) == 3
    assert all(m["seed"] == 2**32 - 1 for m in members)
    with pytest.raises(ValueError, match="seed range"):
        runner.prepare_members(root=tmp_path, scenario=scenario, count=2, base_seed=2**32 - 1)


@pytest.mark.parametrize(
    "field, value", [("role", "passive"), ("seed", 99), ("pause_after_day", 2)]
)
def test_recovery_rejects_modified_pair_metadata(tmp_path, scenario, field, value):
    output, _ = runner.prepare_members(root=tmp_path, scenario=scenario, count=1, base_seed=67)
    manifest = _manifest(output)
    manifest["members"][1][field] = value
    with pytest.raises(ValueError, match="pairing"):
        runner._validate_recovery(tmp_path, output, manifest)


@pytest.mark.parametrize(
    "first_status, expected_code, launches",
    [
        ("paused", 0, 2),
        ("complete", 126, 1),
        ("missing", 126, 1),
    ],
)
def test_replay_executes_two_real_cli_commands(
    monkeypatch, tmp_path, scenario, first_status, expected_code, launches
):
    _, members = runner.prepare_members(root=tmp_path, scenario=scenario, count=1, base_seed=67)
    member = members[1]
    directory = Path(member["run_dir"])
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        assert kwargs["env"]["PYTHONHASHSEED"] == "0"
        if len(commands) == 1 and first_status != "missing":
            _pointer(directory, first_status, 1)
        elif len(commands) == 2:
            _pointer(directory, "complete", 2)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    assert runner._execute_member(root=tmp_path, member=member, python="python") == (
        member["member"],
        expected_code,
    )
    assert len(commands) == launches
    assert commands[0][-2:] == ["--stop-after-day", "1"]
    if launches == 2:
        assert commands[1] == [
            "python",
            "-m",
            "run.simulation_main",
            "--continue",
            member["run_dir"],
        ]
        assert "resuming after EoD 1" in (directory / "worker_console.log").read_text(
            encoding="utf-8"
        )


def test_existing_paused_replay_resumes_without_second_pause(monkeypatch, tmp_path, scenario):
    _, members = runner.prepare_members(root=tmp_path, scenario=scenario, count=1, base_seed=67)
    member = members[1]
    member["_resume_from_checkpoint"] = True
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    assert runner._execute_member(root=tmp_path, member=member, python="python")[1] == 0
    assert calls == [
        [
            "python",
            "-m",
            "run.simulation_main",
            "--continue",
            member["run_dir"],
            "--recover-checkpoint",
        ]
    ]


@dataclass(frozen=True)
class _Fingerprint:
    sha256: str
    rows: int = 5


def _comparison(mode, status="PASS"):
    a = tuple(_Fingerprint(str(i) * 64) for i in range(3))
    b = a if status == "PASS" else (*a[:2], _Fingerprint("f" * 64))
    return SimpleNamespace(
        status=status,
        matches=tuple(x == y for x, y in zip(a, b, strict=True)),
        baseline_hashes=a,
        candidate_hashes=b,
        original_agents=6,
        added_agents=int(mode != "replay"),
        added_orders=int(mode == "treatment"),
        added_executions=0,
        fundamental_checked=True,
        accounting_checked=True,
        differences=[] if status == "PASS" else ["order difference"],
    )


def _mock_scenario_loader(monkeypatch, scenario):
    input_config = types.ModuleType("input.config")
    input_config.load_config = lambda _: copy.deepcopy(scenario)
    historic_mod = types.ModuleType("marketsim.market.historical_prices")
    historic_mod.load_historical_prices = lambda config, config_dir: {}
    historic_mod.load_simulation_dates = lambda config: []
    monkeypatch.setitem(sys.modules, "input.config", input_config)
    monkeypatch.setitem(sys.modules, "marketsim.market.historical_prices", historic_mod)


def _complete_worker(*, root, member, python):
    _pointer(Path(member["run_dir"]), "complete", 2)
    return member["member"], 0


def test_parent_validates_all_seeds_and_recovery_only_revalidates(monkeypatch, tmp_path, scenario):
    _active(scenario)
    _mock_scenario_loader(monkeypatch, scenario)
    monkeypatch.setattr(runner, "_execute_member", _complete_worker)
    calls = []

    def compare(a, b, mode):
        calls.append((Path(a).name, Path(b).name, mode))
        return _comparison(mode, "ORDER_FLOW_DIFFERENCE_ONLY" if mode == "treatment" else "PASS")

    monkeypatch.setattr(suite, "_compare", compare)
    output = runner.run_ensemble(
        root=tmp_path,
        config_file="suite.yaml",
        size=2,
        workers=4,
        base_seed=67,
        register_results=False,
    )
    expected = [
        (f"member_{i:06d}", f"member_{i + j:06d}", mode)
        for i in (1, 5)
        for j, mode in enumerate(("replay", "passive", "treatment"), 1)
    ]
    assert calls == expected
    assert _report(output)["counts"] == {"PASS": 2, "FAIL": 0, "INVALID": 0, "INCOMPLETE": 0}
    assert _report(output)["pairs"][0]["comparisons"]["treatment"]["matches"]["orders"] is False
    assert _manifest(output)["counterfactual_validation"]["status"] == "PASS"
    (output / suite.REPORT_NAME).unlink()
    monkeypatch.setattr(
        runner, "_execute_member", lambda **kw: pytest.fail("completed worker rerun")
    )
    calls.clear()
    assert (
        runner.resume_ensemble(
            root=tmp_path, ensemble_dir=output, workers=2, register_results=False
        )
        == output
    )
    assert calls == expected
    assert _report(output)["status"] == "PASS"


@pytest.mark.parametrize("failure_mode, status", [("replay", "FAIL"), ("passive", "INVALID")])
def test_control_failure_withholds_treatment_and_fails_ensemble(
    monkeypatch, tmp_path, scenario, failure_mode, status
):
    _active(scenario)
    _mock_scenario_loader(monkeypatch, scenario)
    monkeypatch.setattr(runner, "_execute_member", _complete_worker)

    def compare(a, b, mode):
        assert mode != "treatment"
        if mode == failure_mode:
            if status == "INVALID":
                raise ValueError("bad provenance")
            return _comparison(mode, "FAIL")
        return _comparison(mode)

    monkeypatch.setattr(suite, "_compare", compare)
    with pytest.raises(RuntimeError, match=f"Counterfactual suite {status}"):
        runner.run_ensemble(
            root=tmp_path, config_file="suite.yaml", size=1, workers=2, register_results=False
        )
    (output,) = (tmp_path / "output" / "ensembles").iterdir()
    assert all(m["status"] == "completed" for m in _manifest(output)["members"])
    assert _report(output)["status"] == status
    assert _report(output)["pairs"][0]["comparisons"]["treatment"]["status"] == "WITHHELD"


def test_failed_worker_preserves_incomplete_report_and_resumes_only_failed_member(
    monkeypatch, tmp_path, scenario
):
    _mock_scenario_loader(monkeypatch, scenario)
    monkeypatch.setattr(suite, "_compare", lambda a, b, mode: _comparison(mode))

    def first_worker(**kw):
        if kw["member"]["role"] == "replay":
            _pointer(Path(kw["member"]["run_dir"]), "paused", 1)
            return kw["member"]["member"], 1
        return _complete_worker(**kw)

    monkeypatch.setattr(runner, "_execute_member", first_worker)
    with pytest.raises(RuntimeError, match="1/3 members failed"):
        runner.run_ensemble(
            root=tmp_path, config_file="suite.yaml", size=1, workers=2, register_results=False
        )
    (output,) = (tmp_path / "output" / "ensembles").iterdir()
    assert _report(output)["status"] == "INCOMPLETE"
    assert _report(output)["pairs"][0]["comparisons"]["passive"]["status"] == "PASS"

    def second_worker(**kw):
        assert kw["member"]["role"] == "replay"
        assert kw["member"]["_resume_from_checkpoint"]
        return _complete_worker(**kw)

    monkeypatch.setattr(runner, "_execute_member", second_worker)
    runner.resume_ensemble(root=tmp_path, ensemble_dir=output, workers=2, register_results=False)
    assert _report(output)["status"] == "PASS"
