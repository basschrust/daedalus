"""Exercise the real trading engine, persisted ledgers and checkpoint replay."""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import yaml

from marketsim.agent.agent import Agent
from marketsim.analysis.counterfactual import compare_runs, validate_counterfactual
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import (
    InstrumentLifecycleView,
    RegisteredParticipant,
)
from marketsim.risk.daily_calibration import DailyCalibratedSimulator
from marketsim.simulator import simulator as simulator_module
from marketsim.simulator.checkpoint import resume_run, run_days
from run.profile_native import NativeProfileReport


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    directory: Path
    inputs: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class CounterfactualScenario:
    agent_count: int

    def noise_config(self) -> dict:
        return {
            "agent_class": "NoiseAgent",
            "number": self.agent_count,
            "markets": "ALL",
            "config": {
                "lam": 1.0,
                "mean_volume": 3.0,
                "stock_coverage_fraction": 1.0,
                "mean_spread": 0.0,
                "initial_cash": {"PLN": 100000},
            },
        }

    def config(self) -> dict:
        return {
            "seed": 67,
            "days": 2,
            "sim_time": 12,
            "lob_plot_interval": 1000,
            "markets": {
                "PKO": {
                    "name": "PKO",
                    "symbol": "PKO",
                    "reference_price": 100,
                    "market_type": "continuous",
                },
                "PZU": {
                    "name": "PZU",
                    "symbol": "PZU",
                    "reference_price": 50,
                    "market_type": "continuous",
                },
            },
            "agents": {"noise": self.noise_config()},
        }

    def run(
        self,
        *,
        directory: Path,
        added: dict | None = None,
        pause: bool = False,
        perturbation: int = 0,
        workers: int = 1,
        market_workers: int = 1,
        backend: str = "auto",
        resume_backend: str = "auto",
        public_transport: str = "auto",
        resume_public_transport: str = "auto",
        market_backend: str = "auto",
        resume_market_backend: str = "auto",
    ) -> ScenarioResult:
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            with pytest.MonkeyPatch.context() as monkeypatch:
                # Suppress only expensive report plots; retain real economics,
                # actor registration, matching, EOD persistence and checkpoints.
                monkeypatch.setattr(Agent, "show_summary", lambda self: None)
                monkeypatch.setattr(Security, "show_summary", lambda self: None)
                monkeypatch.setattr(
                    simulator_module, "plot_execution_volumes_by_asset", lambda *a, **k: None
                )
                monkeypatch.delenv("DAEDALUS_ENSEMBLE_WORKER", raising=False)
                monkeypatch.setenv("DAEDALUS_CHECKPOINT_EVERY", "1")
                monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", backend)
                monkeypatch.setenv("DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT", public_transport)
                monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", str(workers))
                monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", market_backend)
                monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", str(market_workers))
                directory.mkdir()
                settings = self.config()
                if added is not None:
                    settings["agents"]["extra"] = deepcopy(added)
                (directory / "market_structure.yaml").write_text(
                    yaml.safe_dump(settings, sort_keys=False), encoding="utf-8"
                )
                # Different process-global RNG consumption is a technical perturbation.
                # The registered actors must ignore it.
                random.seed(100 + perturbation)
                np.random.seed(200 + perturbation)
                for _ in range(perturbation):
                    random.random()
                    np.random.random()
                sim = DailyCalibratedSimulator(output_dir=directory, **settings)
                for agent in sim.agents.values():
                    assert all(
                        type(view) is InstrumentLifecycleView for view in agent.markets.values()
                    )
                for market in sim.markets.values():
                    assert all(
                        type(member) is RegisteredParticipant for member in market.agents.values()
                    )
                # Sample the actual registered agents' addressed inputs at corresponding
                # logical coordinates, including draws on the second simulation day.
                random_inputs = tuple(
                    tuple(
                        int(
                            sim.agents[i]
                            .rng_streams.at(purpose, asset_id=asset, day=day, tick=tick)
                            .bit_generator.random_raw()
                        )
                        for asset in (0, 1)
                        for purpose in ("activity", "order_quantity", "price_offset")
                        for day in (0, 1)
                        for tick in (0, 7)
                    )
                    for i in range(self.agent_count)
                )
                if pause:
                    assert not run_days(simulator=sim, stop_after_day=1)
                    random.seed(999)
                    np.random.seed(888)
                    assert sim._agent_decision_executor is None
                    assert getattr(sim, "_market_execution_executor", None) is None
                    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", resume_backend)
                    monkeypatch.setenv(
                        "DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT", resume_public_transport
                    )
                    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "2")
                    monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", resume_market_backend)
                    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "1")
                    assert resume_run(run_dir=directory)
                else:
                    assert run_days(simulator=sim)
                return ScenarioResult(directory=directory, inputs=random_inputs)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


@dataclass(frozen=True, slots=True)
class CounterfactualReference:
    scenario: CounterfactualScenario
    baseline: ScenarioResult


@pytest.fixture(scope="module", params=[6, 100])
def counterfactual_reference(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> CounterfactualReference:
    scenario = CounterfactualScenario(agent_count=request.param)
    root = tmp_path_factory.mktemp(f"counterfactual_{scenario.agent_count}")
    baseline = scenario.run(directory=root / "baseline")
    # Only the terminal checkpoint is shared; comparison opens it read-only.
    return CounterfactualReference(scenario=scenario, baseline=baseline)


def test_counterfactual_passive_and_active_controls(
    tmp_path: Path, counterfactual_reference: CounterfactualReference
) -> None:
    scenario = counterfactual_reference.scenario
    baseline = counterfactual_reference.baseline
    passive = scenario.run(
        directory=tmp_path / "passive",
        added={"agent_class": "PassiveAgent", "number": 1, "markets": "ALL"},
        perturbation=21,
        workers=4,
        market_workers=2,
    )
    # Positive control: an ordinary active agent demonstrates sensitivity
    # to real order flow. An additional single agent cannot satisfy the
    # default minimum of three agents per stock, so set it explicitly.
    noise = scenario.noise_config()
    active_group = {
        **noise,
        "number": 1,
        "config": {**noise["config"], "min_noise_agents_per_stock": 1},
    }
    active = scenario.run(
        directory=tmp_path / "active", added=active_group, perturbation=51, market_workers=2
    )
    assert baseline.inputs == passive.inputs == active.inputs
    control, intervention = validate_counterfactual(
        baseline.directory, passive.directory, active.directory, require_risk_replay=True
    )
    assert control.passed and control.matches == (True, True, True)
    assert control.risk is not None and control.risk.matches
    assert intervention.risk is None
    assert control.added_agents == 1 and control.added_orders == 0
    assert control.baseline_hashes[1].rows > 0
    assert intervention.added_orders > 0 and not intervention.matches[2]
    assert intervention.status in {
        "EXECUTION_OR_PRICE_EFFECT_OBSERVED",
        "ORDER_FLOW_DIFFERENCE_ONLY",
    }


@dataclass(frozen=True, slots=True)
class ReplayCase:
    workers: int = 1
    market_workers: int = 1
    perturbation: int = 0
    backend: str = "auto"
    resume_backend: str = "auto"
    market_backend: str = "auto"
    resume_market_backend: str = "auto"
    public_transport: str = "auto"
    resume_public_transport: str = "auto"


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ReplayCase(
                workers=3,
                market_workers=2,
                perturbation=37,
                backend="process",
                resume_backend="serial",
                market_backend="process",
                resume_market_backend="serial",
            ),
            id="process_to_serial",
        ),
        pytest.param(
            ReplayCase(
                perturbation=37,
                backend="serial",
                resume_backend="process",
                market_backend="serial",
                resume_market_backend="process",
            ),
            id="serial_to_process",
        ),
        pytest.param(
            ReplayCase(
                workers=4,
                market_workers=2,
                public_transport="shared",
                resume_public_transport="pipe",
            ),
            id="shared_to_pipe",
        ),
    ],
)
def test_counterfactual_checkpoint_replay(
    tmp_path: Path, counterfactual_reference: CounterfactualReference, case: ReplayCase
) -> None:
    baseline = counterfactual_reference.baseline
    replay = counterfactual_reference.scenario.run(
        directory=tmp_path / "replay",
        pause=True,
        perturbation=case.perturbation,
        workers=case.workers,
        market_workers=case.market_workers,
        backend=case.backend,
        resume_backend=case.resume_backend,
        public_transport=case.public_transport,
        resume_public_transport=case.resume_public_transport,
        market_backend=case.market_backend,
        resume_market_backend=case.resume_market_backend,
    )
    assert replay.inputs == baseline.inputs
    assert compare_runs(baseline.directory, replay.directory, mode="replay").passed


def test_sampled_passive_checkpoint_control(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    counterfactual_reference: CounterfactualReference,
) -> None:
    """Sampling cannot change common-agent RNG, risk or economics on resume."""
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "true")
    monkeypatch.setenv("DAEDALUS_PROFILE_NATIVE", "true")
    monkeypatch.setenv("DAEDALUS_PROFILE_NATIVE_EVERY", "4")
    candidate = counterfactual_reference.scenario.run(
        directory=tmp_path / "sampled_passive",
        added={"agent_class": "PassiveAgent", "number": 1, "markets": "ALL"},
        pause=True,
        workers=3,
        market_workers=2,
        resume_backend="serial",
        resume_market_backend="serial",
    )
    baseline = counterfactual_reference.baseline
    assert candidate.inputs == baseline.inputs
    result = compare_runs(
        baseline.directory, candidate.directory, mode="passive", require_risk_replay=True
    )
    assert result.passed and result.added_agents == 1 and result.added_orders == 0
    assert result.risk is not None and result.risk.matches
    coverage = NativeProfileReport.build(source=candidate.directory)["function_coverage"]
    assert coverage["coordinator.tick"]["sampled_invocations"] == 6
    assert coverage["coordinator.tick"]["total_invocations"] == 24
    for scope, workers in (("agent_worker.decision", 3), ("market_worker.match", 2)):
        data = coverage[scope]
        assert data["sampled_invocations"] == 3 * workers
        assert data["total_invocations"] == 12 * workers
        assert [row["day"] for row in data["days"]] == [0]
