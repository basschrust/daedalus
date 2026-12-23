"""Exercise the real trading engine, persisted ledgers and checkpoint replay."""

from __future__ import annotations

import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from marketsim.analysis.counterfactual import compare_runs, validate_counterfactual
from marketsim.market.market_data.lifecycle_view import (
    InstrumentLifecycleView,
    RegisteredParticipant,
)


@pytest.mark.parametrize("agent_count", [6, 100])
def test_counterfactual_trading_and_checkpoint_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent_count: int
) -> None:
    pytest.importorskip("duckdb")
    from marketsim.agent.agent import Agent
    from marketsim.market.instruments.security import Security
    from marketsim.risk.daily_calibration import DailyCalibratedSimulator
    from marketsim.simulator import simulator as simulator_module
    from marketsim.simulator.checkpoint import resume_run, run_days

    # Do not mock any economic inputs, actor registration, matching, EOD
    # persistence or checkpoint code. Suppress only expensive report plots.
    monkeypatch.setattr(Agent, "show_summary", lambda self: None)
    monkeypatch.setattr(Security, "show_summary", lambda self: None)
    monkeypatch.setattr(simulator_module, "plot_execution_volumes_by_asset", lambda *a, **k: None)
    monkeypatch.delenv("DAEDALUS_ENSEMBLE_WORKER", raising=False)
    monkeypatch.setenv("DAEDALUS_CHECKPOINT_EVERY", "0")
    noise = {
        "agent_class": "NoiseAgent",
        "number": agent_count,
        "markets": "ALL",
        "config": {
            "lam": 1.0,
            "mean_volume": 3.0,
            "stock_coverage_fraction": 1.0,
            "mean_spread": 0.0,
            "initial_cash": {"PLN": 100000},
        },
    }
    config = {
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
        "agents": {"noise": noise},
    }

    monkeypatch.setenv("DAEDALUS_CHECKPOINT_EVERY", "1")

    def run(
        name: str,
        *,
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
    ) -> tuple[Path, tuple]:
        monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", backend)
        monkeypatch.setenv("DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT", public_transport)
        monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", str(workers))
        monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", market_backend)
        monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", str(market_workers))
        directory = tmp_path / name
        directory.mkdir()
        settings = deepcopy(config)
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
            assert all(type(view) is InstrumentLifecycleView for view in agent.markets.values())
        for market in sim.markets.values():
            assert all(type(member) is RegisteredParticipant for member in market.agents.values())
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
            for i in range(agent_count)
        )
        if pause:
            assert not run_days(simulator=sim, stop_after_day=1)
            random.seed(999)
            np.random.seed(888)
            assert sim._agent_decision_executor is None
            assert getattr(sim, "_market_execution_executor", None) is None
            monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", resume_backend)
            monkeypatch.setenv("DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT", resume_public_transport)
            monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "2")
            monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", resume_market_backend)
            monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "1")
            assert resume_run(run_dir=directory)
        else:
            assert run_days(simulator=sim)
        return directory, random_inputs

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        baseline, inputs_a = run("baseline")
        passive, inputs_b = run(
            "passive",
            added={"agent_class": "PassiveAgent", "number": 1, "markets": "ALL"},
            perturbation=21,
            workers=4,
            market_workers=2,
        )
        replay, inputs_replay = run(
            "replay",
            pause=True,
            perturbation=37,
            workers=3,
            market_workers=2,
            backend="process",
            resume_backend="serial",
            market_backend="process",
            resume_market_backend="serial",
        )
        inverse_replay, inputs_inverse = run(
            "inverse_replay",
            pause=True,
            perturbation=37,
            workers=1,
            backend="serial",
            resume_backend="process",
            market_backend="serial",
            resume_market_backend="process",
        )
        transport_replay, inputs_transport = run(
            "transport_replay",
            pause=True,
            workers=4,
            market_workers=2,
            public_transport="shared",
            resume_public_transport="pipe",
        )
        # Positive control: an ordinary active agent is enough to demonstrate
        # that the validation workflow is sensitive to real order flow.
        # Coverage is enforced per group; one additional agent cannot satisfy
        # the default minimum of three agents per stock.
        active_group = {
            **noise,
            "number": 1,
            "config": {**noise["config"], "min_noise_agents_per_stock": 1},
        }
        active, inputs_c = run("active", added=active_group, perturbation=51, market_workers=2)
        assert (
            inputs_a == inputs_b == inputs_replay == inputs_inverse == inputs_transport == inputs_c
        )
        control, intervention = validate_counterfactual(
            baseline, passive, active, require_risk_replay=True
        )
        assert control.passed and control.matches == (True, True, True)
        assert control.risk is not None and control.risk.matches
        assert intervention.risk is None
        assert control.added_agents == 1 and control.added_orders == 0
        assert control.baseline_hashes[1].rows > 0
        assert compare_runs(baseline, replay, mode="replay").passed
        assert compare_runs(baseline, inverse_replay, mode="replay").passed
        assert compare_runs(baseline, transport_replay, mode="replay").passed
        assert intervention.added_orders > 0 and not intervention.matches[2]
        assert intervention.status in {
            "EXECUTION_OR_PRICE_EFFECT_OBSERVED",
            "ORDER_FLOW_DIFFERENCE_ONLY",
        }
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
