"""Managed matching selection: no fallback, real worker ownership, exact economics."""

import pickle
from pathlib import Path

import pandas as pd
import pytest

from marketsim.market.execution.backend_spec import MatchingBackendSpec
from marketsim.market.execution.matching import PythonMatchingBackend
from marketsim.market.execution.native_matching import RustMatchingBackend
from marketsim.market.execution.remote_book import RemoteBook
from marketsim.native.numeric import NativeNumericBridge
from marketsim.simulator.market_backend import MarketExecutionBackendFactory
from marketsim.simulator.market_executor import MarketSeed
from tests.simulator.test_eod_scalability import run_mixed
from tests.simulator.test_market_workers import command_scenario, scenario
from tests.simulator.test_process_decisions import experiment


def test_lazy_default_and_portable_native_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_native_load() -> None:
        pytest.fail("Python selection must not load the optional extension")

    monkeypatch.setattr(NativeNumericBridge, "require", staticmethod(unexpected_native_load))
    monkeypatch.delenv(MatchingBackendSpec.ENV)
    assert type(MatchingBackendSpec.configured().create()) is PythonMatchingBackend
    monkeypatch.setenv(MatchingBackendSpec.ENV, " Rust ")
    selected = MatchingBackendSpec.configured()
    seed = MarketSeed(1, selected, {})
    assert pickle.loads(pickle.dumps(seed)) == seed
    for scheduler, workers in (("serial", "1"), ("process", "1"), ("auto", "3")):
        monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", scheduler)
        monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", workers)
        # Merely creating the scheduler never constructs a native engine.
        executor = MarketExecutionBackendFactory.create(tradable_count=3)
        assert executor.matching == selected
        assert executor.worker_pids == ()
        executor.close()


@pytest.mark.parametrize("value", ["", "auto", "process", "typo"])
def test_invalid_matching_selection(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(MatchingBackendSpec.ENV, value)
    with pytest.raises(ValueError, match=MatchingBackendSpec.ENV):
        MatchingBackendSpec.configured()


@pytest.mark.parametrize("scheduler", ["serial", "process"])
def test_unavailable_native_aborts_before_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheduler: str
) -> None:
    if scheduler == "process" and NativeNumericBridge.load_optional() is not None:
        pytest.skip("Missing-extension subprocess case requires Python-only environment")
    monkeypatch.setenv(MatchingBackendSpec.ENV, "rust")
    monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", scheduler)
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "1")
    if scheduler == "serial":
        monkeypatch.setattr(NativeNumericBridge, "load_optional", staticmethod(lambda: None))
    sim = scenario(root=tmp_path)
    try:
        sim.sod(day=0)

        def unexpected_decision(**kwargs: object) -> None:
            pytest.fail("Decision phase was entered with no matching engine")

        monkeypatch.setattr(sim, "_dispatch_decisions", unexpected_decision)
        with pytest.raises(RuntimeError, match="daedalus_native extension is not installed"):
            sim.step()
        assert sim._session_state == "failed"
        assert sim._market_execution_executor is None
        assert sim._agent_decision_executor is None
        assert all(not isinstance(market.order_book, RemoteBook) for market in sim.markets.values())
        assert all(not market._audit.executions for market in sim.markets.values())
    finally:
        sim._close_workers()
        sim.close_loggers()
        sim.repository.connection.close()


def require_native() -> None:
    if NativeNumericBridge.load_optional() is None:
        pytest.skip("Optional native extension is not installed")


def test_configured_native_commands_in_serial_and_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_native()
    reference = command_scenario(
        root=tmp_path / "python", workers=1, backend="serial", monkeypatch=monkeypatch
    )
    monkeypatch.setenv(MatchingBackendSpec.ENV, "rust")
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "true")
    monkeypatch.setenv("DAEDALUS_PROFILE_NATIVE", "true")
    for scheduler, workers in (("serial", 1), ("process", 1), ("process", 2)):
        root = tmp_path / f"{scheduler}_{workers}"
        with monkeypatch.context() as settings:
            if scheduler == "process":

                def reject_coordinator_native() -> None:
                    pytest.fail("Coordinator must not instantiate a native matcher for a worker")

                # Spawned children do not inherit this patch.
                settings.setattr(
                    NativeNumericBridge, "require", staticmethod(reject_coordinator_native)
                )
            assert (
                command_scenario(
                    root=root, workers=workers, backend=scheduler, monkeypatch=settings
                )
                == reference
            )
        rows = pd.read_csv(root / "native_component_timings.csv")
        scope = "coordinator.tick" if scheduler == "serial" else "market_worker.match"
        selected = rows.loc[rows.scope == scope]
        # Both implementations use the common ordered driver. Every one of
        # the 2 markets x 4 ticks must also enter the native override.
        assert (
            selected.loc[
                selected.function.eq(RustMatchingBackend.match.__qualname__), "calls"
            ].sum()
            == 8
        )
        assert (
            selected.loc[
                selected.function.eq(PythonMatchingBackend.match.__qualname__), "calls"
            ].sum()
            == 8
        )


def test_configured_rust_mixed_workers_exact_economics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_native()
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    reference = experiment(root=tmp_path / "python", workers=1, monkeypatch=monkeypatch)
    monkeypatch.setenv(MatchingBackendSpec.ENV, "rust")
    assert (
        experiment(
            root=tmp_path / "rust",
            workers=2,
            market_workers=3,
            public_transport="shared",
            monkeypatch=monkeypatch,
        )
        == reference
    )


def test_configured_rust_persisted_economics_and_risk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_native()
    reference = run_mixed(
        root=tmp_path / "python",
        mode="optimized",
        workers=1,
        audited=True,
        resume=False,
        monkeypatch=monkeypatch,
    )
    monkeypatch.setenv(MatchingBackendSpec.ENV, "rust")
    for workers in (1, 2):
        assert (
            run_mixed(
                root=tmp_path / f"rust_{workers}",
                mode="optimized",
                workers=workers,
                audited=True,
                # Basic EoD serialization smoke for the live serial binding.
                # Multi-engine continuation acceptance is a separate step.
                resume=workers == 1,
                monkeypatch=monkeypatch,
            )
            == reference
        )
