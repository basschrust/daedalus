"""Native matching equivalence in managed and explicitly injected runs."""

from pathlib import Path
from typing import Literal

import pytest

from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.matching import MarketBatch, MatchingBook, MatchResult
from marketsim.market.execution.native_matching import RustMatchingBackend, RustMatchingBook
from marketsim.market.instruments import security
from marketsim.native.numeric import NativeNumericBridge
from marketsim.utils.distributed_ids import order_owner
from marketsim.utils.phase_timings import PhaseTimings
from tests.simulator.test_eod_scalability import run_mixed
from tests.simulator.test_parallel_queue_scaling import ScriptedArrivalScenario


def test_native_serial_matching_matches_economics_and_risk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if NativeNumericBridge.load_optional() is None:
        pytest.skip("Optional native extension is not installed")
    # Prove actual matching ran; do not accept a fallback to FourHeap.
    calls: list[int] = []
    executions: list[int] = []

    class TracedRustBackend(RustMatchingBackend):
        def match(
            self,
            *,
            batch: MarketBatch,
            book: MatchingBook,
            audit: ExchangeAudit,
            timings: PhaseTimings,
        ) -> MatchResult:
            assert isinstance(book, RustMatchingBook)
            calls.append(batch.asset_id)
            before = len(audit.executions)
            result = super().match(batch=batch, book=book, audit=audit, timings=timings)
            executions.append(len(audit.executions) - before)
            return result

    # Both simulations execute the real strategies, barriers, settlement,
    # daily risk calibration and accounting reconciliation.
    with monkeypatch.context() as settings:
        reference = run_mixed(
            root=tmp_path / "python",
            mode="optimized",
            workers=1,
            audited=True,
            resume=False,
            monkeypatch=settings,
        )
    with monkeypatch.context() as settings:
        settings.setattr(security, "PythonMatchingBackend", TracedRustBackend)
        native = run_mixed(
            root=tmp_path / "rust",
            mode="optimized",
            workers=1,
            audited=True,
            resume=False,
            monkeypatch=settings,
        )
    assert calls and sum(executions) > 0
    assert native == reference


def test_native_worker_100_to_101_priorities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if NativeNumericBridge.load_optional() is None:
        pytest.skip("Optional native extension is not installed")
    # Keep the existing seeded arrival construction and phase controller.
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "serial")
    monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", "serial")
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "true")

    def run(name: str, *, extra: Literal["none", "passive", "active"], native: bool) -> list:
        with monkeypatch.context() as settings:
            workers = (2 if extra == "passive" else 3) if native else 1
            settings.setenv("DAEDALUS_MATCHING_BACKEND", "rust" if native else "python")
            settings.setenv("DAEDALUS_MARKET_BACKEND", "process" if native else "serial")
            settings.setenv("DAEDALUS_MARKET_WORKERS", str(workers))
            scenario = ScriptedArrivalScenario(root=tmp_path / name, extra=extra, reverse=False)
            return scenario.run(workers=workers, monkeypatch=settings)

    reference = run("python", extra="none", native=False)
    reference_active = run("python_active", extra="active", native=False)
    candidate = run("rust", extra="none", native=True)
    passive = run("rust_passive", extra="passive", native=True)
    active = run("rust_active", extra="active", native=True)
    assert candidate == reference == passive
    assert active == reference_active
    for original_tick, extended_tick in zip(candidate, active, strict=True):
        for identity, original_market in original_tick.items():
            original = original_market["ordering"]
            extended = extended_tick[identity]["ordering"]
            assert original["seed"] == extended["seed"]
            assert len(extended["shuffled_ids"]) == 101
            assert len(original["shuffled_ids"]) == 100
            assert (
                tuple(
                    (kind, event_identity)
                    for kind, event_identity in extended["shuffled_events"]
                    if (order_owner(event_identity) if kind == "Order" else event_identity[0]) < 100
                )
                == original["shuffled_events"]
            )
