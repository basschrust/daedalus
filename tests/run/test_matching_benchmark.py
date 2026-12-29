"""Correctness gates for the diagnostic, without imposing timing thresholds."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from marketsim.analysis.matching_benchmark import (
    MatchingCase,
    MatchingMismatch,
    MatchingReplay,
    MatchingWorkload,
)
from marketsim.analysis.matching_transcript import MatchingTranscript
from marketsim.market.execution.matching import PythonMatchingBackend
from marketsim.market.execution.native_matching import RustMatchingBackend
from marketsim.market.fourheap.order import Order
from marketsim.native.numeric import NativeNumericBridge
from run import benchmark_matching
from run.benchmark_matching import MatchingBenchmark


@pytest.mark.parametrize("workload", MatchingCase.WORKLOADS)
def test_frozen_inputs_and_appended_owner_priorities(workload: str) -> None:
    original = MatchingWorkload(MatchingCase(workload, "continuous", 100, 19, 67))
    expanded = MatchingWorkload(replace(original.case, agents=101))
    assert original.sha256 == MatchingWorkload(original.case).sha256
    assert original.sha256 != expanded.sha256
    for a, b in zip(original.fresh_batches(), expanded.fresh_batches(), strict=True):
        # Absolute positions may shift when an owner is appended; intents and
        # relative ordering of the original owners must remain identical.
        expected = MatchingTranscript.value(a.events)
        actual = MatchingTranscript.value(
            tuple(event for event in b.events if event.agent_id < 100)
        )
        for rows in (expected, actual):
            for row in rows:
                row.pop("seq_num", None)
        assert expected == actual
    batch = original.fresh_batches()[0]
    order = next(event for event in batch.events if isinstance(event, Order))
    order.quantity = 99999
    assert original.fingerprint() == original.sha256
    assert all(
        event.quantity != 99999
        for event in original.fresh_batches()[0].events
        if isinstance(event, Order)
    )


@pytest.mark.parametrize("workload", MatchingCase.WORKLOADS)
@pytest.mark.parametrize("mode", MatchingCase.MODES)
def test_matching_benchmark_native_acceptance(workload: str, mode: str) -> None:
    if NativeNumericBridge.load_optional() is None:
        pytest.skip("Optional native extension is not installed")
    inputs = MatchingWorkload(MatchingCase(workload, mode, 16, 20, 67))
    expected, counts = MatchingReplay.accept(inputs, PythonMatchingBackend(), RustMatchingBackend())
    digest, actual, durations = MatchingReplay.run(
        inputs, RustMatchingBackend(), expected_hash=expected
    )
    assert digest == expected and counts == actual
    assert set(durations) == set(MatchingReplay.STAGES)
    if workload == "resting":
        assert counts["executions"] == 0 and counts["final_resting"] == inputs.arrivals
    if workload == "crossing":
        assert counts["executions"] > 0 and counts["remainders"] > 0
    if workload == "mixed":
        assert all(
            counts[key] > 0
            for key in ("commands_applied", "commands_rejected", "expirations", "executions")
        )
    assert inputs.fingerprint() == inputs.sha256


class WrongMatchBackend(PythonMatchingBackend):
    def match(self, **kwargs):
        result = super().match(**kwargs)
        if result.matched_orders:
            # Same order IDs and same execution counts, different economic output.
            leg = result.matched_orders[0]
            return replace(
                result,
                matched_orders=(
                    replace(leg, cash=leg.cash + Decimal("0.01")),
                    *result.matched_orders[1:],
                ),
            )
        return result


def test_differential_gate_rejects_changed_values() -> None:
    inputs = MatchingWorkload(MatchingCase("crossing", "continuous", 6, 4, 67))
    with pytest.raises(MatchingMismatch, match=r"tick \d+, match differs"):
        MatchingReplay.accept(inputs, PythonMatchingBackend(), WrongMatchBackend())
    expected, _, _ = MatchingReplay.run(inputs, PythonMatchingBackend())
    with pytest.raises(MatchingMismatch, match="replay transcript differs"):
        MatchingReplay.run(inputs, WrongMatchBackend(), expected_hash=expected)


def test_transcript_retains_numeric_representation() -> None:
    assert MatchingTranscript.value(Decimal("0.00")) != MatchingTranscript.value(Decimal("0.0"))
    assert MatchingTranscript.value(-0.0) != MatchingTranscript.value(0.0)
    assert MatchingTranscript.value(2**62 + 1) != MatchingTranscript.value(2**62)
    assert MatchingTranscript.canonical(
        MatchingTranscript.value(True)
    ) != MatchingTranscript.canonical(MatchingTranscript.value(1))


def test_python_only_cli_without_extension(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "daedalus_native", None)
    path = tmp_path / "reference"
    args = [
        "--agents",
        "4",
        "--ticks",
        "3",
        "--workloads",
        "crossing",
        "--modes",
        "continuous",
        "--repeats",
        "1",
        "--output-dir",
        str(path),
    ]
    assert benchmark_matching.main([*args, "--python-only", "--profile"]) == 0
    summary = json.loads((path / "summary.json").read_text())
    manifest = json.loads((path / "benchmark_manifest.json").read_text())
    assert manifest["status"] == summary["status"] == "PYTHON_ONLY"
    case = summary["cases"][0]
    assert case["acceptance"] == "PYTHON_ONLY"
    assert set(case["timings"]["match"]) == {"python"}
    assert len(list(path.glob("*.prof"))) == 1
    with (path / "matching_profile.csv").open(newline="") as stream:
        profile = list(csv.DictReader(stream))
    assert profile and {row["engine"] for row in profile} == {"python"}
    assert any("match" == row["function"] for row in profile)
    # Refuse to overwrite any previous report; explicit native mode cannot fallback.
    assert benchmark_matching.main(args) == 1
    assert json.loads((path / "summary.json").read_text()) == summary
    missing = tmp_path / "missing"
    args[-1] = str(missing)
    assert benchmark_matching.main(args) == 1
    assert json.loads((missing / "summary.json").read_text())["status"] == "FAIL"


def test_failed_case_writes_failed_manifest_without_speedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(benchmark_matching, "RustMatchingBackend", WrongMatchBackend)
    directory = tmp_path / "mismatch"
    benchmark = MatchingBenchmark(
        output_dir=directory, cases=(MatchingCase("crossing", "continuous", 4, 3, 67),), repeats=1
    )
    with pytest.raises(MatchingMismatch):
        benchmark.run()
    manifest = json.loads((directory / "benchmark_manifest.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    assert manifest["status"] == summary["status"] == summary["cases"][0]["status"] == "FAIL"
    assert "timings" not in summary["cases"][0]
    with (directory / "matching_timings.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream)) == []


def test_paired_measurement_order_and_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise report mechanics without requiring native tools; actual native
    # equivalence is separately tested above. No speed threshold is asserted.
    monkeypatch.setattr(benchmark_matching, "RustMatchingBackend", PythonMatchingBackend)
    directory = tmp_path / "pairs"
    benchmark = MatchingBenchmark(
        output_dir=directory, cases=(MatchingCase("resting", "discrete", 4, 3, 67),), repeats=2
    )
    benchmark.run()
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["status"] == "PASS"
    with (directory / "matching_timings.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * 2 * len(MatchingBenchmark.SUMMARY_STAGES)
    assert {row["transcript_sha256"] for row in rows} == {summary["cases"][0]["transcript_sha256"]}
    assert [
        (row["repeat"], row["engine"], row["position"]) for row in rows if row["stage"] == "match"
    ] == [
        ("1", "python", "1"),
        ("1", "rust", "2"),
        ("2", "rust", "1"),
        ("2", "python", "2"),
    ]
    for repeat in ("1", "2"):
        for engine in ("python", "rust"):
            times = {
                row["stage"]: int(row["wall_ns"])
                for row in rows
                if row["repeat"] == repeat and row["engine"] == engine
            }
            assert times["market_core"] == sum(
                times[stage] for stage in ("expiry", "match", "publication")
            )
            assert times["total_with_depth"] == times["market_core"] + times["depth_queries"]
