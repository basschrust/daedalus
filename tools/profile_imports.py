"""Measure imports in fresh interpreters, without importing Daedalus here."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

TARGETS = (
    "marketsim.market.price",
    "marketsim.market.market_data.participant_view",
    "marketsim.simulator.shared_public_frame",
    "marketsim.market.execution.matching",
    "marketsim.simulator.market_executor",
    "marketsim.simulator.decision_executor",
    "marketsim.agent.noise_agent",
    "run.simulation_main",
)
PROBE = """
import importlib
import json
import sys
from time import perf_counter

before = set(sys.modules)
start = perf_counter()
importlib.import_module(sys.argv[1])
elapsed = perf_counter() - start
loaded = set(sys.modules) - before
print(json.dumps({
    "seconds": elapsed,
    "imported_modules": len(loaded),
    "heavy_modules": sorted(loaded.intersection(
        ("numpy", "pandas", "scipy", "matplotlib", "mplfinance", "duckdb", "arch",
         "marketsim.simulator.simulator", "marketsim.market.instruments",
         "marketsim.market.market_data.observation_service")
    )),
}))
"""


class ImportSample(TypedDict):
    seconds: float
    imported_modules: int
    heavy_modules: list[str]


class ImportTiming(TypedDict):
    module: str
    median_seconds: float
    samples: list[ImportSample]


class ImportProfiler:
    @staticmethod
    def measure(*, root: Path, module: str, repetitions: int) -> ImportTiming:
        if repetitions < 1:
            raise ValueError("Repetitions must be positive")
        samples: list[ImportSample] = []
        for _ in range(repetitions):
            result = subprocess.run(
                [sys.executable, "-c", PROBE, module],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
            samples.append(json.loads(result.stdout))
        return {
            "module": module,
            "median_seconds": statistics.median(sample["seconds"] for sample in samples),
            "samples": samples,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    rows = []
    for module in TARGETS:
        row = ImportProfiler.measure(
            root=args.root.resolve(), module=module, repetitions=args.repetitions
        )
        rows.append(row)
        count = statistics.median(sample["imported_modules"] for sample in row["samples"])
        print(f"{row['median_seconds']:8.3f}s | {count:5.0f} modules | {module}", flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"python": sys.version, "imports": rows}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
