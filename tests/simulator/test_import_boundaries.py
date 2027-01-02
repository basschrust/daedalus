"""Fresh-interpreter import contracts for the isolated execution paths."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

COORDINATOR_MODULES = (
    "marketsim.simulator.simulator",
    "marketsim.market.instruments",
    "marketsim.market.market_data.observation_service",
    "marketsim.database",
    "marketsim.plot",
    "marketsim.risk",
    "marketsim.agent",
    "run.simulation_main",
)
HEAVY_LIBRARIES = ("pandas", "scipy", "matplotlib", "mplfinance", "duckdb", "arch")
# Observation values may use order side codes, but must never load the book.
OBSERVATION_FORBIDDEN = (
    "numpy",
    *HEAVY_LIBRARIES,
    *COORDINATOR_MODULES,
    "marketsim.market.fourheap",
)


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("marketsim.market.price", ("numpy", *HEAVY_LIBRARIES, *COORDINATOR_MODULES)),
        (
            "marketsim.plot.report_tasks",
            (
                "numpy",
                *HEAVY_LIBRARIES,
                *(module for module in COORDINATOR_MODULES if module != "marketsim.plot"),
                "marketsim.plot.report_session",
            ),
        ),
        ("marketsim.market.order_side", OBSERVATION_FORBIDDEN),
        ("marketsim.market.market_data.order_flow_view", OBSERVATION_FORBIDDEN),
        ("marketsim.market.market_data.participant_view", OBSERVATION_FORBIDDEN),
        ("marketsim.simulator.decision_shared_inputs", OBSERVATION_FORBIDDEN),
        ("marketsim.simulator.observation_pickle", OBSERVATION_FORBIDDEN),
        ("marketsim.simulator.decision_public_transport", OBSERVATION_FORBIDDEN),
        ("marketsim.simulator.decision_private_transport", OBSERVATION_FORBIDDEN),
        (
            "marketsim.simulator.shared_public_frame",
            ("numpy", *HEAVY_LIBRARIES, *COORDINATOR_MODULES),
        ),
        ("marketsim.market.execution.matching", (*HEAVY_LIBRARIES, *COORDINATOR_MODULES)),
        ("marketsim.simulator.market_executor", (*HEAVY_LIBRARIES, *COORDINATOR_MODULES)),
        ("marketsim.simulator.decision_executor", (*HEAVY_LIBRARIES, *COORDINATOR_MODULES)),
        (
            "marketsim.agent.noise_agent",
            (
                "marketsim.agent.hbl_agent",
                "marketsim.agent.option_market_maker_zoh",
                "marketsim.market.instruments",
                "marketsim.market.market_data.observation_service",
                "marketsim.simulator.simulator",
                "run.simulation_main",
            ),
        ),
    ],
)
def test_fresh_import_does_not_load_unrelated_subsystems(
    module: str, forbidden: tuple[str, ...]
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib, json, sys; "
            "importlib.import_module(sys.argv[1]); "
            "print(json.dumps(sorted(sys.modules)))",
            module,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    loaded = set(json.loads(result.stdout))
    assert module in loaded
    unexpected = sorted(
        name
        for name in loaded
        if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)
    )
    assert not unexpected, f"{module} imports unrelated modules: {unexpected}"
