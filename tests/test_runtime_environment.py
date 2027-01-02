"""Protect tests from local simulation settings without disabling explicit overrides."""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from tests.reference_snapshot import ReferenceSnapshot
from tests.runtime_environment import TestRuntimeEnvironment


def test_runtime_defaults_take_precedence_over_dotenv(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DAEDALUS_AGENT_WORKERS=16\n"
        "DAEDALUS_MARKET_WORKERS=16\n"
        "DAEDALUS_MATCHING_BACKEND=rust\n"
        "DAEDALUS_PROFILE_PHASES=true\n"
        "DAEDALUS_PROFILE_NATIVE=true\n"
        "DAEDALUS_PROFILE_NATIVE_EVERY=99\n"
        "DAEDALUS_PROFILE_NATIVE_SCOPES=coordinator.tick\n"
        "RECONCILE_ACCOUNTING=true\n",
        encoding="utf-8",
    )
    load_dotenv(env_file)
    assert {
        key: os.environ[key] for key in TestRuntimeEnvironment.DEFAULTS
    } == TestRuntimeEnvironment.DEFAULTS


def test_explicit_runtime_overrides_are_scoped() -> None:
    with pytest.MonkeyPatch.context() as settings:
        settings.setenv("DAEDALUS_AGENT_WORKERS", "4")
        settings.setenv("DAEDALUS_PROFILE_PHASES", "true")
        settings.setenv("DAEDALUS_PROFILE_NATIVE", "true")
        assert os.environ["DAEDALUS_AGENT_WORKERS"] == "4"
        assert os.environ["DAEDALUS_PROFILE_NATIVE"] == "true"
    assert os.environ["DAEDALUS_AGENT_WORKERS"] == "1"
    assert os.environ["DAEDALUS_PROFILE_NATIVE"] == "false"


def test_reference_snapshot_is_detached_from_source_and_consumers() -> None:
    original = {"values": [1, 2]}
    snapshot = ReferenceSnapshot.capture(result=original)
    original["values"].append(3)
    consumer = snapshot.restore()
    consumer["values"].append(4)
    assert snapshot.restore() == {"values": [1, 2]}
