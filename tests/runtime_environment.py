"""Operational defaults shared by pytest and its timing report."""

import json
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Mapping


class TestRuntimeEnvironment:
    DEFAULTS: ClassVar[Mapping[str, str]] = MappingProxyType(
        json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    )
