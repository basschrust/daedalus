"""Portable matching-engine selection, independent of market scheduling."""

from __future__ import annotations

import os
from dataclasses import dataclass

from marketsim.market.execution.matching import MatchingBackend, PythonMatchingBackend
from marketsim.market.execution.native_matching import RustMatchingBackend


@dataclass(frozen=True, slots=True)
class MatchingBackendSpec:
    """Only deployment data crosses a process boundary; never a native handle."""

    name: str = "python"

    ENV = "DAEDALUS_MATCHING_BACKEND"

    def __post_init__(self) -> None:
        if self.name not in ("python", "rust"):
            raise ValueError(f"{self.ENV} must be python or rust")

    @staticmethod
    def configured() -> MatchingBackendSpec:
        return MatchingBackendSpec(
            os.environ.get(MatchingBackendSpec.ENV, "python").strip().lower()
        )

    def create(self) -> MatchingBackend:
        """Construct in the matching owner's process; explicit Rust is strict."""
        if self.name == "rust":
            return RustMatchingBackend()
        return PythonMatchingBackend()
