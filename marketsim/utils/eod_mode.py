"""Operational EoD optimization switch; never part of economic state."""

import os


class EodMode:
    @staticmethod
    def resolve() -> str:
        value = os.environ.get("DAEDALUS_EOD_MODE", "optimized").strip().lower()
        if value not in {"optimized", "legacy"}:
            raise ValueError("DAEDALUS_EOD_MODE must be optimized or legacy")
        return value

    @staticmethod
    def optimized() -> bool:
        return EodMode.resolve() == "optimized"
