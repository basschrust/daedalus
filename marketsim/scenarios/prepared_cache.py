"""Prepared market-data cache with Daedalus dataset/scenario catalog.

Keep the historical import surface used by simulation_main. DB SQL lives in
marketsim.database; no new entry point or YAML setting is needed.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import yaml

from marketsim.database.dataset_catalog import initialize_catalog, register_snapshot_memberships
from marketsim.database.prepared_cache import (
    PreparedDatasetCache as _BasePreparedDatasetCache,
    required_cutoff,
    selection_signature,
)


class PreparedDatasetCache(_BasePreparedDatasetCache):
    @staticmethod
    def _init_tables(conn: Any) -> None:
        _BasePreparedDatasetCache._init_tables(conn)
        initialize_catalog(conn)

    def record_preparation(self, *, dataset: str, settings: dict, yaml_name: str) -> None:
        """Record normal snapshot and an exact cutoff-date universe observation."""
        super().record_preparation(dataset=dataset, settings=settings, yaml_name=yaml_name)
        path = self.input_dir / yaml_name
        snapshot = yaml.safe_load(path.read_text(encoding="utf-8"))
        cutoff = date.fromisoformat(str(snapshot["historical_prices"]["cutoff_date"]))
        markets = snapshot["markets"]
        if not isinstance(markets, dict):
            raise ValueError("Prepared scenario has no market definition")
        register_snapshot_memberships(
            db_path=self.db_path,
            dataset=dataset,
            markets=markets,
            cutoff=cutoff,
        )


__all__ = ["PreparedDatasetCache", "required_cutoff", "selection_signature"]
