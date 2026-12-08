"""One-time installer for the WIG20 full-derivative-universe update.

Run from the Daedalus root: python tools/apply_full_wig20_universe.py
Works on local feature/var_u files; refuses unknown/unexpected source shapes.
Creates .pre_full_derivatives backups, modifies the existing files in place.
This tool is not a simulation entry point.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replace_once(text: str, original: str, new: str, filename: str) -> str:
    count = text.count(original)
    if count != 1:
        raise ValueError(
            f"{filename}: expected one occurrence of anchor, got {count}: {original[:80]!r}"
        )
    return text.replace(original, new, 1)


def update(root: Path) -> list[Path]:
    changes: dict[Path, str] = {}

    def edit(path: str, function):
        file = root / path
        content = file.read_text(encoding="utf-8")
        changes[file] = function(content, path)

    def wig20(src: str, path: str) -> str:
        src = replace_once(
            src,
            '    contracts = futures_contracts(\n        conn,\n        cutoff,\n        count=int(settings.get("futures_count", 1)),\n    )\n\n',
            "    # Full active universe, independent of the requested simulation horizon.\n"
            "    contracts = futures_contracts(conn, cutoff, count=None)\n\n",
            path,
        )
        old = """    for contract in contracts.itertuples(index=False):
        frame = futures_history(
            conn,
            contract.contract_id,
            cutoff,
            sessions=lookback,
        )

        frame["symbol"] = contract.symbol
        frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")

        frames.append(frame[["symbol", "date", *OHLCV]])
"""
        new = """    usable_contract_ids = []
    for contract in contracts.itertuples(index=False):
        try:
            frame = futures_history(
                conn, contract.contract_id, cutoff, sessions=lookback
            )
        except (ValueError, KeyError, TypeError) as exc:
            print(f"WIG20: excluding future {contract.symbol}: {exc}")
            continue
        if frame.empty:
            print(f"WIG20: excluding future {contract.symbol}: no historical observations")
            continue
        usable_contract_ids.append(contract.contract_id)
        frame = frame.copy()
        frame["symbol"] = contract.symbol
        frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
        frames.append(frame[["symbol", "date", *OHLCV]])
    contracts = contracts.loc[contracts["contract_id"].isin(usable_contract_ids)].copy()
"""
        src = replace_once(src, old, new, path)
        src = replace_once(
            src,
            '        count=int(settings.get("options_count", 4)),\n',
            "        count=None,  # Every qualifying WIG20 option; no horizon-dependent cap.\n",
            path,
        )
        old = """def futures_contracts(conn, cutoff, count=3):
    frame = ikaros_queries.fetch_wig20_futures_contracts(conn, cutoff)

    frame = frame.drop_duplicates(subset=["contract_id"]).head(count)

    if len(frame) != count:
        raise ValueError(
            f"Expected {count} WIG20 futures contracts, "
            f"found {len(frame)}. "
            "Check Ikaros contract discovery."
        )

    return frame"""
        new = """def futures_contracts(conn, cutoff, count=3):
    frame = ikaros_queries.fetch_wig20_futures_contracts(conn, cutoff)
    frame = frame.drop_duplicates(subset=["contract_id"])
    if count is None:
        return frame
    if count < 0:
        raise ValueError("futures count must not be negative")
    frame = frame.head(count)
    if len(frame) != count:
        raise ValueError(
            f"Expected {count} WIG20 futures contracts, "
            f"found {len(frame)}. "
            "Check Ikaros contract discovery."
        )
    return frame"""
        return replace_once(src, old, new, path)

    def options(src: str, path: str) -> str:
        src = replace_once(src, "    count: int = 4,\n", "    count: int | None = 4,\n", path)
        src = replace_once(
            src,
            "    if count <= 0:\n        return []\n",
            "    if count is not None and count <= 0:\n        return []\n",
            path,
        )
        src = replace_once(
            src,
            '            status = "selected" if n < 3 else "eligible"\n',
            '            status = "selected" if observed > 0 else "missing_prices"\n',
            path,
        )
        src = replace_once(
            src,
            "                selected=(n < 3 and observed > 0),\n",
            "                selected=(observed > 0),\n",
            path,
        )
        src = replace_once(
            src,
            "    for n, (_, row) in enumerate(futures.iterrows()):\n",
            "    for _, row in futures.iterrows():\n",
            path,
        )
        start = src.index("    horizon_end = simulation_dates[-1]\n")
        end = src.index("    for record in coverage:\n", start)
        old = src[start:end]
        # Preserve the old behavior for explicitly capped legacy callers/tests,
        # but use a fixed, horizon-independent deterministic order for the full universe.
        original_selection = old.removeprefix("    horizon_end = simulation_dates[-1]\n\n")
        preserved = "".join(
            "    " + line if line.strip() else line
            for line in original_selection.splitlines(keepends=True)
        )
        new = (
            "    horizon_end = simulation_dates[-1]\n"
            "    if count is None:\n"
            "        candidates.sort(key=lambda c: (\n"
            '            c["expiry_date"], c["moneyness"], -c["liquidity"], c["symbol"]\n'
            "        ))\n"
            "        selected = candidates\n"
            '        selected_symbols = {c["symbol"] for c in selected}\n'
            "    else:\n" + preserved
        )
        if src.count(old) != 1:
            raise ValueError(f"{path}: option selection block not unique")
        src = src[:start] + new + src[end:]
        src = replace_once(
            src,
            '        f"Selected {len(selected)} WIG20 options (requested {count}); "\n',
            '        f"Selected {len(selected)} WIG20 options "\n'
            "        f\"(requested {count if count is not None else 'all eligible'}); \"\n",
            path,
        )
        return src

    def cache(src: str, path: str) -> str:
        src = replace_once(
            src,
            '    "wig20": ("days", "lookback_sessions", "futures_count", "options_count"),',
            '    "wig20": ("lookback_sessions",),',
            path,
        )
        src = replace_once(
            src,
            "    values = {key: settings.get(key) for key in SOURCE_FIELDS[dataset]}\n",
            "    values = {key: settings.get(key) for key in SOURCE_FIELDS[dataset]}\n"
            '    if dataset == "wig20":\n'
            "        # New policy invalidates legacy cached snapshots capped at 3 futures / 20 options.\n"
            '        values["universe_policy"] = "all_eligible_derivatives_v1"\n',
            path,
        )
        old = """        if dataset == "wig20":
            markets = list(snapshot["markets"].values())
            futures = sum(m.get("instrument_class") == "future" for m in markets)
            options = sum(m.get("instrument_class") == "option" for m in markets)
            if futures != int(settings.get("futures_count", 1)):
                return False
            if options > int(settings.get("options_count", 4)):
                return False
"""
        new = """        if dataset == "wig20":
            # Never adopt a prior capped YAML as a full-universe snapshot.
            # Legacy tests/settings using explicit caps retain their old validation.
            if "futures_count" not in settings and "options_count" not in settings:
                if "futures_count" in snapshot or "options_count" in snapshot:
                    return False
            else:
                markets = list(snapshot["markets"].values())
                futures = sum(m.get("instrument_class") == "future" for m in markets)
                options = sum(m.get("instrument_class") == "option" for m in markets)
                if futures != int(settings.get("futures_count", 1)):
                    return False
                if options > int(settings.get("options_count", 4)):
                    return False
"""
        src = replace_once(src, old, new, path)
        # Calendar length does not select instruments in WIG20.
        src = replace_once(
            src,
            '        if int(snapshot.get("days", -1)) != int(settings.get("days", 50)):\n',
            '        if dataset != "wig20" and int(snapshot.get("days", -1)) != int(settings.get("days", 50)):\n',
            path,
        )
        return src

    def security(src: str, path: str) -> str:
        anchor = "        eod_prices_df = self.repository.get_eod_prices(asset_id=self.asset_id)\n"
        change = """        eod_prices_df = self.repository.get_eod_prices(asset_id=self.asset_id)

        # An indicative/theoretical candle is not a simulated execution.
        # Retain the index benchmark, which is not an executable security.
        if self.instrument_class != "index":
            total_executed = (
                pd.to_numeric(eod_prices_df["volume"], errors="coerce").fillna(0).sum()
                if "volume" in eod_prices_df.columns
                else 0
            )
            if total_executed <= 0:
                self.logger.info(f"Skipping inactive market plot for {self.name}")
                return
"""
        return replace_once(src, anchor, change, path)

    def volumes(src: str, path: str) -> str:
        anchor = """    for asset_id in asset_ids:
        asset = df[df["asset_id"] == asset_id]
        if asset.empty:
"""
        change = """    for asset_id in asset_ids:
        asset = df[df["asset_id"] == asset_id]
        # Do not create large empty execution charts for listed but untraded contracts.
        if asset.empty or asset["volume"].sum() <= 0:
            continue
        if asset.empty:
"""
        # Preserve the old block for compatibility; the redundant branch is eliminated
        # by a second exact update to keep lint clean.
        src = replace_once(src, anchor, change, path)
        old = """        if asset.empty:
            asset = pd.DataFrame(
                [
                    {
                        "asset_id": asset_id,
                        "agent_group": "No executions",
                        "order_side": 1,
                        "executed_mode": "other",
                        "volume": 0,
                    }
                ]
            )
"""
        return replace_once(src, old, "", path)

    def yaml_file(src: str, path: str) -> str:
        return replace_once(src, "futures_count: 3\noptions_count: 20\n", "", path)

    edit("marketsim/scenarios/wig20.py", wig20)
    edit("marketsim/scenarios/wig20_options.py", options)
    edit("marketsim/database/prepared_cache.py", cache)
    edit("marketsim/market/instruments/security.py", security)
    edit("marketsim/plot/execution_volumes.py", volumes)
    edit("input/wig20.yaml", yaml_file)

    def local_validation(src: str, path: str) -> str:
        return replace_once(
            src,
            '                requested = int(settings.get("futures_count", 1))\n',
            "                # No mandatory nearest-expiry count for the full universe.\n"
            '                requested = int(settings.get("futures_count", 0))\n',
            path,
        )

    def cutoff_validation(src: str, path: str) -> str:
        return replace_once(
            src,
            '    requested_futures = int(settings.get("futures_count", 1))\n',
            "    # Do not require any particular futures series to trade on the cutoff.\n"
            '    requested_futures = int(settings.get("futures_count", 0))\n',
            path,
        )

    edit("marketsim/database/ikaros/ikaros_local.py", local_validation)
    edit("marketsim/database/ikaros/complete_cutoff.py", cutoff_validation)

    def legacy_cache_test(src: str, path: str) -> str:
        return replace_once(
            src,
            '    assert selection_signature("wig20", settings, profile1) != selection_signature(\n'
            '        "wig20", changed, profile1\n'
            "    )\n",
            '    assert selection_signature("wig20", settings, profile1) == selection_signature(\n'
            '        "wig20", changed, profile1\n'
            "    )\n",
            path,
        )

    def legacy_plot_test(src: str, path: str) -> str:
        src = replace_once(
            src,
            "def test_zero_execution_option_still_has_chart(tmp_path):\n",
            "def test_zero_execution_option_has_no_chart(tmp_path):\n",
            path,
        )
        src = replace_once(
            src,
            "    assert len(paths) == 1\n"
            "    assert paths[0].is_file()\n"
            '    assert "WIG20_CALL" in paths[0].name\n',
            '    assert paths == []\n    assert not list(tmp_path.glob("*.png"))\n',
            path,
        )
        return src

    edit("tests/run/test_prepared_cache.py", legacy_cache_test)
    edit("tests/plot/test_option_execution_plot_regression.py", legacy_plot_test)

    # Do not modify a single file until all replacements validate and compile.
    for path, content in changes.items():
        if path.suffix == ".py":
            compile(content, str(path), "exec")
    for path, content in changes.items():
        backup = path.with_suffix(path.suffix + ".pre_full_derivatives")
        if backup.exists():
            raise FileExistsError(f"Backup already exists: {backup}")
    for path, content in changes.items():
        backup = path.with_suffix(path.suffix + ".pre_full_derivatives")
        backup.write_bytes(path.read_bytes())
        path.write_text(content, encoding="utf-8")
    return list(changes)


if __name__ == "__main__":
    try:
        for path in update(ROOT):
            print(f"Updated {path.relative_to(ROOT)}")
    except (OSError, ValueError, SyntaxError) as exc:
        print(f"No update applied: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
