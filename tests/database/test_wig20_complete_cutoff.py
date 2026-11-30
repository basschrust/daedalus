"""Stale futures must move WIG20 preparation back to the last complete day."""

from datetime import date

import pandas as pd
import pytest

from marketsim.database.ikaros import complete_cutoff


class RecordingCursor:
    def __init__(self):
        self.calls = []
        self.description = [("session_date",)]

    def execute(self, sql, params=()):
        self.calls.append((sql, tuple(params)))
        return self

    def close(self):
        pass

    def fetchall(self):
        return []


class FakeConnection:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def cursor(self):
        return RecordingCursor()


def test_cutoff_adapter_only_binds_candidate_date_discovery():
    recorder = RecordingCursor()
    cursor = complete_cutoff._CappedCursor(cursor=recorder, cutoff=date(2026, 11, 26))
    cursor.execute(
        'SELECT DISTINCT TO_DATE("DATE") AS SESSION_DATE FROM PRICES '
        'WHERE TO_DATE("DATE") <= %s ORDER BY SESSION_DATE DESC LIMIT 90',
        (date(2026, 11, 27),),
    )
    assert recorder.calls[-1][1] == (date(2026, 11, 26),)
    cursor.execute("SELECT * FROM PRICES WHERE DATE <= %s", (date(2026, 11, 27),))
    assert recorder.calls[-1][1] == (date(2026, 11, 27),)


def test_stale_futures_fall_back_one_session(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        complete_cutoff, "CachedIkarosConnection", lambda *, cache_path: FakeConnection()
    )

    def resolve(conn, sessions, *, non_trading_dates):
        calls.append((conn.cutoff, sessions))
        return conn.cutoff, object(), {}, 4000.0

    monkeypatch.setattr(complete_cutoff.wig20, "resolve", resolve)
    monkeypatch.setattr(
        complete_cutoff.wig20,
        "futures_contracts",
        lambda conn, cutoff, *, count: pd.DataFrame(
            {"contract_id": [1, 2, 3], "symbol": ["F1", "F2", "F3"]}
        ),
    )

    def history(conn, contract_id, cutoff, *, sessions):
        latest = date(2026, 11, 26)
        return pd.DataFrame({"date": [latest]})

    monkeypatch.setattr(complete_cutoff, "futures_history", history)
    cutoff, rejected = complete_cutoff.latest_complete_wig20_cutoff(
        cache_path=tmp_path / "market_cache.duckdb",
        latest_index_date=date(2026, 11, 27),
        settings={"lookback_sessions": 252, "futures_count": 3},
    )
    assert cutoff == date(2026, 11, 26)
    assert [row[0] for row in calls] == [date(2026, 11, 27), date(2026, 11, 26)]
    assert "F1: latest futures close 2026-11-26" in rejected[0]


def test_no_downgrade_when_all_futures_current(monkeypatch, tmp_path):
    monkeypatch.setattr(
        complete_cutoff, "CachedIkarosConnection", lambda *, cache_path: FakeConnection()
    )
    monkeypatch.setattr(
        complete_cutoff.wig20,
        "resolve",
        lambda conn, sessions, *, non_trading_dates: (conn.cutoff, None, {}, 4000.0),
    )
    monkeypatch.setattr(
        complete_cutoff.wig20,
        "futures_contracts",
        lambda *args, **kwargs: pd.DataFrame({"contract_id": [1], "symbol": ["F1"]}),
    )
    monkeypatch.setattr(
        complete_cutoff,
        "futures_history",
        lambda conn, contract_id, cutoff, *, sessions: pd.DataFrame({"date": [cutoff]}),
    )
    cutoff, rejected = complete_cutoff.latest_complete_wig20_cutoff(
        cache_path=tmp_path / "market_cache.duckdb",
        latest_index_date=date(2026, 11, 27),
        settings={"lookback_sessions": 252, "futures_count": 1},
    )
    assert cutoff == date(2026, 11, 27)
    assert rejected == []


@pytest.mark.parametrize(
    "issues, expected",
    [
        (["FW20Z26: last derivative close 2026-11-26 (target 2026-11-27)"], True),
        (["PZU.WA: last close 2026-11-26 (target 2026-11-27)"], True),
        (["DERIVATIVE_CONTRACTS missing columns: ['MULTIPLIER']"], False),
        (["No WIG20 option has four historical price sessions"], False),
        (["INDEX_CONSTITUENTS missing columns: ['WEIGHT']"], False),
        ([], False),
    ],
)
def test_only_freshness_issues_allow_fallback(issues, expected):
    assert complete_cutoff.freshness_only_issues(issues) is expected
