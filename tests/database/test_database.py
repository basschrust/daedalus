from decimal import Decimal

import pandas as pd
import pytest

from marketsim.agent.agent import Agent
from marketsim.database.connectors.duckdb_storage import Repository
from marketsim.market.instruments.security import Security

EXPECTED_TABLES = {
    "eod_option_greeks",
    "eod_agent_option_greeks",
    "eod_instrument_liquidity",
    "eod_chk_legs",
    "eod_chk_vol",
    "eod_chk_ids",
    "eod_chk_qty",
    "eod_chk_balance",
    "eod_chk_vwap",
    "eod_chk_seq",
    "eod_chk_ticks",
    "v_eod_chk_status",
    "eod_derivative_open_interest",
    "eod_agent_var_parametric",
    "eod_agent_var_historical",
    "eod_agent_var_montecarlo",
    "risk_l2_instrument_statistics",
    "risk_l2_pair_statistics",
    "securities_definition",
    "securities_indices",
    "securities_index_components",
    "securities_futures",
    "securities_options",
    "agent_definitions",
    "agent_position_history",
    "agent_futures_position_history",
    "agent_futures_value_history",
    "eod_agent_positions",
    "eod_agent_futures_position",
    "eod_agent_futures_value",
    "agent_portfolio_value_history",
    "eod_agent_portfolio_value",
    "agent_cash_history",
    "eod_agent_cash",
    "market_prices",
    "eod_prices",
    "market_index_values",
    "eod_index_values",
    "market_future_rates",
    "eod_future_rates",
    "market_orders",
    "market_trades",
    "market_executions",
    "market_option_expiration",
    "l1_group_flows",
    "l1_eod_group_flows",
}


###### test functions  #####


def test_database_creation(repository: Repository):
    assert repository is not None
    assert repository.localdb.name == "daedalus.duckdb"


def test_expected_tables_exist(repository):
    rows = repository.connection.execute("SHOW TABLES").fetchall()
    actual_tables = {row[0] for row in rows}

    assert actual_tables == EXPECTED_TABLES, (
        f"Missing: {EXPECTED_TABLES - actual_tables}; Unexpected: {actual_tables - EXPECTED_TABLES}"
    )


def test_tables_are_empty_at_initialization(repository):
    for table in EXPECTED_TABLES:
        count = repository.connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]

        assert count == 0, f"Table {table!r} should be empty, got {count} rows"


####  getting data


def test_get_eod_positions_filters_by_agent(repository: Repository):
    repository.connection.execute("""
        INSERT INTO eod_agent_positions
            (day, agent_id, asset_id, position)
        VALUES
            (0, 1, 10, 100),
            (0, 1, 11, 50),
            (0, 2, 10, 999),
            (1, 1, 10, 120)
    """)

    actual = repository.get_eod_positions(agent_id=1)
    actual = actual.sort_values(["day", "asset_id"]).reset_index(drop=True)

    expected = pd.DataFrame(
        {
            "day": [0, 0, 1],
            "asset_id": [10, 11, 10],
            "position": [100, 50, 120],
        }
    ).astype("int32")

    pd.testing.assert_frame_equal(actual, expected)


def test_get_eod_prices(repository: Repository):
    repository.connection.execute("""
        INSERT INTO eod_prices
            (day, asset_id, open, high, low, close, volume, theoretical)
        VALUES
            (0, 10, 100, 110, 95, 105, 1000, NULL),
            (1, 10, 105, 115, 100, 112, 1200, NULL),
            (0, 11, 200, 210, 190, 205, 500, NULL)
    """)

    actual = repository.get_eod_prices(asset_id=10)
    actual = actual.sort_values("day").reset_index(drop=True)

    expected = pd.DataFrame(
        {
            "day": [0, 1],
            "open": [100.0, 105.0],
            "high": [110.0, 115.0],
            "low": [95.0, 100.0],
            "close": [105.0, 112.0],
            "volume": [1000.0, 1200.0],
            "theoretical": [float("nan"), float("nan")],
        }
    ).astype({"day": "int32"})

    pd.testing.assert_frame_equal(actual, expected)


def test_get_eod_cash(repository: Repository):
    repository.connection.execute("""
        INSERT INTO eod_agent_cash
            (day, agent_id, cash, currency)
        VALUES
            (0, 1, 1000, 'PLN'),
            (0, 1, 100, 'USD'),
            (1, 1, 1200, 'PLN'),
            (0, 2, 9999, 'PLN')
    """)

    actual = repository.get_eod_cash(agent_id=1)
    actual = actual.sort_values(["day", "currency"]).reset_index(drop=True)

    expected = pd.DataFrame(
        {
            "day": [0, 0, 1],
            "currency": ["PLN", "USD", "PLN"],
            "cash": [1000.0, 100.0, 1200.0],
        }
    ).astype({"day": "int32"})

    pd.testing.assert_frame_equal(actual, expected)


def test_get_eod_portfolio_values(repository: Repository):
    repository.connection.execute("""
        INSERT INTO eod_agent_portfolio_value
            (day, agent_id, portfolio_value)
        VALUES
            (0, 1, 5200.00),
            (1, 1, 5276.80),
            (0, 2, 9999.00)
    """)

    actual = repository.get_eod_portfolio_values(agent_id=1)
    actual = actual.sort_values("day").reset_index(drop=True)

    expected = pd.DataFrame(
        {
            "day": [0, 1],
            "portfolio_value": [5200.00, 5276.80],
        }
    ).astype({"day": "int32"})

    pd.testing.assert_frame_equal(actual, expected)


def test_save_cash_history(repository: Repository):
    cash_history_df = pd.DataFrame(
        [
            {
                "day": 0,
                "time_tick": 10,
                "agent_id": 1,
                "currency": "PLN",
                "cash": 1000.0,
            },
            {
                "day": 0,
                "time_tick": 10,
                "agent_id": 1,
                "currency": "USD",
                "cash": 100.0,
            },
            {
                "day": 0,
                "time_tick": 20,
                "agent_id": 1,
                "currency": "PLN",
                "cash": 900.0,
            },
        ]
    )

    repository.save_cash_history(cash_history_df)

    actual = repository.connection.execute("""
        SELECT day, time_tick, agent_id, currency, cash
        FROM agent_cash_history
        ORDER BY time_tick, currency
    """).fetchdf()

    expected = (
        cash_history_df[["day", "time_tick", "agent_id", "currency", "cash"]]
        .sort_values(["time_tick", "currency"])
        .reset_index(drop=True)
        .astype({"day": "int32", "time_tick": "int32", "agent_id": "int32"})
    )

    pd.testing.assert_frame_equal(actual, expected)


## saving data:


def test_save_security(repository: Repository, stock_tnt: Security):
    # repository.save_security(stock_tnt)

    ret = repository.connection.execute("""SELECT s.asset_id,
                                                  s.instrument_class,
                                                  s.market_type,
                                                  s.name,
                                                  s.eod_status,
                                                  s.reference_price
                                          FROM securities_definition s""").fetchdf()

    # TODO: duplicates?  there are currently 2 rows as Security.__init__  already saves the security
    assert ret.shape == (1, 6)
    row = ret.iloc[0]
    assert row["asset_id"] == stock_tnt.asset_id
    assert row["instrument_class"] == stock_tnt.instrument_class
    assert row["market_type"] == stock_tnt.market_type
    assert row["name"] == stock_tnt.name
    assert row["eod_status"] == stock_tnt.eod_status
    assert row["reference_price"] == stock_tnt.reference_price


def test_save_agent(repository: Repository, agent_long_put_option_expiration_day: Agent):

    agent = agent_long_put_option_expiration_day

    ret = repository.connection.execute("""SELECT
                                                agent_id,
                                                name,
                                                group_name,
                                                configuration
                                            FROM agent_definitions""").fetchdf()
    row = ret.iloc[0]

    assert ret.shape == (1, 4)
    assert row["agent_id"] == agent.agent_id
    assert row["name"] == agent.name
    assert row["group_name"] == agent.group
    # assert row["configuration"] == agent.configuration # TODO: discrepancies due to casting str->Decimal


def test_save_position_history(repository: Repository, agent_3k_mit_2k_tnt: Agent):
    agent = agent_3k_mit_2k_tnt
    agent.eod()

    ret = repository.connection.execute("""SELECT *
                        FROM agent_position_history 
                        ORDER BY time_tick, asset_id""").fetchdf()

    assert ret.shape == (4, 5)

    # TODO: intraday history!
    assert ret.iloc[0]["day"] == 0


def test_save_eod_position(
    repository: Repository,
    agent_sophisticated_1: Agent,
    stock_tnt: Security,
    stock_mit: Security,
):
    agent = agent_sophisticated_1
    agent.eod()

    ret = repository.connection.execute("""SELECT day, asset_id, agent_id, position
                FROM eod_agent_positions 
                ORDER BY day DESC, agent_id, asset_id""").fetchdf()

    assert ret.shape == (4, 4)
    assert ret.iloc[0]["day"] == 1
    assert ret.iloc[0]["agent_id"] == agent.agent_id
    assert ret.iloc[0]["asset_id"] == stock_tnt.asset_id
    assert ret.iloc[0]["position"] == 2000

    assert ret.iloc[1]["day"] == 1
    assert ret.iloc[1]["agent_id"] == agent.agent_id
    assert ret.iloc[1]["asset_id"] == stock_mit.asset_id
    assert ret.iloc[1]["position"] == 3000


def test_save_portfolio_value_history(repository: Repository, agent_sophisticated_1: Agent):
    agent = agent_sophisticated_1
    agent.eod()

    ret = repository.connection.execute("""SELECT *
                FROM agent_portfolio_value_history""").fetchdf()

    assert ret.shape == (0, 4)


def test_save_eod_portfolio_value(repository: Repository, agent_sophisticated_1: Agent):
    agent = agent_sophisticated_1
    agent.eod()

    ret = repository.connection.execute("""SELECT *
                FROM eod_agent_portfolio_value 
                ORDER BY day DESC""").fetchdf()

    row = ret.iloc[0]

    assert ret.shape == (2, 3)
    assert row["day"] == agent.current_day - 1
    assert row["agent_id"] == agent.agent_id
    assert row["portfolio_value"] == agent.portfolio_value


def test_save_eod_cash(repository: Repository, agent_sophisticated_1: Agent):
    agent = agent_sophisticated_1
    agent.eod()

    ret = repository.connection.execute("""SELECT *
            FROM eod_agent_cash""").fetch_df()

    assert ret.shape == (6, 4)


def test_save_eod_cash_2(repository: Repository, agent_sophisticated_1: Agent):
    agent = agent_sophisticated_1
    agent.eod()
    # two days so two records are saved
    agent.sod()
    agent.eod()

    ret = repository.connection.execute("""SELECT *
            FROM eod_agent_cash""").fetch_df()

    assert ret.shape == (9, 4)


def test_save_traded_prices(repository: Repository):
    ret = repository.connection.execute("""SELECT *
                FROM market_prices""").fetchdf()

    assert ret.shape == (0, 9)


def test_save_eod_prices(repository: Repository):
    ret = repository.connection.execute("""SELECT *
                    FROM eod_prices""").fetchdf()

    assert ret.shape == (0, 8)


def test_save_orders(repository: Repository):
    ret = repository.connection.execute("""SELECT *
                    FROM market_orders""").fetchdf()

    assert ret.shape == (0, 19)


def test_save_orders_preserves_root_and_parent_ids(repository: Repository):
    row = pd.DataFrame(
        [
            {
                "day": 0,
                "price": 100.0,
                "order_type": 1,
                "quantity": 6,
                "agent_id": 11,
                "time": 4,
                "order_id": 102,
                "asset_id": 7,
                "executed_price": None,
                "executed_mode": None,
                "parent_id": 101,
                "root_order_id": 100,
                "matched_with": None,
                "valid_until": None,
                "status": "UNMATCHED",
                "cancel_reason": None,
                "cancel_time": None,
                "executed_quantity": 0,
            }
        ]
    )
    repository.save_orders(orders_df=row)
    actual = repository.connection.execute(
        "SELECT order_id, parent_id, root_order_id FROM market_orders"
    ).fetchone()
    assert actual == (102, 101, 100)
    assert repository.connection.execute(
        "SELECT seq_num FROM market_orders WHERE order_id = 102"
    ).fetchone() == (None,)


def test_save_executions(repository: Repository):
    ret = repository.connection.execute("SELECT * FROM market_executions").fetchdf()
    assert ret.shape == (0, 14)


def test_save_executions_roundtrip_and_primary_key(repository: Repository):
    from pytest import raises

    row = pd.DataFrame(
        [
            {
                "day": 0,
                "time_tick": 4,
                "event_seq": 3,
                "arrival_seq": 2,
                "asset_id": 7,
                "price": 102.5,
                "quantity": 6,
                "buy_order_id": 101,
                "sell_order_id": 102,
                "buy_agent_id": 11,
                "sell_agent_id": 12,
                "aggressor_side": "SELL",
                "trading_phase": "continuous",
            }
        ]
    )
    repository.save_executions(executions_df=row)
    frame = repository.connection.execute("SELECT * FROM market_executions").fetchdf()
    assert len(frame) == 1
    assert int(frame.iloc[0]["execution_id"]) == 1
    assert frame.iloc[0]["aggressor_side"] == "SELL"
    assert frame.iloc[0]["quantity"] == 6
    assert frame.iloc[0]["event_seq"] == 3
    # Idempotency is enforced by the unique exchange-event identity, not
    # by a caller-provided execution ID.
    with raises(Exception):
        repository.save_executions(executions_df=row)


def test_execution_id_increments_across_assets(repository: Repository):
    def execution(asset_id, day, seq):
        return {
            "day": day,
            "time_tick": 4,
            "event_seq": seq,
            "arrival_seq": 2,
            "asset_id": asset_id,
            "price": 100.0,
            "quantity": 5,
            "buy_order_id": asset_id * 100 + 1,
            "sell_order_id": asset_id * 100 + 2,
            "buy_agent_id": 11,
            "sell_agent_id": 12,
            "aggressor_side": "BUY",
            "trading_phase": "continuous",
        }

    repository.save_executions(executions_df=pd.DataFrame([execution(7, 0, 3), execution(8, 0, 3)]))
    ids = repository.connection.execute(
        "SELECT execution_id FROM market_executions ORDER BY execution_id"
    ).fetchall()
    assert ids == [(1,), (2,)]


def test_save_trades(repository: Repository):
    ret = repository.connection.execute("""SELECT *
                    FROM market_trades""").fetchdf()

    assert ret.shape == (0, 12)


def test_save_option_expiration(repository: Repository, option_call_before_expiration_itm):
    ret = repository.connection.execute("""SELECT *
                    FROM market_option_expiration""").fetchdf()

    assert ret.shape == (0, 4)


def test_save_portfolio_value_history_large_negative(repository):
    df = pd.DataFrame(
        {
            "day": [0, 0, 0],
            "time_tick": [1, 2, 3],
            "agent_id": [1, 1, 1],
            "portfolio_value": [
                Decimal("-100.53"),
                Decimal("1234567.89"),
                Decimal("-987654.32"),
            ],
        }
    )

    repository.save_portfolio_value_history(df)

    actual = repository.connection.execute("""
        SELECT portfolio_value
        FROM agent_portfolio_value_history
        ORDER BY time_tick
    """).fetchall()

    assert [row[0] for row in actual] == [
        -100.53,
        1234567.89,
        -987654.32,
    ]


def _check_data(day=0, asset_id=7):
    from marketsim.database.order_flow_check_schema import CHECK_SPECS, columns

    data = {name: [] for name in CHECK_SPECS}
    for table in CHECK_SPECS:
        row = dict.fromkeys(columns(table), 0)
        row.update(day=day, asset_id=asset_id, passed=True)
        if "lineage_ok" in row:
            row["lineage_ok"] = True
        if "parent_id" in row:
            row["parent_id"] = None
        if "stored_vwap" in row:
            row.update(stored_vwap=100.25, calc_vwap=100.25, price_diff=0.0, abs_diff=0.0)
        if "order_id" in row:
            row["order_id"] = 101
        if "root_order_id" in row:
            row["root_order_id"] = 101
        if "time_tick" in row:
            row["time_tick"] = 4
        data[table].append(row)
    return data


def test_eod_check_tables_have_integer_pk_and_natural_unique_keys(repository: Repository):
    from marketsim.database.order_flow_check_schema import CHECK_SPECS

    checks = _check_data()
    repository.save_order_flow_checks(checks)
    for table, spec in CHECK_SPECS.items():
        rows = repository.connection.execute(f"SELECT id, day, asset_id FROM {table}").fetchall()
        assert len(rows) == 1
        assert isinstance(rows[0][0], int) and rows[0][0] > 0
        assert rows[0][1:] == (0, 7)
        # Natural uniqueness must be enforced independently of the generated PK.
        with pytest.raises(Exception):
            repository.save_order_flow_checks({table: checks[table]})


def test_dashboard_view_reports_all_eight_checks(repository: Repository):
    repository.save_order_flow_checks(_check_data())
    rows = repository.connection.execute(
        "SELECT check_name, status, checked_rows, failed_rows "
        "FROM v_eod_chk_status WHERE day = 0 AND asset_id = 7 ORDER BY check_name"
    ).fetchall()
    assert len(rows) == 8
    assert all(
        status == "PASS" and checked == 1 and failed == 0 for _, status, checked, failed in rows
    )
    assert {name for name, *_ in rows} == {
        "legs",
        "vol",
        "ids",
        "qty",
        "balance",
        "vwap",
        "seq",
        "ticks",
    }


def test_dashboard_reports_failures_and_not_applicable_checks(repository: Repository):
    checks = _check_data(day=5)
    checks["eod_chk_balance"][0].update(passed=False, difference=3)
    checks["eod_chk_qty"] = []
    repository.save_order_flow_checks(checks)
    values = repository.connection.execute(
        "SELECT check_name, status, max_abs_diff FROM v_eod_chk_status "
        "WHERE day = 5 AND asset_id = 7"
    ).fetchall()
    by_name = {name: (status, error) for name, status, error in values}
    assert by_name["balance"] == ("FAIL", 3.0)
    assert by_name["qty"][0] == "N/A"


def test_missing_id_check_is_not_reported_as_pass(repository: Repository):
    checks = _check_data(day=6)
    checks["eod_chk_ids"] = []
    repository.save_order_flow_checks(checks)
    status = repository.connection.execute(
        "SELECT status FROM v_eod_chk_status WHERE day = 6 AND asset_id = 7 AND check_name = 'ids'"
    ).fetchone()[0]
    assert status == "MISSING"


def test_reconciliation_writes_with_unfinished_shared_connection_result(repository: Repository):
    repository.connection.execute("SELECT i FROM range(1000) AS r(i)")
    assert repository.connection.fetchone() == (0,)
    repository.save_order_flow_checks(_check_data(day=7))
    assert repository.connection.execute(
        "SELECT COUNT(*) FROM eod_chk_legs WHERE day = 7"
    ).fetchall() == [(1,)]


def test_execution_id_metrics_after_verification(repository: Repository):
    assert repository.verify_execution_ids(day=8, asset_id=7, expected_count=0)[0]
    metrics = repository.execution_id_metrics(day=8, asset_id=7, expected_count=0)
    assert metrics["passed"]
    assert metrics["distinct_ids"] == 0
    repository.save_order_flow_checks({"eod_chk_ids": [metrics]})
    assert repository.connection.execute(
        "SELECT count_diff FROM eod_chk_ids WHERE day = 8"
    ).fetchone() == (0,)
