"""Order prices use the existing binary64 ledger representation for every batch."""

from contextlib import closing
from struct import pack

import pandas as pd

from marketsim.database.connectors.duckdb_storage import Repository
from marketsim.market.price import Price


def order_frame(prices: list[Price]) -> pd.DataFrame:
    """A managed order batch with nullable references and exact 64-bit child IDs."""
    count = len(prices)
    ids = list(range(2**62, 2**62 + count))
    return pd.DataFrame(
        {
            "day": 0,
            "price": prices,
            "order_type": 1,
            "quantity": 3,
            "agent_id": 7,
            "time": 0,
            "order_id": pd.array(ids, dtype="Int64"),
            "asset_id": 1,
            # Include both an exact stored VWAP and nullable unfilled orders.
            "executed_price": pd.Series([None] * (count - 1) + [100.08 / 3], dtype=object),
            "executed_mode": None,
            "parent_id": pd.array([None] + ids[:-1], dtype="Int64"),
            "root_order_id": pd.array([ids[0]] * count, dtype="Int64"),
            "seq_num": pd.array(range(count), dtype="Int64"),
            "matched_with": pd.array([None] * count, dtype="Int64"),
            "valid_until": None,
            "status": "UNMATCHED",
            "cancel_reason": None,
            "cancel_time": None,
            "executed_quantity": 0,
        }
    )


def test_order_price_range_does_not_depend_on_sample(tmp_path) -> None:
    prices = [Price("44.01")] * 9999 + [Price("100.08")]
    frame = order_frame(prices)
    # A Pandas object column inferred from the early values can be too narrow.
    assert frame["price"].dtype == object
    original = frame.copy(deep=True)
    repo = Repository(tmp_path)
    with closing(repo.connection) as connection:
        repo.save_orders(frame)
        assert connection.execute("SELECT COUNT(*) FROM market_orders").fetchone() == (len(prices),)
        records = connection.execute(
            """SELECT price, executed_price, order_id, parent_id, root_order_id
               FROM market_orders ORDER BY order_id"""
        ).fetchall()
        assert [price for price, *_ in records] == [float(price) for price in prices]
        assert records[-2][0] == 44.01
        assert records[-1] == (
            float(prices[-1]),
            100.08 / 3,
            2**62 + len(prices) - 1,
            2**62 + len(prices) - 2,
            2**62,
        )
        assert all(record[1] is None for record in records[:-1])
        assert records[0][3] is None
        # No partial or rounded IDs and no mutation of the caller's frame.
        pd.testing.assert_frame_equal(frame, original)


def test_order_price_binary64_matches_successful_legacy_scan(tmp_path) -> None:
    frame = order_frame(
        [
            Price("0.01"),
            Price("0.29"),
            Price("44.01"),
            Price("99.99"),
            Price("100.08"),
            Price("4010.28"),
            Price("99999999.99"),
        ]
    )
    frame.loc[0, "executed_price"] = pd.NA
    repo = Repository(tmp_path)
    with closing(repo.connection) as connection:
        # Small, heterogeneous batch whose Decimal range inference succeeds.
        # Reproduce the old SQL conversion; compare exact binary64 bytes.
        connection.register("legacy_order_prices", frame)
        try:
            expected = connection.execute(
                """SELECT price::DOUBLE, executed_price::DOUBLE
                   FROM legacy_order_prices ORDER BY order_id"""
            ).fetchall()
        finally:
            connection.unregister("legacy_order_prices")
        repo.save_orders(frame)
        actual = connection.execute(
            "SELECT price, executed_price FROM market_orders ORDER BY order_id"
        ).fetchall()
        for pair, reference in zip(actual, expected, strict=True):
            for value, expected_value in zip(pair, reference, strict=True):
                if expected_value is None:
                    assert value is None
                else:
                    assert pack(">d", value) == pack(">d", expected_value)
