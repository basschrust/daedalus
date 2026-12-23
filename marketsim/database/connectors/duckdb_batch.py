"""Single-connection, coordinator-owned DuckDB bulk operations."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from math import isfinite

import duckdb
import pandas as pd


class DuckDBBatch:
    @staticmethod
    @contextmanager
    def transaction(*, connection: duckdb.DuckDBPyConnection) -> Iterator[None]:
        # Do not roll back a transaction belonging to the caller if BEGIN fails.
        connection.execute("BEGIN TRANSACTION")
        try:
            yield
            connection.execute("COMMIT")
        except BaseException as error:
            try:
                connection.execute("ROLLBACK")
            except Exception as rollback_error:
                error.add_note(f"DuckDB rollback failed: {rollback_error}")
            raise

    @staticmethod
    def supports_rows(*, rows: Sequence[tuple]) -> bool:
        # Pandas inference can turn a float NaN into SQL NULL, or nullable
        # integer columns into floats. Keep nonstandard row types on the
        # repository's existing parameterized path instead.
        return all(
            isinstance(value, (str, int)) or (isinstance(value, float) and isfinite(value))
            for row in rows
            for value in row
        )

    @staticmethod
    def insert_rows(
        *,
        connection: duckdb.DuckDBPyConnection,
        table: str,
        columns: Sequence[str],
        rows: Sequence[tuple],
        replace_keys: Sequence[str] = (),
    ) -> None:
        """Insert one typed frame, optionally replacing exactly the supplied keys.

        Only internal table/column constants are passed to this method. The
        caller owns the transaction when replacing rows. No other cursor may
        access the temporary frame.
        """
        if not rows:
            return
        frame = pd.DataFrame.from_records(rows, columns=columns)
        name = "_eod_bulk_rows"
        fields = ", ".join(f'"{column}"' for column in columns)
        connection.register(name, frame)
        try:
            if replace_keys:
                predicate = " AND ".join(f't."{column}" = b."{column}"' for column in replace_keys)
                connection.execute(
                    f'DELETE FROM "{table}" AS t USING {name} AS b WHERE {predicate}'
                )
            connection.execute(f'INSERT INTO "{table}" ({fields}) SELECT {fields} FROM {name}')
        except BaseException as error:
            # After a failed INSERT/DELETE, some DuckDB builds reject catalog
            # operations (including unregister) until the caller rolls back.
            # Attempt cleanup, but preserve the original database error. The
            # caller's rollback also removes a transactional registration.
            try:
                connection.unregister(name)
            except Exception as cleanup_error:
                error.add_note(f"DuckDB unregister failed: {cleanup_error}")
            raise
        else:
            # On the success path, a cleanup failure must still propagate.
            connection.unregister(name)
