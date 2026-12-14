from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import pandas as pd

from marketsim.database.order_flow_check_schema import (
    CHECK_SPECS,
    columns as check_columns,
    status_view_sql,
    validate_checks,
)
from marketsim.database.queries.execution_volumes import EXECUTION_VOLUME_SQL
from marketsim.database.queries.group_flows import (
    EOD_GROUP_FLOW_INSERT_SQL,
    GROUP_FLOW_INSERT_SQL,
)
from marketsim.database.risk.risk_queries import (
    ensure_daily_calibration_tables,
    ensure_greek_tables,
    fetch_source_greek_statistics,
    import_greek_calibration,
    load_greek_sigmas,
    load_parametric_statistics,
    persist_eod_greek_results,
    persist_greek_inputs,
    publish_daily_calibration,
    uses_local_greek_calibration,
)

if TYPE_CHECKING:
    from marketsim.agent import Agent
    from marketsim.market import Future, Index, Security


# TODO: create some base class with abstract methods, use instances depending on the configuration
class Repository:
    def __init__(self, output_dir: Path | str = "tmp"):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.localdb = output_dir / "daedalus.duckdb"
        self.connection = duckdb.connect(str(self.localdb))
        self.prepare_tables()

    def prepare_tables(self) -> None:
        # Rename existing tables before CREATE TABLE, preserving historical rows.
        existing = {row[0] for row in self.connection.execute("SHOW TABLES").fetchall()}
        for old, new in (
            ("agent_eod_positions", "eod_agent_positions"),
            ("agent_eod_futures_position", "eod_agent_futures_position"),
            ("agent_eod_futures_value", "eod_agent_futures_value"),
            ("agent_eod_portfolio_value", "eod_agent_portfolio_value"),
            ("agent_eod_cash", "eod_agent_cash"),
        ):
            if old in existing and new not in existing:
                self.connection.execute(f'ALTER TABLE "{old}" RENAME TO "{new}"')
            elif old in existing and new in existing:
                raise RuntimeError(f"Ambiguous EOD table migration: both {old} and {new} exist")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS risk_l2_instrument_statistics (
            calibration_id VARCHAR, symbol VARCHAR, mean_daily_return DOUBLE, daily_sigma DOUBLE)""")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS risk_l2_pair_statistics (
            calibration_id VARCHAR, symbol_1 VARCHAR, symbol_2 VARCHAR, covariance_daily DOUBLE)""")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS eod_agent_var_parametric (
            day INTEGER, agent_id INTEGER, confidence_level DOUBLE, horizon_days INTEGER,
            var_amount DOUBLE, portfolio_value DOUBLE, base_currency VARCHAR,
            covered_exposure DOUBLE, excluded_exposure DOUBLE, calibration_id VARCHAR)""")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS eod_agent_var_historical (
            day INTEGER, agent_id INTEGER, confidence_level DOUBLE, horizon_days INTEGER,
            var_amount DOUBLE, portfolio_value DOUBLE, base_currency VARCHAR,
            covered_exposure DOUBLE, excluded_exposure DOUBLE, calibration_id VARCHAR)""")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS eod_agent_var_montecarlo (
            day INTEGER, agent_id INTEGER, confidence_level DOUBLE, horizon_days INTEGER,
            var_amount DOUBLE, portfolio_value DOUBLE, base_currency VARCHAR,
            covered_exposure DOUBLE, excluded_exposure DOUBLE, calibration_id VARCHAR)""")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS eod_option_greeks (
            day INTEGER, asset_id INTEGER, underlying_id INTEGER,
            model STRING, delta DOUBLE, gamma DOUBLE, vega DOUBLE,
            theta DOUBLE, rho DOUBLE, multiplier DOUBLE
        )""")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS eod_agent_option_greeks (
            day INTEGER, agent_id INTEGER, asset_id INTEGER, underlying_id INTEGER,
            position INTEGER, delta DOUBLE, delta_equivalent DOUBLE,
            multiplier DOUBLE
        )""")

        # Typed reconciliation facts, grouped by the check they represent.
        # Each table has both a fast surrogate PK and a natural uniqueness key.
        for table, spec in CHECK_SPECS.items():
            sequence = f"seq_{table}"
            self.connection.execute(f"CREATE SEQUENCE IF NOT EXISTS {sequence} START 1")
            typed = ", ".join(
                f"{name} {sql_type}" for name, sql_type in check_columns(table).items()
            )
            unique = ", ".join(spec["key"])
            self.connection.execute(
                f"CREATE TABLE IF NOT EXISTS {table} ("
                f"id BIGINT PRIMARY KEY DEFAULT nextval('{sequence}'), "
                f"{typed}, UNIQUE ({unique}))"
            )
        self.connection.execute(f"CREATE OR REPLACE VIEW v_eod_chk_status AS {status_view_sql()}")

        self.connection.execute("""CREATE TABLE IF NOT EXISTS eod_instrument_liquidity (
            day INTEGER, asset_id INTEGER, instrument_class VARCHAR,
            historical_daily_volume DOUBLE, executed_volume BIGINT,
            submitted_buy_volume BIGINT, submitted_sell_volume BIGINT,
            mm_submitted_buy_volume BIGINT, mm_submitted_sell_volume BIGINT,
            mm_executed_volume BIGINT, mm_inventory_limit BIGINT,
            mm_daily_volume_limit BIGINT, mm_blocked_quote_calls BIGINT
        )""")

        self.connection.execute("""CREATE TABLE IF NOT EXISTS eod_derivative_open_interest (
            day INTEGER, asset_id INTEGER, instrument_class VARCHAR,
            open_interest BIGINT, long_contracts BIGINT, short_contracts BIGINT
        )""")

        ###### static tables - per simulation  ################

        # securities
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS securities_definition (
                    asset_id INTEGER,
                    instrument_class STRING,
                    market_type STRING,
                    name STRING,
                    short_name STRING,
                    eod_status STRING,
                    reference_price DOUBLE,
                    currency STRING
                )
            """)  # TODO: configuration STRING, for options and other derivatives

        # indices
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS securities_indices (
                    index_id INTEGER,
                    name STRING,
                    short_name STRING
                )
            """)

        # components of each index
        # TODO: watch out, this may change through time!
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS securities_index_components (
                index_id INTEGER,
                asset_id INTEGER,
                weight DOUBLE,
                valuation_coefficient DOUBLE
            )
        """)

        # future contracts on indices / underlying_type stock/index
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS securities_futures (
                    contract_id INTEGER,
                    underlying_type STRING,
                    underlying_id INTEGER,
                    expiration_day INTEGER,
                    multiplier DOUBLE,
                    margin_rate DOUBLE,
                    name STRING,
                    short_name STRING
                )
            """)

        # derivatives
        self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS securities_options (
                            asset_id INTEGER,
                            underlying_id INTEGER,
                            configuration STRING,
                            expiration_day INTEGER,
                            strike DOUBLE,
                    )
                """)

        # agents - subjects of the simulation
        self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS agent_definitions (
                            agent_id INTEGER,
                            name STRING,
                            group_name STRING,
                            configuration STRING,
                    )
                """)

        ##############  dynamic tables - per day mostly   ######################

        # End-of-Tick position (portfolio) of each agent, lowercase columns please!
        self.connection.execute("""
                CREATE TABLE IF NOT EXISTS agent_position_history (
                    day       INTEGER,
                    time_tick INTEGER,
                    agent_id  INTEGER,
                    asset_id  INTEGER,
                    position  INTEGER
                )
            """)
        # deleted column: position_value DOUBLE

        self.connection.execute("""
                CREATE TABLE IF NOT EXISTS agent_futures_position_history (
                    day       INTEGER,
                    time_tick INTEGER,
                    agent_id  INTEGER,
                    asset_id  INTEGER,
                    position  INTEGER
                )
            """)

        self.connection.execute("""
                CREATE TABLE IF NOT EXISTS agent_futures_value_history (
                    day       INTEGER,
                    time_tick INTEGER,
                    agent_id  INTEGER,
                    asset_id  INTEGER,
                    position  INTEGER,
                    avg_initial_price DOUBLE,
                    collateral DOUBLE,
                    unsettled_pnl DOUBLE,
                    settlement_price DOUBLE,
                )
            """)

        # EoD position (portfolio) of each agent, lowercase columns please!
        self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS eod_agent_positions (
                        day       INTEGER,
                        agent_id  INTEGER,
                        asset_id  INTEGER,
                        position  INTEGER
                    )
                """)
        # deleted column: position_value DOUBLE

        self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS eod_agent_futures_position (
                        day       INTEGER,
                        agent_id  INTEGER,
                        asset_id  INTEGER,
                        position  INTEGER
                    )
                """)

        self.connection.execute("""
                CREATE TABLE IF NOT EXISTS eod_agent_futures_value (
                    day       INTEGER,
                    agent_id  INTEGER,
                    asset_id  INTEGER,
                    position  INTEGER,
                    avg_initial_price DOUBLE,
                    collateral DOUBLE,
                    unsettled_pnl DOUBLE,
                    settlement_price DOUBLE,
                )
            """)

        # portfolio value history
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS agent_portfolio_value_history (
                day       INTEGER,
                time_tick INTEGER,
                agent_id  INTEGER,
                portfolio_value DOUBLE
            )
        """)

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS eod_agent_portfolio_value (
                day       INTEGER,
                agent_id  INTEGER,
                portfolio_value DOUBLE
            )
        """)

        # cash history
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS agent_cash_history (
                day       INTEGER,
                time_tick INTEGER,
                agent_id  INTEGER,
                cash DOUBLE,
                currency STRING
            )
        """)

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS eod_agent_cash (
                day       INTEGER,
                agent_id  INTEGER,
                cash DOUBLE,
                currency STRING
            )
        """)

        # Market situation
        # traded prices # TODO: add volume_by_value (?)
        self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS market_prices (
                        day       INTEGER,
                        time_tick INTEGER,
                        asset_id  INTEGER,
                        open      DOUBLE,
                        high      DOUBLE,
                        low       DOUBLE,
                        close     DOUBLE,
                        volume    DOUBLE,
                        theoretical DOUBLE,
                    )
                """)

        # TODO: eod_prices / eod_traded_prices
        self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS eod_prices (
                        day       INTEGER,
                        asset_id  INTEGER,
                        open      DOUBLE,
                        high      DOUBLE,
                        low       DOUBLE,
                        close     DOUBLE,
                        volume    DOUBLE,
                        theoretical DOUBLE,
                    )
                """)

        # index values
        self.connection.execute("""
                            CREATE TABLE IF NOT EXISTS market_index_values (
                                day       INTEGER,
                                time_tick INTEGER,
                                index_id  INTEGER,
                                open      DOUBLE,
                                high      DOUBLE,
                                low       DOUBLE,
                                close     DOUBLE,
                            )
                        """)

        # eod index
        self.connection.execute("""
                            CREATE TABLE IF NOT EXISTS eod_index_values (
                                day       INTEGER,
                                index_id  INTEGER,
                                open      DOUBLE,
                                high      DOUBLE,
                                low       DOUBLE,
                                close     DOUBLE,
                            )
                        """)

        # futures intraday
        self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS market_future_rates (
                            contract_id INTEGER,
                            day INTEGER,
                            time_tick INTEGER,
                            open DOUBLE,
                            high DOUBLE,
                            low DOUBLE,
                            close DOUBLE,
                            volume DOUBLE,
                            lop INTEGER,
                            theoretical DOUBLE
                        )
                    """)

        # eod future rates
        self.connection.execute("""
                            CREATE TABLE IF NOT EXISTS eod_future_rates (
                                    contract_id INTEGER,
                                    day INTEGER,
                                    open DOUBLE,
                                    high DOUBLE,
                                    low DOUBLE,
                                    close DOUBLE,
                                    volume DOUBLE,
                                    lop INTEGER,
                                    theoretical DOUBLE
                            )
                    """)

        ##### granular tables - may contain significant volumes of data ######################

        # orders
        self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS market_orders (
                        day INTEGER,
                        price DOUBLE,
                        order_type INTEGER,
                        quantity INTEGER,
                        agent_id INTEGER,
                        time INTEGER,
                        order_id BIGINT,
                        asset_id INTEGER,
                        executed_price DOUBLE,
                        executed_mode STRING,
                        parent_id BIGINT,
                        root_order_id BIGINT,
                        seq_num INTEGER,
                        matched_with BIGINT,
                        valid_until INTEGER,
                        status STRING,
                        cancel_reason STRING,
                        cancel_time INTEGER,
                        executed_quantity INTEGER,
                    )
                """)

        # Canonical match: exactly one row per execution, independent of
        # the two participant legs still stored in market_trades.
        self.connection.execute("""
                    CREATE SEQUENCE IF NOT EXISTS market_execution_id_seq START 1
                """)
        self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS market_executions (
                        execution_id BIGINT PRIMARY KEY DEFAULT nextval('market_execution_id_seq'),
                        day INTEGER NOT NULL,
                        time_tick INTEGER NOT NULL,
                        event_seq BIGINT NOT NULL,
                        arrival_seq BIGINT,
                        asset_id INTEGER NOT NULL,
                        price DOUBLE NOT NULL,
                        quantity BIGINT NOT NULL,
                        buy_order_id BIGINT NOT NULL,
                        sell_order_id BIGINT NOT NULL,
                        buy_agent_id BIGINT NOT NULL,
                        sell_agent_id BIGINT NOT NULL,
                        aggressor_side VARCHAR NOT NULL CHECK (aggressor_side IN ('BUY', 'SELL')),
                        trading_phase VARCHAR NOT NULL,
                        UNIQUE (asset_id, day, event_seq)
                    )
                """)

        # trades / matched orders
        self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS market_trades (
                        day INTEGER,
                        asset_id INTEGER,
                        agent_id INTEGER,
                        matched_with BIGINT,
                        executed_mode STRING,
                        executed_time INTEGER,
                        executed_price DOUBLE,
                        order_id BIGINT,
                        order_side INTEGER,
                        executed_volume INTEGER,
                        cash DOUBLE,
                        phase STRING,
                    )
                """)

        # Existing run databases may still have 32-bit order columns. Widen them
        # before any child IDs (>2**62) are persisted. Preserve prior rows.
        for table, names in (
            ("market_orders", ("order_id", "parent_id", "matched_with")),
            ("market_trades", ("order_id", "matched_with")),
        ):
            schema = {
                row[1].lower(): row[2].upper()
                for row in self.connection.execute(f"PRAGMA table_info('{table}')").fetchall()
            }
            for name in names:
                if schema.get(name) != "BIGINT":
                    self.connection.execute(
                        f"ALTER TABLE {table} ALTER COLUMN {name} SET DATA TYPE BIGINT"
                    )
        order_columns = {
            row[1].lower()
            for row in self.connection.execute("PRAGMA table_info('market_orders')").fetchall()
        }
        if "seq_num" not in order_columns:
            self.connection.execute("ALTER TABLE market_orders ADD COLUMN seq_num INTEGER")

        self.connection.execute("""
                CREATE TABLE IF NOT EXISTS market_option_expiration (
                    day INTEGER,
                    asset_id INTEGER,
                    exercise_price DOUBLE,
                    premium DOUBLE)
                """)

        ##################
        ###  L1 layer tables
        ##################

        self.connection.execute("""
                CREATE TABLE IF NOT EXISTS l1_group_flows (
                    day             INTEGER,
                    time_tick       INTEGER,
                    asset_id        INTEGER,
                    agent_id        INTEGER,
                    agent_group     VARCHAR,
                    cp_group        VARCHAR,
                    volume_buy      DOUBLE,
                    volume_sell     DOUBLE,
                    cash_buy        DOUBLE,
                    cash_sell       DOUBLE
                )""")

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS l1_eod_group_flows (
                day          INTEGER,
                asset_id     INTEGER,
                agent_group  VARCHAR,
                cp_group     VARCHAR,
                volume_buy   DOUBLE,
                volume_sell  DOUBLE,
                cash_buy     DOUBLE,
                cash_sell    DOUBLE
            )
        """)

    ############# methods for making data persistent ###############################

    def save_security(self, security: Security) -> None:
        self.connection.execute(
            """
            INSERT INTO securities_definition (
                asset_id,
                instrument_class,
                market_type,
                name,
                eod_status,
                reference_price,
                currency
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            parameters=[
                security.asset_id,
                security.instrument_class,
                security.market_type,
                security.name,
                security.eod_status,
                security.reference_price,
                security.currency,
            ],
        )

    def save_index(self, index: Index) -> None:
        self.connection.execute(
            """
            INSERT INTO securities_indices (
                index_id,
                name,
                short_name
            ) VALUES (?, ?, ?)
        """,
            parameters=[index.index_id, index.name, index.short_name],
        )

    def save_index_components(self, components_df: pd.DataFrame) -> None:
        self.connection.register("components_df", components_df)
        try:
            self.connection.execute("""
                INSERT INTO securities_index_components (
                    index_id,
                    asset_id,
                    weight,
                    valuation_coefficient
                )
                SELECT
                    index_id,
                    asset_id,
                    weight,
                    valuation_coefficient
                FROM components_df
            """)
        finally:
            self.connection.unregister("components_df")

    def save_future(self, future: Future) -> None:
        self.connection.execute(
            query="""
            INSERT INTO securities_futures (contract_id, underlying_type, underlying_id,
                                expiration_day, multiplier, name, short_name)
            VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
            parameters=[
                future.asset_id,
                "index",
                future.underlying.asset_id,
                future.expiration,
                future.multiplier,
                future.name,
                future.short_name,
            ],
        )

    ###########################################################################################

    # the players :)
    def save_agent(self, agent: Agent) -> None:
        self.connection.execute(
            """
            INSERT INTO agent_definitions (
                agent_id,
                name,
                group_name,
                configuration
            )
            VALUES (?, ?, ?, ?)
        """,
            parameters=[agent.agent_id, agent.name, agent.group, agent.configuration],
        )

    def save_position_history(self, position_history_df: pd.DataFrame) -> None:
        self.connection.register("position_history_df", position_history_df)

        self.connection.execute("""
            INSERT INTO agent_position_history (day, time_tick, agent_id, asset_id, position)
            SELECT day, time_tick, agent_id, asset_id, position
            FROM position_history_df
        """)
        # deleted column: position_value

        self.connection.unregister("position_history_df")

    def save_futures_position_history(self, position_history_df: pd.DataFrame) -> None:
        # the same as position_history, but for the futures or derivatives as value calculation differs
        self.connection.register("position_history_df", position_history_df)

        self.connection.execute("""
            INSERT INTO agent_futures_position_history (day, time_tick, agent_id, asset_id, position)
            SELECT day, time_tick, agent_id, asset_id, position
            FROM position_history_df
        """)
        # deleted column: position_value

        self.connection.unregister("position_history_df")

    def save_futures_value_history(self, futures_value_df: pd.DataFrame) -> None:
        self.connection.register("futures_value_df", futures_value_df)

        self.connection.execute("""
            INSERT INTO agent_futures_value_history (day, time_tick, agent_id, asset_id,
                                                    position, avg_initial_price, collateral, unsettled_pnl)
            SELECT day, time_tick, agent_id, asset_id, position, avg_initial_price,
                collateral, unsettled_pnl
            FROM futures_value_df
        """)

        self.connection.unregister("futures_value_df")

    def save_eod_derivative_open_interest(self, rows: list[dict]) -> None:
        if not rows:
            return
        columns = (
            "day",
            "asset_id",
            "instrument_class",
            "open_interest",
            "long_contracts",
            "short_contracts",
        )
        self.connection.executemany(
            f"INSERT INTO eod_derivative_open_interest ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})",
            [tuple(row[column] for column in columns) for row in rows],
        )

    def save_eod_instrument_liquidity(self, rows: list[dict]) -> None:
        if not rows:
            return
        columns = (
            "day",
            "asset_id",
            "instrument_class",
            "historical_daily_volume",
            "executed_volume",
            "submitted_buy_volume",
            "submitted_sell_volume",
            "mm_submitted_buy_volume",
            "mm_submitted_sell_volume",
            "mm_executed_volume",
            "mm_inventory_limit",
            "mm_daily_volume_limit",
            "mm_blocked_quote_calls",
        )
        self.connection.executemany(
            f"INSERT INTO eod_instrument_liquidity ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})",
            [tuple(row.get(column) for column in columns) for row in rows],
        )

    def save_eod_position(self, eod_position_df: pd.DataFrame) -> None:
        self.connection.register("eod_position_df", eod_position_df)

        self.connection.execute("""
            INSERT INTO eod_agent_positions (day, agent_id, asset_id, position)
            SELECT day, agent_id, asset_id, position
            FROM eod_position_df
        """)
        # deleted column: position_value

        self.connection.unregister("eod_position_df")

    def save_eod_futures_position(self, eod_position_df: pd.DataFrame) -> None:
        self.connection.register("eod_position_df", eod_position_df)

        self.connection.execute("""
            INSERT INTO eod_agent_futures_position (day, agent_id, asset_id, position)
            SELECT day, agent_id, asset_id, position
            FROM eod_position_df
        """)
        # deleted column: position_value

        self.connection.unregister("eod_position_df")

    def save_eod_futures_value(self, eod_futures_value_df: pd.DataFrame) -> None:
        self.connection.register("eod_futures_value_df", eod_futures_value_df)

        self.connection.execute("""
            INSERT INTO eod_agent_futures_value (day, agent_id, asset_id,
                                                    position, avg_initial_price, collateral, unsettled_pnl)
            SELECT day, agent_id, asset_id, position, avg_initial_price,
                collateral, unsettled_pnl
            FROM eod_futures_value_df
        """)

        self.connection.unregister("eod_futures_value_df")

    def save_portfolio_value_history(self, portfolio_value_history_df: pd.DataFrame) -> None:
        df = portfolio_value_history_df.copy()
        df["portfolio_value"] = df["portfolio_value"].astype("float64")

        self.connection.register("portfolio_value_history_df", df)
        try:
            self.connection.execute("""
                INSERT INTO agent_portfolio_value_history
                    (day, time_tick, agent_id, portfolio_value)
                SELECT
                    day, time_tick, agent_id, portfolio_value
                FROM portfolio_value_history_df
            """)
        finally:
            self.connection.unregister("portfolio_value_history_df")

    def save_eod_portfolio_value(self, eod_portfolio_value_df: pd.DataFrame) -> None:
        self.connection.register("eod_portfolio_value_df", eod_portfolio_value_df)
        self.connection.execute("""
                INSERT INTO eod_agent_portfolio_value (day, agent_id, portfolio_value)
                SELECT day, agent_id, portfolio_value
                FROM eod_portfolio_value_df
        """)

        self.connection.unregister("eod_portfolio_value_df")

    def save_cash_history(self, cash_history_df: pd.DataFrame) -> None:
        self.connection.register("cash_history_df", cash_history_df)
        self.connection.execute("""
            INSERT INTO agent_cash_history (day, time_tick, agent_id, cash, currency)
            SELECT day, time_tick, agent_id, cash, currency
            FROM cash_history_df
        """)

        self.connection.unregister("cash_history_df")

    def save_eod_cash(self, eod_cash_df: pd.DataFrame) -> None:
        self.connection.register("eod_cash_df", eod_cash_df)
        self.connection.execute("""
            INSERT INTO eod_agent_cash (day, agent_id, cash, currency)
            SELECT day, agent_id, cash, currency
            FROM eod_cash_df
        """)

        self.connection.unregister("eod_cash_df")

    def save_traded_prices(self, traded_prices_df: pd.DataFrame) -> None:
        # TODO: add version for derivatives, including theoretical - needed?
        self.connection.register("traded_prices_df", traded_prices_df)

        if "theoretical" in traded_prices_df.columns:
            self.connection.execute("""
                            INSERT INTO market_prices
                            SELECT day, time_tick, asset_id, open, high, low, close, volume, theoretical
                            FROM traded_prices_df      
                        """)
        else:
            self.connection.execute("""
                INSERT INTO market_prices
                SELECT day, time_tick, asset_id, open, high, low, close, volume, NULL
                FROM traded_prices_df      
            """)

        self.connection.unregister("traded_prices_df")

    def save_eod_prices(self, eod_prices_df: pd.DataFrame) -> None:
        # TODO: add version for derivatives, including theoretical - needed?
        self.connection.register("eod_prices_df", eod_prices_df)

        if "theoretical" in eod_prices_df.columns:
            self.connection.execute("""
                            INSERT INTO eod_prices
                            SELECT day, asset_id, open, high, low, close, volume, theoretical
                            FROM eod_prices_df      
                        """)
        else:
            self.connection.execute("""
                INSERT INTO eod_prices
                SELECT day, asset_id, open, high, low, close, volume, NULL
                FROM eod_prices_df      
            """)

        self.connection.unregister("eod_prices_df")

    def save_orders(self, orders_df: pd.DataFrame) -> None:
        # Legacy callers may supply pre-sequence audit rows. Preserve the new
        # schema while treating their unrecorded queue position as SQL NULL.
        if "seq_num" not in orders_df.columns:
            orders_df = orders_df.assign(
                seq_num=pd.Series(pd.NA, index=orders_df.index, dtype="Int64")
            )
        self.connection.register("orders_df", orders_df)
        self.connection.execute("""
            INSERT INTO market_orders (
                day, price, order_type, quantity, agent_id, time, order_id,
                asset_id, executed_price, executed_mode, parent_id,
                root_order_id, seq_num, matched_with, valid_until, status,
                cancel_reason, cancel_time, executed_quantity
            )
            SELECT  day,
                    price,
                    order_type,
                    quantity,
                    agent_id,
                    time,
                    order_id,
                    asset_id,
                    executed_price,
                    executed_mode,
                    parent_id,
                    root_order_id,
                    seq_num,
                    matched_with,
                    valid_until,
                    status,
                    cancel_reason,
                    cancel_time,
                    executed_quantity
            FROM orders_df
        """)
        self.connection.unregister("orders_df")

    def save_order_flow_checks(self, checks: dict[str, list[dict]]) -> None:
        """Insert typed facts without registering frames on a busy DuckDB connection."""
        validate_checks(checks)
        cursor = self.connection.cursor()
        try:
            for table, records in checks.items():
                if not records:
                    continue
                names = tuple(check_columns(table))
                fields = ", ".join(names)
                if len(records) < 50:
                    placeholders = ", ".join("?" for _ in names)
                    sql = f"INSERT INTO {table} ({fields}) VALUES ({placeholders})"
                    cursor.executemany(sql, [tuple(row[c] for c in names) for row in records])
                    continue

                # The order/tick facts can contain thousands of records. A
                # DataFrame + INSERT SELECT executes as a bulk DuckDB operation
                # instead of one INSERT per row. Use this *cursor* rather than
                # the shared connection: other EoD queries may leave results
                # pending on the shared connection.
                frame = pd.DataFrame.from_records(records, columns=names)
                temporary_name = "_eod_check_batch"
                cursor.register(temporary_name, frame)
                try:
                    cursor.execute(
                        f"INSERT INTO {table} ({fields}) SELECT {fields} FROM {temporary_name}"
                    )
                    # Consume the command result before unregistering the frame.
                    cursor.fetchall()
                finally:
                    cursor.unregister(temporary_name)
        finally:
            cursor.close()

    def execution_id_metrics(self, *, day: int, asset_id: int, expected_count: int) -> dict:
        """Return independently verified database-generated ID metrics."""
        cursor = self.connection.cursor()
        try:
            stored, distinct_ids, null_ids = cursor.execute(
                """SELECT COUNT(*), COUNT(DISTINCT execution_id),
                          COUNT(*) FILTER (WHERE execution_id IS NULL)
                   FROM market_executions WHERE day = ? AND asset_id = ?""",
                [day, asset_id],
            ).fetchall()[0]
        finally:
            cursor.close()
        return {
            "day": day,
            "asset_id": asset_id,
            "expected": expected_count,
            "stored": stored,
            "distinct_ids": distinct_ids,
            "null_ids": null_ids,
            "duplicate_ids": stored - distinct_ids - null_ids,
            "count_diff": stored - expected_count,
            "passed": stored == distinct_ids == expected_count and null_ids == 0,
        }

    def verify_execution_ids(
        self, *, day: int, asset_id: int, expected_count: int
    ) -> tuple[bool, str]:
        # Retained for compatibility with the earlier repository tests.
        row = self.execution_id_metrics(day=day, asset_id=asset_id, expected_count=expected_count)
        return row["passed"], (
            f"stored={row['stored']}, distinct_ids={row['distinct_ids']}, "
            f"expected={row['expected']}, null_ids={row['null_ids']}"
        )

    def save_executions(self, executions_df: pd.DataFrame) -> None:
        """Write one canonical row per execution; empty sessions are valid."""
        if executions_df.empty:
            return
        self.connection.register("executions_df", executions_df)
        try:
            self.connection.execute("""
                INSERT INTO market_executions (
                    day, time_tick, event_seq, arrival_seq,
                    asset_id, price, quantity, buy_order_id, sell_order_id,
                    buy_agent_id, sell_agent_id, aggressor_side, trading_phase
                )
                SELECT
                    day, time_tick, event_seq, arrival_seq,
                    asset_id, price, quantity, buy_order_id, sell_order_id,
                    buy_agent_id, sell_agent_id, aggressor_side, trading_phase
                FROM executions_df
            """)
        finally:
            self.connection.unregister("executions_df")

    def save_trades(self, trades_df: pd.DataFrame) -> None:
        # matched_orders aka trades
        self.connection.register("trades_df", trades_df)
        self.connection.execute("""
            INSERT INTO market_trades (day, asset_id, agent_id, executed_time, matched_with, executed_mode, executed_price,
                    order_id, order_side, executed_volume, cash, phase)
            SELECT day,
                    asset_id,
                    agent_id,
                    executed_time,
                    matched_with,
                    executed_mode,
                    executed_price,
                    order_id,
                    order_side,
                    executed_volume,
                    cash,
                    phase,
            FROM trades_df
        """)
        self.connection.unregister("trades_df")

    def save_option_expiration(self, option_expiration_df: pd.DataFrame) -> None:
        self.connection.register("option_expiration_df", option_expiration_df)

        self.connection.execute("""
        INSERT INTO market_option_expiration (day, asset_id, exercise_price, premium)
        SELECT day, asset_id, exercise_price, premium
        FROM option_expiration_df
        """)

        self.connection.unregister("option_expiration_df")

    ######################################################################################
    #########   methods for data extraction   ############################################
    ######################################################################################

    # for multiday plotting
    def get_eod_positions(self, agent_id: int) -> pd.DataFrame:
        return self.connection.execute(
            query="""
                SELECT day, asset_id, position
                FROM eod_agent_positions
                WHERE agent_id = ?
            """,
            parameters=[agent_id],
        ).fetchdf()

    def get_eod_futures_positions(self, agent_id: int) -> pd.DataFrame:
        return self.connection.execute(
            query="""
                SELECT day, asset_id, position
                FROM eod_agent_futures_position
                WHERE agent_id = ?
            """,
            parameters=[agent_id],
        ).fetchdf()

    def get_eod_prices(self, asset_id: int) -> pd.DataFrame:
        return self.connection.execute(
            query="""
                SELECT day, open, high, low, close, volume, theoretical
                FROM eod_prices
                WHERE asset_id = ?
            """,
            parameters=[asset_id],
        ).fetchdf()

    def get_eod_index_values(self, index_id: int) -> pd.DataFrame:
        return self.connection.execute(
            query="""
                SELECT day, open, high, low, close
                FROM eod_index_values
                WHERE index_id = ?
            """,
            parameters=[index_id],
        ).fetchdf()

    def get_eod_future_rates(self, contract_id: int) -> pd.DataFrame:
        return self.connection.execute(
            query="""
                SELECT day, open, high, low, close, volume, theoretical, lop
                FROM eod_future_rates
                WHERE contract_id = ?
            """,
            parameters=[contract_id],
        ).fetchdf()

    def get_eod_cash(self, agent_id: int) -> pd.DataFrame:
        return self.connection.execute(
            query="""
                SELECT day, currency, cash
                FROM eod_agent_cash
                WHERE agent_id = ?
            """,
            parameters=[agent_id],
        ).fetchdf()

    def get_eod_portfolio_values(self, agent_id: int) -> pd.DataFrame:
        return self.connection.execute(
            query="""
                SELECT day, portfolio_value
                FROM eod_agent_portfolio_value
                WHERE agent_id = ?
            """,
            parameters=[agent_id],
        ).fetchdf()

    ### get L1 layer data:
    def get_group_flows(self, agent_id: int) -> pd.DataFrame:
        return self.connection.execute(
            query="""
            SELECT
                day,
                time_tick,
                asset_id,
                agent_id,
                agent_group,
                cp_group,
                volume_buy,
                volume_sell,
                cash_buy,
                cash_sell
            FROM l1_group_flows
            WHERE agent_id = ?
            ORDER BY day, time_tick, asset_id, cp_group
            """,
            parameters=[agent_id],
        ).df()

    def get_all_group_flows(self) -> pd.DataFrame:
        return self.connection.execute("""
            SELECT day, time_tick, asset_id, agent_group, cp_group,
                   SUM(volume_buy) AS volume_buy,
                   SUM(volume_sell) AS volume_sell,
                   SUM(cash_buy) AS cash_buy,
                   SUM(cash_sell) AS cash_sell
            FROM l1_group_flows
            GROUP BY day, time_tick, asset_id, agent_group, cp_group
            ORDER BY agent_group, day, time_tick, asset_id, cp_group
        """).fetchdf()

    def get_all_eod_group_flows(self) -> pd.DataFrame:
        return self.connection.execute("""
            SELECT *
            FROM l1_eod_group_flows
            ORDER BY day, asset_id, agent_group, cp_group
        """).fetchdf()

    def get_execution_volumes_by_group(self) -> pd.DataFrame:
        return self.connection.execute(EXECUTION_VOLUME_SQL).fetchdf()

    #################################################################################################
    ##          calculations in the DB
    #################################################################################################

    def calculate_index_values(self, day: int) -> None:
        # calculate intraday index values for all indices
        self.connection.execute(
            query="""
                INSERT INTO
                    market_index_values (day, time_tick, index_id, open, high, low, close)
                SELECT tp.day, tp.time_tick, ic.index_id,
                        sum(ic.VALUATION_COEFFICIENT * tp."open" ),
                        sum(ic.VALUATION_COEFFICIENT * tp."close" ),
                        sum(ic.VALUATION_COEFFICIENT * tp."close" ),
                        sum(ic.VALUATION_COEFFICIENT * tp."close" ),
                FROM securities_index_components ic
                LEFT JOIN market_prices tp
                    ON ic.asset_id = tp.asset_id
                WHERE tp.day = ?
                GROUP BY tp.day, tp.time_tick, ic.index_id
            """,
            parameters=[day],
        )

    # combine eod_prices into eod_index_values:
    def calculate_eod_index_values(self, day: int) -> pd.DataFrame:
        return self.connection.execute(
            query="""
                INSERT INTO eod_index_values (day, index_id, open, high, low, close)
                SELECT iv.day, iv.index_id, 
                    FIRST(iv."open" ORDER BY iv.time_tick) AS open,
                    MAX(iv."close" ) as high,
                    MIN(iv."close" ) as low,
                    LAST(iv."close" ORDER BY iv.time_tick) AS close,
                FROM main.market_index_values iv 
                WHERE iv."day" = ?
                GROUP BY iv.day, iv.index_id""",
            parameters=[day],
        ).fetchdf()

    ### L1 calculations

    def calculate_group_flows(self) -> None:
        """Rebuild L1 group flows from persisted two-sided executions."""
        self.connection.execute("BEGIN TRANSACTION")
        try:
            self.connection.execute("DELETE FROM l1_group_flows")
            self.connection.execute(GROUP_FLOW_INSERT_SQL)
            self.connection.execute("COMMIT")
        except Exception:
            self.connection.execute("ROLLBACK")
            raise

    def calculate_eod_group_flows(self) -> None:
        """Rebuild daily group flows from intraday L1 data."""
        self.connection.execute("BEGIN TRANSACTION")

        try:
            self.connection.execute("DELETE FROM l1_eod_group_flows")
            self.connection.execute(EOD_GROUP_FLOW_INSERT_SQL)
            self.connection.execute("COMMIT")
        except Exception:
            self.connection.execute("ROLLBACK")
            raise

    def save_eod_agent_var_parametric(self, rows):
        self.connection.executemany(
            "INSERT INTO eod_agent_var_parametric VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                tuple(
                    row[k]
                    for k in (
                        "day",
                        "agent_id",
                        "confidence_level",
                        "horizon_days",
                        "var_amount",
                        "portfolio_value",
                        "base_currency",
                        "covered_exposure",
                        "excluded_exposure",
                        "calibration_id",
                    )
                )
                for row in rows
            ],
        ) if rows else None

    def _save_eod_agent_var_rows(self, table: str, rows: list[dict]) -> None:
        if not rows:
            return
        columns = (
            "day",
            "agent_id",
            "confidence_level",
            "horizon_days",
            "var_amount",
            "portfolio_value",
            "base_currency",
            "covered_exposure",
            "excluded_exposure",
            "calibration_id",
        )
        placeholders = ", ".join("?" for _ in columns)
        self.connection.executemany(
            f'INSERT INTO "{table}" ({", ".join(columns)}) VALUES ({placeholders})',
            [tuple(row[column] for column in columns) for row in rows],
        )

    def save_eod_agent_var_historical(self, rows: list[dict]) -> None:
        self._save_eod_agent_var_rows("eod_agent_var_historical", rows)

    def save_eod_agent_var_montecarlo(self, rows: list[dict]) -> None:
        self._save_eod_agent_var_rows("eod_agent_var_montecarlo", rows)

    # Named risk operations: SQL and backend details live under marketsim/database.
    def ensure_risk_calibration_tables(self) -> None:
        ensure_daily_calibration_tables(self)

    def publish_risk_calibration(self, calibration_id, instruments, pairs, **details) -> None:
        publish_daily_calibration(self, calibration_id, instruments, pairs, **details)

    def load_parametric_calibration(self, calibration_id, *, source_connection=None):
        return load_parametric_statistics(self, calibration_id, source_connection=source_connection)

    def needs_local_greek_calibration(self) -> bool:
        return uses_local_greek_calibration(self)

    def fetch_source_greek_calibration(self, calibration_id):
        return fetch_source_greek_statistics(calibration_id)

    def import_greek_calibration(self, calibration_id, data) -> bool:
        return import_greek_calibration(self, calibration_id, data)

    def load_greek_sigmas(self, calibration_id):
        return load_greek_sigmas(self, calibration_id)

    def ensure_greek_tables(self) -> None:
        ensure_greek_tables(self)

    def save_greek_inputs(self, calibration_id, rates, dividends, sigmas) -> None:
        persist_greek_inputs(self, calibration_id, rates, dividends, sigmas)

    def save_eod_greek_results(self, day, calibration_id, options, agents) -> None:
        persist_eod_greek_results(self, day, calibration_id, options, agents)

    def close(self) -> None:
        self.connection.close()
