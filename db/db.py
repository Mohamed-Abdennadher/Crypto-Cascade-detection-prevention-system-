"""
Database abstraction layer supporting both SQLite (in-memory test fixtures)
and PostgreSQL (production via db_setup).
"""
import logging
import sqlite3
from typing import Optional

logger = logging.getLogger("cascade.db")

try:
    from db import db_setup
except ImportError:
    try:
        import db_setup
    except ImportError:
        db_setup = None


def get_connection(dsn_or_path: str = ":memory:"):
    if dsn_or_path == ":memory:" or str(dsn_or_path).endswith(".db"):
        conn = sqlite3.connect(dsn_or_path)
        conn.row_factory = sqlite3.Row
        return conn
    if db_setup and hasattr(db_setup, "get_connection"):
        return db_setup.get_connection()
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn):
    if isinstance(conn, sqlite3.Connection):
        cur = conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS market_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                asset TEXT,
                price REAL,
                volume REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS latest_gas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                gas_price_gwei REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS liquidation_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tx_hash TEXT UNIQUE,
                liquidated_user TEXT,
                liquidator TEXT,
                collateral_asset TEXT,
                collateral_amount REAL,
                debt_asset TEXT,
                debt_amount REAL,
                collateral_price_at_liquidation REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS loans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                wallet TEXT,
                collateral_asset TEXT,
                collateral_amount REAL,
                debt_asset TEXT,
                debt_amount REAL,
                liquidation_threshold REAL,
                liquidation_bonus REAL,
                health_factor REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(wallet, collateral_asset, debt_asset)
            );
            CREATE TABLE IF NOT EXISTS current_prices (
                asset TEXT PRIMARY KEY,
                price REAL,
                volume REAL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.commit()


def upsert_market_data(conn, asset: str, price: float, volume: float, timestamp: Optional[str] = None):
    if isinstance(conn, sqlite3.Connection):
        cur = conn.cursor()
        if timestamp:
            cur.execute(
                "INSERT INTO market_data (asset, price, volume, timestamp) VALUES (?, ?, ?, ?)",
                (asset, price, volume, timestamp),
            )
        else:
            cur.execute(
                "INSERT INTO market_data (asset, price, volume) VALUES (?, ?, ?)",
                (asset, price, volume),
            )
        conn.commit()
    elif db_setup:
        db_setup.record_price(asset, price, volume)


def record_price(asset: str, price: float, volume: float):
    if db_setup:
        db_setup.record_price(asset, price, volume)


def upsert_gas(conn, gas_price_gwei: float, timestamp: Optional[str] = None):
    if isinstance(conn, sqlite3.Connection):
        cur = conn.cursor()
        if timestamp:
            cur.execute("INSERT INTO latest_gas (gas_price_gwei, timestamp) VALUES (?, ?)", (gas_price_gwei, timestamp))
        else:
            cur.execute("INSERT INTO latest_gas (gas_price_gwei) VALUES (?)", (gas_price_gwei,))
        conn.commit()


def upsert_loan(conn, wallet: str, collateral_asset: str, collateral_amount: float,
                debt_asset: str, debt_amount: float, liquidation_threshold: float,
                liquidation_bonus: float, health_factor: Optional[float] = None):
    if isinstance(conn, sqlite3.Connection):
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO loans (wallet, collateral_asset, collateral_amount, debt_asset, debt_amount, liquidation_threshold, liquidation_bonus, health_factor)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(wallet, collateral_asset, debt_asset) DO UPDATE SET
                collateral_amount=excluded.collateral_amount,
                debt_amount=excluded.debt_amount,
                liquidation_threshold=excluded.liquidation_threshold,
                liquidation_bonus=excluded.liquidation_bonus,
                health_factor=excluded.health_factor
        """, (wallet, collateral_asset, collateral_amount, debt_asset, debt_amount, liquidation_threshold, liquidation_bonus, health_factor))
        conn.commit()
    elif db_setup:
        db_setup.upsert_loan(wallet, collateral_asset, collateral_amount, debt_asset, debt_amount, liquidation_threshold, liquidation_bonus)


def insert_liquidation_event(conn, tx_hash: str, collateral_asset: str, collateral_amount: float,
                             debt_asset: str, debt_amount: float, liquidated_user: Optional[str] = None,
                             liquidator: Optional[str] = None, collateral_price_at_liquidation: Optional[float] = None,
                             timestamp: Optional[int] = None) -> bool:
    if isinstance(conn, sqlite3.Connection):
        cur = conn.cursor()
        try:
            cur.execute("""
                INSERT INTO liquidation_events (tx_hash, liquidated_user, liquidator, collateral_asset, collateral_amount, debt_asset, debt_amount, collateral_price_at_liquidation, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (tx_hash, liquidated_user, liquidator, collateral_asset, collateral_amount, debt_asset, debt_amount, collateral_price_at_liquidation, timestamp))
            conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False
    return True


insert_gas_price = upsert_gas
insert_price_tick = upsert_market_data
