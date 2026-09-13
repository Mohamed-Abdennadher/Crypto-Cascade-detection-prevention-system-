"""CASCADE database module — PostgreSQL/TimescaleDB interface."""

from __future__ import annotations
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
# ^ Left as-is for now — it's a workaround for `from constants import ...`
# resolving correctly, and changing it without seeing the rest of the repo
# layout risks breaking that import. Worth replacing with a proper package
# (__init__.py) or `python -m` invocation when you have a moment, since this
# mutates sys.path as a side effect of merely importing this module.

import os
import time
import logging
import threading
from contextlib import contextmanager
from typing import Generator

import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.pool import ThreadedConnectionPool
from dotenv import load_dotenv, find_dotenv

from constants import (
    DB_POOL_MIN_CONN,
    DB_POOL_MAX_CONN,
    DEATH_QUEUE_PRICE_BUFFER,
)

load_dotenv(find_dotenv())

logger = logging.getLogger("cascade.db")

DATABASE_URL = os.getenv("DATABASE_URL")

_pool: ThreadedConnectionPool | None = None
_pool_lock = threading.Lock()


def get_pool(retries: int = 5, retry_delay_sec: float = 2.0) -> ThreadedConnectionPool:
    """
    Lazily create the pool on first use. Thread-safe (double-checked
    locking) since multiple agents may call this concurrently on startup.
    Retries on connection failure — useful if an agent script starts a few
    seconds before Postgres's own healthcheck passes.
    """
    global _pool
    if _pool is not None:
        return _pool

    with _pool_lock:
        if _pool is not None:  # re-check: another thread may have won the race
            return _pool

        db_url = os.getenv("DATABASE_URL") or DATABASE_URL
        if not db_url:
            raise RuntimeError("DATABASE_URL is not set. Add it to your .env file.")

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                _pool = ThreadedConnectionPool(
                    minconn=DB_POOL_MIN_CONN,
                    maxconn=DB_POOL_MAX_CONN,
                    dsn=db_url,
                )
                logger.info("DB pool initialized (attempt %d/%d)", attempt, retries)
                return _pool
            except psycopg2.OperationalError as e:
                last_error = e
                logger.warning(
                    "DB not ready yet (attempt %d/%d): %s", attempt, retries, e
                )
                if attempt < retries:
                    time.sleep(retry_delay_sec)

        raise RuntimeError(
            f"Could not connect to the database after {retries} attempts"
        ) from last_error


@contextmanager
def get_connection() -> Generator[psycopg2.extensions.connection, None, None]:
    pool = get_pool()
    conn = pool.getconn()
    try:
        yield conn
    finally:
        pool.putconn(conn)


@contextmanager
def get_cursor(
    dict_cursor: bool = True,
) -> Generator[psycopg2.extensions.cursor, None, None]:
    with get_connection() as conn:
        cursor_factory = RealDictCursor if dict_cursor else None
        cur = conn.cursor(cursor_factory=cursor_factory)
        try:
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()


# ---------------------------------------------------------------------------
# Oracle Agent — Price ingestion
# ---------------------------------------------------------------------------

def record_price(asset: str, price: float, volume: float) -> None:
    with get_cursor() as cur:
        cur.execute(
            """
            INSERT INTO market_data (time, asset, price, volume)
            VALUES (NOW(), %s, %s, %s)
            """,
            (asset, price, volume),
        )
        cur.execute(
            """
            INSERT INTO current_prices (asset, price, volume, updated_at)
            VALUES (%s, %s, %s, NOW())
            ON CONFLICT (asset) DO UPDATE
            SET price = EXCLUDED.price,
                volume = EXCLUDED.volume,
                updated_at = EXCLUDED.updated_at
            """,
            (asset, price, volume),
        )
    logger.debug("Recorded price for %s: %.2f", asset, price)


def get_latest_price(asset: str) -> dict | None:
    """Return the cached current price for a single asset."""
    with get_cursor() as cur:
        cur.execute(
            "SELECT asset, price, volume, updated_at FROM current_prices WHERE asset = %s",
            (asset,)
        )
        row = cur.fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Undertaker Agent — Loan CRUD
# ---------------------------------------------------------------------------

def upsert_loan(
    wallet: str,
    collateral_asset: str,
    collateral_amount: float,
    debt_asset: str,
    debt_amount: float,
    liquidation_threshold: float,
    liquidation_bonus: float,
) -> None:
    with get_cursor() as cur:
        cur.execute(
            """
            INSERT INTO loans (
                wallet, collateral_asset, collateral_amount,
                debt_asset, debt_amount, liquidation_threshold,
                liquidation_bonus, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
            ON CONFLICT (wallet, collateral_asset, debt_asset)
            DO UPDATE SET
                collateral_amount = EXCLUDED.collateral_amount,
                debt_amount = EXCLUDED.debt_amount,
                liquidation_threshold = EXCLUDED.liquidation_threshold,
                liquidation_bonus = EXCLUDED.liquidation_bonus,
                updated_at = NOW()
            """,
            (
                wallet, collateral_asset, collateral_amount,
                debt_asset, debt_amount, liquidation_threshold,
                liquidation_bonus,
            ),
        )


def get_loan_risk(max_health_factor: float | None = None) -> list[dict]:
    """
    Query the loan_risk view across all assets, optionally filtered by health factor ceiling.
    """
    with get_cursor() as cur:
        if max_health_factor is not None:
            cur.execute(
                """
                SELECT * FROM loan_risk
                WHERE health_factor <= %s
                ORDER BY health_factor ASC
                """,
                (max_health_factor,),
            )
        else:
            cur.execute("SELECT * FROM loan_risk ORDER BY health_factor ASC")
        return cur.fetchall()


def get_loan_risk_for_asset(asset: str, max_health_factor: float | None = None) -> list[dict]:
    """
    Query the loan_risk view for a specific collateral asset, optionally filtered by health factor ceiling.
    """
    with get_cursor() as cur:
        if max_health_factor is not None:
            cur.execute(
                """
                SELECT * FROM loan_risk
                WHERE collateral_asset = %s AND health_factor <= %s
                ORDER BY health_factor ASC
                """,
                (asset, max_health_factor),
            )
        else:
            cur.execute(
                """
                SELECT * FROM loan_risk
                WHERE collateral_asset = %s
                ORDER BY health_factor ASC
                """,
                (asset,),
            )
        return cur.fetchall()


def get_death_queue(current_price: float, asset: str, buffer_pct: float = DEATH_QUEUE_PRICE_BUFFER) -> list[dict]:
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT
                wallet,
                collateral_asset,
                collateral_amount,
                debt_asset,
                debt_amount,
                liquidation_threshold,
                liquidation_bonus,
                liquidation_price,
                (liquidation_price - %s) / %s AS distance
            FROM loans
            WHERE collateral_asset = %s
              AND liquidation_price >= %s * (1.0 - %s)
            ORDER BY distance DESC
            """,
            (
                current_price,
                current_price,
                asset,
                current_price,
                buffer_pct,
            ),
        )
        return cur.fetchall()


# ---------------------------------------------------------------------------
# Vulture / General — Gas oracle
# ---------------------------------------------------------------------------

def record_gas(gas_price_gwei: float) -> None:
    with get_cursor() as cur:
        cur.execute(
            "INSERT INTO gas_oracle (time, gas_price_gwei) VALUES (NOW(), %s)",
            (gas_price_gwei,),
        )


def get_latest_gas() -> dict | None:
    with get_cursor() as cur:
        cur.execute("SELECT * FROM latest_gas")
        row = cur.fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Generic query helpers (Fix 4)
# ---------------------------------------------------------------------------

def fetch_one(sql: str, params: tuple = ()) -> dict | None:
    """Execute *sql* and return the first row as a plain dict, or None."""
    with get_cursor() as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
        return dict(row) if row else None


def fetch_all(sql: str, params: tuple = ()) -> list[dict]:
    """Execute *sql* and return all rows as a list of plain dicts."""
    with get_cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
        return [dict(r) for r in rows] if rows else []


def get_loan_book_summary(asset: str) -> dict:
    """Return count of underwater loans and total debt at risk for *asset*."""
    sql = """
    SELECT
        COUNT(*)::numeric               AS underwater,
        COALESCE(SUM(debt_amount), 0)::numeric AS debt_at_risk
    FROM loan_risk
    WHERE health_factor < 1.0
      AND collateral_asset = %s;
    """
    row = fetch_one(sql, (asset,))
    return row if row else {"underwater": 0, "debt_at_risk": 0}