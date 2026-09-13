-- =============================================================================
-- CASCADE database schema
-- PostgreSQL 16 + TimescaleDB migration
-- Source: Formulas doc v2.2, Section 5 — corrected
--
-- Changes from the previous version:
--   1. Removed the retention policy on liquidation_events (was 30 days).
--      This table is the historical validation dataset, not ephemeral
--      telemetry — pruning it would delete the exact data Week 6 needs.
--   2. Added a unique constraint on loans so sync_loan_book can UPSERT
--      instead of duplicating rows on every sync interval.
--   3. Added an index on loans.collateral_asset (used by the loan_risk join).
--   4. Changed loan_risk from INNER JOIN to LEFT JOIN against current_prices,
--      so a missing/mismatched price surfaces as NULL instead of silently
--      dropping the loan from every downstream query.
--   5. Extended liquidation_events with block_number, gas_price_gwei,
--      receive_a_token, and e_mode — needed to validate the gas-freeze model
--      and the market-impact model against real historical liquidations.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- 0. Enable TimescaleDB extension
-- ---------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- ---------------------------------------------------------------------------
-- 1. Loans table
-- ---------------------------------------------------------------------------
-- health_factor is deliberately NOT a column here: price is a shared,
-- constantly-changing value owned by Oracle, not a per-loan fact, so it
-- lives in current_prices and is joined at query time (see loan_risk below).
--
-- liquidation_price uses NULLIF to guard against division by zero.
--
-- UNIQUE(wallet, collateral_asset, debt_asset) lets sync_loan_book UPSERT
-- instead of inserting duplicate rows on every sync:
--
--   INSERT INTO loans (wallet, collateral_asset, collateral_amount,
--                       debt_asset, debt_amount, liquidation_threshold,
--                       liquidation_bonus)
--   VALUES (:wallet, :collateral_asset, :collateral_amount,
--           :debt_asset, :debt_amount, :liquidation_threshold,
--           :liquidation_bonus)
--   ON CONFLICT (wallet, collateral_asset, debt_asset)
--   DO UPDATE SET collateral_amount = EXCLUDED.collateral_amount,
--                 debt_amount = EXCLUDED.debt_amount,
--                 liquidation_threshold = EXCLUDED.liquidation_threshold,
--                 liquidation_bonus = EXCLUDED.liquidation_bonus,
--                 updated_at = NOW();
--
-- This still won't remove positions that closed on-chain — sync_loan_book
-- needs its own "mark inactive if missing from the latest full pull" step;
-- that's application logic, not something the schema alone can enforce.

CREATE TABLE IF NOT EXISTS loans (
    id SERIAL PRIMARY KEY,
    wallet TEXT NOT NULL,
    collateral_asset TEXT NOT NULL,
    collateral_amount DOUBLE PRECISION NOT NULL,
    debt_asset TEXT NOT NULL,
    debt_amount DOUBLE PRECISION NOT NULL,
    liquidation_threshold DOUBLE PRECISION NOT NULL,
    liquidation_bonus DOUBLE PRECISION NOT NULL,
    liquidation_price DOUBLE PRECISION GENERATED ALWAYS AS (
        debt_amount / NULLIF(collateral_amount * liquidation_threshold, 0)
    ) STORED,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_loans_position UNIQUE (wallet, collateral_asset, debt_asset)
);

CREATE INDEX idx_liquidation_price ON loans(liquidation_price);
CREATE INDEX idx_loans_wallet ON loans(wallet);
CREATE INDEX idx_loans_collateral_asset ON loans(collateral_asset);

-- ---------------------------------------------------------------------------
-- 2. Market data — time-series history (hypertable)
-- ---------------------------------------------------------------------------
CREATE TABLE market_data (
    time TIMESTAMPTZ NOT NULL,
    asset TEXT NOT NULL,
    price DOUBLE PRECISION NOT NULL,
    volume DOUBLE PRECISION NOT NULL
);

SELECT create_hypertable('market_data', by_range('time'));
CREATE INDEX idx_market_data_asset_time ON market_data (asset, time DESC);

-- ---------------------------------------------------------------------------
-- 3. Current prices — hot-read cache (plain table)
-- ---------------------------------------------------------------------------
-- Populated by Oracle's fetch_price_feed on every poll, upserted by asset:
--
--   INSERT INTO current_prices (asset, price, volume, updated_at)
--   VALUES (:asset, :price, :volume, NOW())
--   ON CONFLICT (asset) DO UPDATE
--   SET price = EXCLUDED.price, volume = EXCLUDED.volume, updated_at = NOW();
--
-- Asset symbols here MUST match loans.collateral_asset exactly (see the
-- loan_risk note below) — normalize both to the same canonical symbol set
-- at ingestion time.

CREATE TABLE current_prices (
    asset TEXT PRIMARY KEY,
    price DOUBLE PRECISION NOT NULL,
    volume DOUBLE PRECISION NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- 4. Loan risk view
-- ---------------------------------------------------------------------------
-- LEFT JOIN, not INNER JOIN: Undertaker (AaveKit) and Oracle (CoinGecko) are
-- two independently-owned ingestion pipelines hitting two different APIs —
-- nothing guarantees their asset symbols match exactly. An INNER JOIN would
-- silently drop any loan whose price hasn't landed yet or whose symbol
-- doesn't match, with no error. LEFT JOIN surfaces that as current_price IS
-- NULL instead, which Undertaker's queries can check for explicitly.

CREATE VIEW loan_risk AS
SELECT
    l.*,
    p.price AS current_price,
    (l.collateral_amount * p.price * l.liquidation_threshold)
        / NULLIF(l.debt_amount, 0) AS health_factor
FROM loans l
LEFT JOIN current_prices p ON p.asset = l.collateral_asset;

-- ---------------------------------------------------------------------------
-- 5. Liquidation events (hypertable) — historical validation dataset
-- ---------------------------------------------------------------------------
-- This is NOT ephemeral telemetry — it's the historical record used to
-- validate the swarm against real cascades (e.g. Jan-Feb 2026). Do not put a
-- short retention policy on this table (see Section 7 below).
--
-- Columns beyond the raw price:
--   block_number     — canonical on-chain ordering key; also what you'll
--                       paginate/dedupe getLogs calls by during ingestion.
--   gas_price_gwei   — lets you check the gas-freeze model against real
--                       history: did liquidation activity actually slow
--                       when gas spiked during a real cascade?
--   receive_a_token  — from Aave's own LiquidationCall event. If true, the
--                       liquidator kept aTokens instead of the underlying —
--                       meaning no open-market sell, no price impact. Needed
--                       to validate the market-impact/absorption model
--                       against what liquidators actually did.
--   e_mode           — E-Mode positions use different liquidation thresholds
--                       and bonuses than the Section 6.1 constants. Some
--                       real events (e.g. the March 2026 wstETH incident)
--                       were E-Mode liquidations specifically — without this
--                       flag those rows can't be correctly interpreted.

CREATE TABLE liquidation_events (
    time TIMESTAMPTZ NOT NULL,
    block_number BIGINT NOT NULL,
    tx_hash TEXT,
    liquidated_user TEXT,
    liquidator TEXT,
    collateral_asset TEXT,
    collateral_amount DOUBLE PRECISION,
    debt_asset TEXT,
    debt_amount DOUBLE PRECISION,
    collateral_price_at_liquidation DOUBLE PRECISION,
    gas_price_gwei DOUBLE PRECISION,
    receive_a_token BOOLEAN,
    e_mode BOOLEAN
);

SELECT create_hypertable('liquidation_events', by_range('time'));
CREATE INDEX idx_liq_events_time ON liquidation_events (time DESC);
CREATE INDEX idx_liq_events_block ON liquidation_events (block_number);

CREATE UNIQUE INDEX idx_liq_events_tx_hash ON liquidation_events (time, tx_hash);  
-- ---------------------------------------------------------------------------
-- 6. Gas oracle (hypertable)
-- ---------------------------------------------------------------------------
CREATE TABLE gas_oracle (
    time TIMESTAMPTZ NOT NULL,
    gas_price_gwei DOUBLE PRECISION NOT NULL
);

SELECT create_hypertable('gas_oracle', by_range('time'));
CREATE INDEX idx_gas_oracle_time ON gas_oracle (time DESC);

CREATE VIEW latest_gas AS
SELECT gas_price_gwei, time AS timestamp
FROM gas_oracle
ORDER BY time DESC
LIMIT 1;

-- ---------------------------------------------------------------------------
-- 7. Retention policies
-- ---------------------------------------------------------------------------
-- Only genuinely ephemeral, high-frequency live ticks get pruned.
-- liquidation_events is deliberately excluded — see the Section 5 note above.

SELECT add_retention_policy('market_data', INTERVAL '7 days');
SELECT add_retention_policy('gas_oracle', INTERVAL '7 days');

