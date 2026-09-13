"""
Undertaker Agent -- Tool 1: sync_loan_book
Doc ref: Section 4.2, Tool 1.

Source: Aave's AaveKit GraphQL API, api.v3.aave.com/graphql (confirmed live
endpoint per Aave's own docs at aave.com/docs/aave-v3/getting-started/graphql
-- it doubles as a GraphQL playground for ad-hoc testing).

*** SCHEMA VERIFICATION NEEDED BEFORE THIS TALKS TO PROD ***
AaveKit v3's exact field names for "give me every open position across all
users/reserves" aren't confirmed here -- Aave's public docs describe the
endpoint and show a `chains { name chainId icon }` example, but this build
sandbox's network allowlist doesn't include api.v3.aave.com, so the schema
below could not be introspected directly. Two things make this safe to hand
off rather than guess-and-hope:

  1. `introspect_schema()` below runs a standard GraphQL __schema
     introspection query -- run it against the live endpoint first (or open
     https://api.v3.aave.com/graphql in a browser, which the docs say works
     as a playground) and diff the real `Query` type's fields against
     USER_POSITIONS_QUERY.
  2. All schema-shape assumptions are isolated in exactly one function,
     `_extract_positions()`. If the real field names differ, that's the only
     function that needs to change -- pagination, upsert, and the
     LT/bonus-fallback logic below it don't need to know or care.

The query below is written against the *pattern* AaveKit uses elsewhere in
its docs (nested reserve objects with `underlyingToken.symbol` and
`{liquidationThreshold,liquidationPenalty}.value` DecimalValue wrappers, per
aave.com/docs/aave-v3/markets/advanced) applied to a plausible
"all positions" root field. Treat it as a strong starting point to verify,
not a confirmed contract.
"""
from __future__ import annotations

import logging
import time

import requests

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

import db
import constants

logger = logging.getLogger("cascade.undertaker.sync_loan_book")

AAVEKIT_V3_GRAPHQL_ENDPOINT = "https://api.v3.aave.com/graphql"

INTROSPECTION_QUERY = """
query IntrospectQueryType {
  __schema {
    queryType {
      fields {
        name
        description
        args { name type { name kind ofType { name kind } } }
      }
    }
  }
}
"""

# NEEDS VERIFICATION -- see module docstring. `marketPositions` and its
# field names are a best-effort guess at the shape, not a confirmed field on
# the live schema.
USER_POSITIONS_QUERY = """
query LoanBookPage($marketAddress: String!, $chainId: ChainId!, $cursor: String) {
  marketPositions(
    request: { market: { address: $marketAddress, chainId: $chainId }, cursor: $cursor }
  ) {
    items {
      user { address }
      supplies {
        reserve {
          underlyingToken { symbol }
          liquidationThreshold { value }
        }
        amount { value }
        usageAsCollateralEnabled
      }
      borrows {
        reserve {
          underlyingToken { symbol }
        }
        amount { value }
      }
    }
    pageInfo { next }
  }
}
"""

MAX_RETRIES = 3
BASE_BACKOFF_SEC = 1.0


class LoanBookSyncer:
    def __init__(self, endpoint: str = AAVEKIT_V3_GRAPHQL_ENDPOINT,
                 session: requests.Session | None = None):
        self.endpoint = endpoint
        self.session = session or requests.Session()

    def introspect_schema(self) -> dict:
        """Verification helper -- run this against the live endpoint and
        inspect the returned field list/args before trusting sync_loan_book
        in anything beyond a dry run. Not called by sync_loan_book itself."""
        return self._post(INTROSPECTION_QUERY, {})

    def sync_loan_book(self, market_address: str, chain_id: int, conn,
                        page_limit: int | None = None) -> int:
        """Input: market/chain, pagination cursor (handled internally here --
        caller just gives the market/chain to sync).
        Output: normalized rows upserted into `loans`. Returns row count.

        Cadence: call this on LOAN_SYNC_INTERVAL_SEC (5 min, Section 6.3) in
        live mode -- positions don't need sub-second freshness the way price
        does.
        """
        cursor = None
        total = 0
        pages = 0
        while True:
            payload = self._post(USER_POSITIONS_QUERY, {
                "marketAddress": market_address,
                "chainId": chain_id,
                "cursor": cursor,
            })
            positions = self._extract_positions(payload)
            for loan in positions:
                db.upsert_loan(conn, **loan)
            total += len(positions)
            pages += 1

            cursor = self._next_cursor(payload)
            if cursor is None:
                break
            if page_limit is not None and pages >= page_limit:
                logger.info("sync_loan_book: hit page_limit=%d, stopping early", page_limit)
                break

        logger.info("sync_loan_book: upserted %d loan rows across %d page(s)", total, pages)
        return total

    def _post(self, query: str, variables: dict) -> dict:
        delay = BASE_BACKOFF_SEC
        last_exc = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = self.session.post(
                    self.endpoint,
                    json={"query": query, "variables": variables},
                    timeout=15,
                )
                resp.raise_for_status()
                payload = resp.json()
                if "errors" in payload:
                    raise RuntimeError(f"AaveKit GraphQL errors: {payload['errors']}")
                return payload
            except Exception as exc:  # noqa: BLE001 - deliberately broad, we retry
                last_exc = exc
                logger.warning("AaveKit request attempt %d/%d failed: %s",
                               attempt, MAX_RETRIES, exc)
                time.sleep(delay)
                delay *= 2
        raise last_exc

    @staticmethod
    def _next_cursor(payload: dict) -> str | None:
        # NEEDS VERIFICATION alongside USER_POSITIONS_QUERY.
        return payload.get("data", {}).get("marketPositions", {}) \
                      .get("pageInfo", {}).get("next")

    @staticmethod
    def _extract_positions(payload: dict) -> list[dict]:
        """*** The one function to rewrite once the real schema is confirmed. ***
        Turns one page of AaveKit's response into loan-table-shaped dicts:
        {wallet, collateral_asset, collateral_amount, debt_asset, debt_amount,
         liquidation_threshold, liquidation_bonus}.

        Simplification (matches the doc's note in Section 5.1): the `loans`
        table is one row per (wallet, collateral asset, debt asset), not a
        full account-level aggregate the way Aave itself computes health
        factor. A user with multiple supplied or borrowed reserves yields
        multiple rows here, one per (largest) collateral x debt pairing --
        this fetcher pairs each user's largest collateral-enabled supply
        with each of their borrows, which is a reasonable MVP simplification
        but will under/over-count wallets with several simultaneous
        collateral assets. Flag this the same way the doc flags its own
        one-collateral-one-debt schema simplification.

        Prefers the API's own liquidationThreshold when present; falls back
        to constants.get_lt_rate()/get_bonus_rate() (Section 6.1) only when
        the API omits it -- per the Section 6.1 note, live values should win.
        """
        items = payload.get("data", {}).get("marketPositions", {}).get("items", [])
        rows = []
        for item in items:
            wallet = item["user"]["address"]

            collateral_supplies = [
                s for s in item.get("supplies", []) if s.get("usageAsCollateralEnabled")
            ]
            if not collateral_supplies or not item.get("borrows"):
                continue  # nothing borrowed against, or no collateral enabled -- not a "loan"

            # Largest collateral-enabled supply, by raw amount, as the MVP
            # single-collateral simplification described above.
            primary_supply = max(collateral_supplies, key=lambda s: float(s["amount"]["value"]))
            collateral_symbol = primary_supply["reserve"]["underlyingToken"]["symbol"]
            collateral_amount = float(primary_supply["amount"]["value"])

            api_lt = primary_supply["reserve"].get("liquidationThreshold", {}).get("value")
            liquidation_threshold = float(api_lt) if api_lt is not None \
                else constants.get_lt_rate(collateral_symbol)
            liquidation_bonus = constants.get_bonus_rate(collateral_symbol)

            for borrow in item["borrows"]:
                debt_symbol = borrow["reserve"]["underlyingToken"]["symbol"]
                debt_amount = float(borrow["amount"]["value"])
                if debt_amount <= 0:
                    continue
                rows.append({
                    "wallet": wallet,
                    "collateral_asset": collateral_symbol,
                    "collateral_amount": collateral_amount,
                    "debt_asset": debt_symbol,
                    "debt_amount": debt_amount,
                    "liquidation_threshold": liquidation_threshold,
                    "liquidation_bonus": liquidation_bonus,
                })
        return rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    syncer = LoanBookSyncer()
    # Verify the schema before trusting the sync below -- see module docstring.
    print(syncer.introspect_schema())


# =============================================================================
# Undertaker Agent -- Tool 2: fetch_liquidation_history
# Doc ref: Section 4.2, Tool 2.
#
# Source: LiquidationCall event logs on the Aave V3 Pool contract, read
# directly via eth_getLogs-style log queries (the doc explicitly allows
# "subgraph or getLogs" -- this uses getLogs specifically because, unlike
# sync_loan_book's GraphQL schema above, there's no unconfirmed field-name
# risk here: it reads raw event topics/data straight off the contract, whose
# ABI is public and stable.
#
# Everything identifying, below, is independently verified, not guessed:
#   - Aave V3 Ethereum Pool address (0x8787...fa4e2) -- confirmed from Aave's
#     own docs (aave.com/docs/aave-v3/markets/advanced).
#   - The LiquidationCall event signature -- confirmed from the aave-v3-core
#     GitHub repo (LiquidationLogic.sol).
#   - LIQUIDATION_CALL_TOPIC0 -- computed here (not memorized) via a real
#     Keccak-256 of that exact signature string, so it can't be a
#     mis-transcribed hash:
#       from Crypto.Hash import keccak
#       h = keccak.new(digest_bits=256)
#       h.update(b"LiquidationCall(address,address,address,uint256,uint256,address,bool)")
#       print("0x" + h.hexdigest())
#   - The 5 reserve addresses in RESERVE_ADDRESS_TO_SYMBOL -- confirmed
#     against Etherscan's token pages, not recalled from memory.
#
# Uses Etherscan's V2 log API (same base URL / chainid pattern as
# ingestion/vulture.py) since it's already wired into this project and its
# `logs.getLogs` endpoint is one of its stable, long-standing modules.
# =============================================================================

AAVE_V3_ETHEREUM_POOL = "0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2"

LIQUIDATION_CALL_TOPIC0 = (
    "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"
)

ETHERSCAN_V2_API_BASE = "https://api.etherscan.io/v2/api"
ETH_MAINNET_CHAIN_ID = 1

# address (lowercase) -> (symbol, decimals). Only the 5 assets this project's
# constants.py already knows about -- extend this if you sync other reserves.
RESERVE_ADDRESS_TO_SYMBOL = {
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": ("WETH", 18),
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": ("WBTC", 8),
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": ("USDC", 6),
    "0x6b175474e89094c44da98b954eedeac495271d0f": ("DAI", 18),
    "0xdac17f958d2ee523a2206206994597c13d831ec7": ("USDT", 6),
}


def _decode_address_from_word(word_hex: str) -> str:
    """A 32-byte (64 hex char) word holding an address has the address
    right-aligned in the last 20 bytes (40 hex chars)."""
    return "0x" + word_hex[-40:]


def _resolve_asset(address: str) -> tuple[str, int]:
    """Falls back to the raw address (with 18 decimals assumed) for any
    reserve not in RESERVE_ADDRESS_TO_SYMBOL, rather than raising --
    liquidation history for less-common reserves is still worth keeping,
    just not as a friendly symbol. Extend the table above if you hit this
    often in the data."""
    entry = RESERVE_ADDRESS_TO_SYMBOL.get(address.lower())
    if entry is not None:
        return entry
    return address, 18


class LiquidationHistoryFetcher:
    def __init__(self, etherscan_api_key: str,
                 pool_address: str = AAVE_V3_ETHEREUM_POOL,
                 chain_id: int = ETH_MAINNET_CHAIN_ID,
                 session: requests.Session | None = None):
        self.etherscan_api_key = etherscan_api_key
        self.pool_address = pool_address
        self.chain_id = chain_id
        self.session = session or requests.Session()

    def fetch_liquidation_history(self, from_block: int, to_block: int, conn,
                                   block_chunk_size: int = 50_000) -> int:
        """Input: block range. Output: rows upserted into liquidation_events
        (Section 5.3), deduped by tx_hash (the table's UNIQUE constraint
        does the actual deduping -- db.insert_liquidation_event uses INSERT
        OR IGNORE so re-running the same range twice is safe).

        Chunked by block_chunk_size to stay under Etherscan's per-call
        result cap (1000 log entries), per the doc's instruction to chunk
        "to stay under provider result caps."
        """
        total_inserted = 0
        for chunk_start in range(from_block, to_block + 1, block_chunk_size):
            chunk_end = min(chunk_start + block_chunk_size - 1, to_block)
            logs = self._get_logs(chunk_start, chunk_end)
            for log in logs:
                event = self._parse_log(log)
                if db.insert_liquidation_event(conn, **event):
                    total_inserted += 1
            logger.info("fetch_liquidation_history: blocks %d-%d -> %d log(s)",
                        chunk_start, chunk_end, len(logs))
        return total_inserted

    def _get_logs(self, from_block: int, to_block: int) -> list[dict]:
        params = {
            "chainid": self.chain_id,
            "module": "logs",
            "action": "getLogs",
            "address": self.pool_address,
            "topic0": LIQUIDATION_CALL_TOPIC0,
            "fromBlock": from_block,
            "toBlock": to_block,
            "apikey": self.etherscan_api_key,
        }
        resp = self.session.get(ETHERSCAN_V2_API_BASE, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        # Etherscan returns status "0" both for genuine errors and for the
        # (non-error) "no records found" case -- distinguish by message.
        if payload.get("status") == "0" and payload.get("message") != "No records found":
            raise RuntimeError(f"Etherscan getLogs error: {payload.get('result')}")
        return payload.get("result", []) or []

    @staticmethod
    def _parse_log(log: dict) -> dict:
        """Etherscan getLogs response shape (per log entry):
        {"address": "0x...", "topics": ["0x<topic0>", "0x<collateralAsset>",
         "0x<debtAsset>", "0x<user>"], "data": "0x<4 x 32-byte words>",
         "blockNumber": "0x...", "timeStamp": "0x...",
         "transactionHash": "0x...", ...}
        """
        topics = log["topics"]
        collateral_address = _decode_address_from_word(topics[1][2:])
        debt_address = _decode_address_from_word(topics[2][2:])
        user_address = _decode_address_from_word(topics[3][2:])

        data_hex = log["data"][2:]  # strip "0x"
        words = [data_hex[i:i + 64] for i in range(0, len(data_hex), 64)]
        debt_to_cover_raw = int(words[0], 16)
        liquidated_collateral_raw = int(words[1], 16)
        liquidator_address = _decode_address_from_word(words[2])
        # receive_a_token = bool(int(words[3], 16))  # not stored -- not in
        # the liquidation_events schema (Section 5.3) and not consumed by
        # any downstream query/formula in the doc.

        collateral_symbol, collateral_decimals = _resolve_asset(collateral_address)
        debt_symbol, debt_decimals = _resolve_asset(debt_address)

        timestamp_unix = int(log["timeStamp"], 16)

        return {
            "tx_hash": log["transactionHash"],
            "liquidated_user": user_address,
            "liquidator": liquidator_address,
            "collateral_asset": collateral_symbol,
            "collateral_amount": liquidated_collateral_raw / (10 ** collateral_decimals),
            "debt_asset": debt_symbol,
            "debt_amount": debt_to_cover_raw / (10 ** debt_decimals),
            # Not available from the event itself -- the doc's schema has a
            # column for it (Section 5.3) but LiquidationCall doesn't emit a
            # USD price. Left NULL here; backfilling this against historical
            # price data (join on `timestamp`) is exactly the join step the
            # ML training-data step needs anyway, so it's deliberately not
            # duplicated here.
            "collateral_price_at_liquidation": None,
            "timestamp": timestamp_unix,
        }


if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)
    fetcher = LiquidationHistoryFetcher(etherscan_api_key=os.environ["ETHERSCAN_API_KEY"])
    conn = db.get_connection("cascade.db")
    db.init_db(conn)
    # Example: a small, recent block range -- widen once this is verified
    # against the real API.
    latest_block_guess = 21_000_000
    n = fetcher.fetch_liquidation_history(latest_block_guess - 10_000, latest_block_guess, conn)
    print(f"Inserted {n} liquidation events")
