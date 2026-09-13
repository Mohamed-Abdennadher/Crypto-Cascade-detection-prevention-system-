# CASCADE -- Step 1 & 3: DB schema + ingestion tools

Implements, from the formulas reference doc (v2.2):
- **Section 5** -- `loans`, `market_data`, `liquidation_events` tables, plus
  `latest_prices` / `loan_risk` views (`schema.sql`, `db.py`)
- **Section 4.1 Tool 1** -- Oracle's `fetch_price_feed` (`ingestion/oracle.py`)
- **Section 4.2 Tool 1** -- Undertaker's `sync_loan_book` (`ingestion/undertaker.py`)
- **Section 4.3 Tool 5** -- Vulture's `fetch_gas_oracle` (`ingestion/vulture.py`)
- **Section 4.4 Tool 1** -- Whale Watcher's `fetch_market_depth` (`ingestion/whale_watcher.py`)

One schema addition beyond the doc: a `gas_oracle` table + `latest_gas` view,
since Section 4.3 references a "shared gas_oracle cache" that Section 5 never
defines columns for.

## Setup

```bash
pip install -r requirements.txt --break-system-packages   # just `requests`
python3 -m unittest discover -s tests -v                  # 13 tests, all mocked
```

`db.init_db()` reads `schema.sql` and is idempotent (`CREATE ... IF NOT
EXISTS` throughout) -- safe to call on every process start.

## Network reality check

This was built in a sandbox whose egress allowlist covers package registries
only (pypi, npm, github, etc.) -- **not** `api.coingecko.com`,
`api.etherscan.io`, `gateway.thegraph.com`, or `api.v3.aave.com`. So:

- Every ingestion module's parsing logic is exercised in
  `tests/test_ingestion_parsing.py` against a fixture payload shaped like
  each API's documented response -- but none of them have been run against
  the live endpoint from here.
- Run each module's `if __name__ == "__main__"` block yourself once you're
  somewhere with open egress, and diff the real response against the
  fixtures in the tests. That's the fastest way to catch a stale field name.

## The one open risk: AaveKit's exact schema

`ingestion/undertaker.py`'s `USER_POSITIONS_QUERY` is a best-effort guess at
AaveKit v3's "all positions" query shape, patterned off examples in Aave's
own docs (nested `reserve.underlyingToken.symbol`, `{field}.value`
DecimalValue wrappers) -- **not confirmed** against the live schema, since
`api.v3.aave.com` wasn't reachable to introspect from here. Before this talks
to prod:

1. Run `LoanBookSyncer().introspect_schema()` against the live endpoint (or
   open `api.v3.aave.com/graphql` in a browser -- Aave's docs say it doubles
   as a playground) and look at the real `Query` type's fields.
2. Only `_extract_positions()` in that file needs to change if the shape is
   different -- pagination, retries, and the LT/bonus fallback logic around
   it don't care about the exact field names.

This was already flagged as an open risk in the doc's own Section 7
("verify it actually exposes historical liquidation events... its docs
emphasize current state and transaction building") -- worth resolving before
Undertaker's other ingestion tool (`fetch_liquidation_history`, needed for
Week 6 validation) gets built on the same assumption.

## Other things worth knowing before you build on this

- **Etherscan API version**: the doc's Section 7 URL
  (`api.etherscan.io/api`) is the V1 endpoint, deprecated since August 15,
  2025. `ingestion/vulture.py` targets the current V2 endpoint
  (`api.etherscan.io/v2/api`, requires a `chainid` param) -- same gastracker
  response shape, different base URL.
- **Uniswap subgraph endpoint**: per Uniswap's own docs, this is served
  through The Graph's decentralized-network gateway and needs a Subgraph
  Studio API key (`GRAPH_API_KEY` env var in the `__main__` block) -- not
  the old hosted-service URL the doc's Section 7 note already says was shut
  down in June 2024.
- **Uniswap depth is an approximation**, not exact DEX execution pricing --
  see the warning at the top of `ingestion/whale_watcher.py` for why, and
  what it'd take to make it precise.
- **CoinGecko** and the DB schema/queries are the two pieces here with the
  highest confidence -- standard, stable, well-documented shapes.

## What's next (per the earlier build-order discussion)

Step 4/5: seed `loans` with a dozen synthetic positions spanning safe /
warning / liquidatable health factors so `build_death_queue`,
`detect_clusters`, and the Vulture race sim can be exercised end-to-end
without waiting on `sync_loan_book`'s schema question above to resolve.
