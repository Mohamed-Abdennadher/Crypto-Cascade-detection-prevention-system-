"""
Whale Watcher Agent -- Tool 1: fetch_market_depth
Doc ref: Section 4.4, Tool 1.

Source decision (per the doc): liquidated Aave collateral actually clears
through DEX pools (Uniswap/Curve) or liquidator-routed aggregators, not a
centralized order book -- so the primary source here is on-chain Uniswap V3
liquidity via its official subgraph, converted into a synthetic bid ladder
that calculate_absorption_capacity (Tool 2, Section 3.3) can consume
unchanged.

Endpoint: per Uniswap's own developer docs (docs.uniswap.org/api/subgraph),
the v3-mainnet subgraph is served through The Graph's decentralized network
gateway, NOT the old api.thegraph.com hosted-service URL (shut down June 12,
2024 -- see the doc's Section 7 note). That requires a Subgraph Studio API
key:

    https://gateway.thegraph.com/api/<api-key>/subgraphs/id/A3Np3RQbaBA6oKJgiwDJeo5T3zrYfGHPWFYayMwtNDum

APPROXIMATION WARNING: converting Uniswap V3 concentrated liquidity into a
"USD available at each price level" bid ladder exactly requires the full
sqrtPriceX96 / tick-range math from the Uniswap V3 whitepaper (liquidity is
not uniformly spread across a tick's price range the way an order-book level
is). What's implemented below is a simplified approximation -- liquidity in
each tick bucket is treated as if it were fully available at that bucket's
price -- which is a coarser version of the same kind of simplifying
assumption the doc already flags for absorption_capacity/price_impact in
Section 3's provenance note. Fine for MVP cascade modeling; don't present the
resulting depth numbers as precise DEX execution prices.

NETWORK NOTE: gateway.thegraph.com is not reachable from this build sandbox
-- see the network note in ingestion/oracle.py. Parsing logic is covered by
a mocked test in tests/test_ingestion_parsing.py.
"""
from __future__ import annotations

import logging

import requests

logger = logging.getLogger("cascade.whale_watcher.depth")

UNISWAP_V3_MAINNET_SUBGRAPH_ID = "A3Np3RQbaBA6oKJgiwDJeo5T3zrYfGHPWFYayMwtNDum"
GRAPH_GATEWAY_BASE = "https://gateway.thegraph.com/api"

# Standard GraphQL query against the official Uniswap/v3-subgraph schema:
# pool-level current state + the nearest ticks on either side of the current
# price. `first`/`skip` on ticks would be used to page further out if a
# wider ladder is needed than TICK_FETCH_COUNT covers.
POOL_TICKS_QUERY = """
query PoolDepth($poolId: String!, $tickFetchCount: Int!) {
  pool(id: $poolId) {
    id
    token0 { symbol decimals }
    token1 { symbol decimals }
    tick
    sqrtPrice
    liquidity
    token0Price
    token1Price
  }
  ticks(
    where: { pool: $poolId }
    orderBy: tickIdx
    orderDirection: asc
    first: $tickFetchCount
  ) {
    tickIdx
    liquidityNet
    liquidityGross
    price0
    price1
  }
}
"""


class MarketDepthFetcher:
    def __init__(self, api_key: str, subgraph_id: str = UNISWAP_V3_MAINNET_SUBGRAPH_ID,
                 session: requests.Session | None = None):
        self.endpoint = f"{GRAPH_GATEWAY_BASE}/{api_key}/subgraphs/id/{subgraph_id}"
        self.session = session or requests.Session()

    def fetch_market_depth(self, pool_id: str, tick_fetch_count: int = 200) -> dict:
        """Input: pool address (lowercase, as used in the subgraph), venue is
        implicitly 'Uniswap V3 mainnet' for this fetcher.
        Output: {"bids": [{"price": float, "volume": float}, ...],
                 "asks": [...], "pool": {...}}
        `bids` is what calculate_absorption_capacity (Tool 2) consumes.
        """
        resp = self.session.post(
            self.endpoint,
            json={"query": POOL_TICKS_QUERY,
                  "variables": {"poolId": pool_id.lower(), "tickFetchCount": tick_fetch_count}},
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
        if "errors" in payload:
            raise RuntimeError(f"Uniswap subgraph query errors: {payload['errors']}")
        return self._build_bid_ladder(payload["data"])

    @staticmethod
    def _build_bid_ladder(data: dict) -> dict:
        pool = data["pool"]
        if pool is None:
            raise ValueError("Pool not found in subgraph -- check pool_id")

        current_price = float(pool["token0Price"])  # token0 per token1, per subgraph convention
        ticks = data.get("ticks", [])

        bids, asks = [], []
        for t in ticks:
            price0 = float(t["price0"])
            # liquidityNet is signed (position entering/exiting range); use
            # the absolute value as a rough depth-at-this-level proxy per the
            # approximation documented in this module's header.
            depth_token1 = abs(float(t["liquidityNet"])) / 1e18  # coarse unit normalization
            level = {"price": price0, "volume": depth_token1}
            if price0 <= current_price:
                bids.append(level)
            else:
                asks.append(level)

        bids.sort(key=lambda lvl: lvl["price"], reverse=True)  # best (highest) bid first
        asks.sort(key=lambda lvl: lvl["price"])

        return {"bids": bids, "asks": asks, "pool": pool, "current_price": current_price}


if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)
    api_key = os.environ["GRAPH_API_KEY"]
    fetcher = MarketDepthFetcher(api_key=api_key)
    # Example: WETH/USDC 0.3% pool
    weth_usdc_pool = "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d"
    print(fetcher.fetch_market_depth(weth_usdc_pool))
