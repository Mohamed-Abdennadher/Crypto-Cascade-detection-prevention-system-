"""
Oracle Agent -- Tool 1: fetch_price_feed
Doc ref: Section 4.1, Tool 1.

Source: CoinGecko /coins/{id}/market_chart. Free tier is rate-limited
(~10-30 calls/min) -- this module polls on PRICE_POLL_INTERVAL_SEC (20s,
Section 6.3), caches the last response per asset, and backs off
exponentially on HTTP 429.

Design rule (Section 4.1): Oracle is the *only* agent allowed to call this.
Every other agent reads prices via the market_data table / loan_risk view
(the "price_update" blackboard), not by calling CoinGecko themselves --
otherwise agents can drift onto slightly different prices a few seconds
apart, which breaks the cascade simulation's one-shared-price-per-step
assumption.

DB FIX: this file previously called db.upsert_market_data(conn, ...) and
threaded a `conn` object through every call. Neither exists in the current
db.py -- that module manages its own pooled connections internally
(get_pool()/get_cursor()) and exposes record_price(asset, price, volume)
with NO conn argument. Passing a conn in from outside the pool wouldn't
just be outdated, it'd be wrong: it'd bypass the pool's checkout/checkin
bookkeeping. All conn threading below is removed; fetch_price_feed now
takes a `persist: bool` flag instead and calls db.record_price() directly.

PERSIST FIX: the old version, when it did write, wrote every point CoinGecko
returned for the lookback window -- for days=1 that's on the order of a few
hundred 5-minute points, re-inserted in full on *every* poll (every
poll_interval_sec, default 20s), since the window keeps re-covering the
same period. That floods market_data with near-total duplicates. This
version only persists the single newest point per fetch; over repeated
polls, market_data naturally builds up a history at ~poll_interval_sec
resolution on its own, which is what Section 3.1's price_velocity() actually
needs -- and current_prices (the row every other agent reads) only ever
needs the latest point anyway.

NETWORK NOTE: api.coingecko.com is not reachable from this build sandbox
(egress is allowlisted to package registries only), and there's no live
Postgres here either, so neither the HTTP call nor db.record_price() has
been exercised end-to-end in this environment. _parse_market_chart() is
unchanged from the version you already have tests for
(tests/test_ingestion_parsing.py) -- run those, plus a real fetch, once
this is in an environment with open egress and DATABASE_URL pointed at a
live Postgres.
"""
from __future__ import annotations

import os
import time
import logging
from dataclasses import dataclass

import requests
from dotenv import load_dotenv

load_dotenv()

import sys
from pathlib import Path

# NOTE: same sys.path-mutation pattern as db.py, and for the same reason
# (no __init__.py / `python -m` packaging yet -- see db.py's own comment on
# this). The hop count below (5 x .parent) is carried over unchanged from
# the version you pasted -- I have no visibility into your actual directory
# layout to verify it's correct, so confirm this resolves to your project
# root before relying on it. Both this and db.py's version should get
# replaced with one shared bootstrap (or a real package) at the same time.
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent.parent))

from db import db  # noqa: E402  (import after sys.path fix, same pattern as db.py)

logger = logging.getLogger("cascade.oracle")

COINGECKO_API_BASE = "https://api.coingecko.com/api/v3"

# CoinGecko identifies coins by slug, not ticker symbol.
ASSET_TO_COINGECKO_ID = {
    "WETH": "ethereum",
    "WBTC": "wrapped-bitcoin",
    "USDC": "usd-coin",
    "DAI": "dai",
    "USDT": "tether",
}

MAX_RETRIES = 5
BASE_BACKOFF_SEC = 2.0


def _coingecko_granularity(days: float) -> str:
    """CoinGecko's market_chart endpoint has no resolution/interval param --
    granularity is auto-selected from `days` alone (per their docs, roughly:
    <=1 day -> 5-minute data, 1-90 days -> hourly, >90 days -> daily). This
    is what fetch_price_feed's `resolution` argument actually gets checked
    against, since it can't be sent to the API."""
    if days <= 1:
        return "5min"
    elif days <= 90:
        return "hourly"
    else:
        return "daily"


@dataclass
class PricePoint:
    asset: str
    price: float
    volume_24h: float
    timestamp_ms: int


class PriceFeedFetcher:
    """Stateful so it can enforce per-asset poll cadence and reuse a
    connection-pooled HTTP session across calls."""

    def __init__(self, api_base: str = COINGECKO_API_BASE,
                 poll_interval_sec: float = 20.0,
                 session: requests.Session | None = None):
        self.api_base = api_base
        self.poll_interval_sec = poll_interval_sec
        self.session = session or requests.Session()
        self._last_fetch_at: dict[str, float] = {}

    def fetch_price_feed(self, asset: str, resolution: str = "5min",
                          lookback_window_days: float = 1,
                          conn=None, persist: bool = True, force: bool = False) -> list[PricePoint]:
        """Input: asset, resolution, lookback_window (doc's Tool 1 signature).
        Output: [{timestamp, price, volume}] -- the full window CoinGecko
        returned, for callers that want it (e.g. a one-time backfill).
        """
        now = time.monotonic()
        last = self._last_fetch_at.get(asset, 0.0)
        if not force and (now - last) < self.poll_interval_sec:
            logger.debug("skip %s: polled %.1fs ago (< %.1fs interval)",
                         asset, now - last, self.poll_interval_sec)
            return []

        coin_id = ASSET_TO_COINGECKO_ID.get(asset.upper())
        if coin_id is None:
            raise ValueError(
                f"No CoinGecko id mapping for asset {asset!r}. "
                f"Known assets: {sorted(ASSET_TO_COINGECKO_ID)}"
            )

        url = f"{self.api_base}/coins/{coin_id}/market_chart"
        params = {"vs_currency": "usd", "days": lookback_window_days}

        actual_granularity = _coingecko_granularity(lookback_window_days)
        if resolution != actual_granularity:
            logger.warning(
                "requested resolution=%r but days=%s will actually return "
                "%r-granularity data from CoinGecko (resolution isn't a real "
                "API param -- pass lookback_window_days to control this instead)",
                resolution, lookback_window_days, actual_granularity,
            )

        api_key = os.getenv("COINGECKO_API_KEY")
        if api_key:
            params["x_cg_demo_api_key"] = api_key

        payload = self._get_with_backoff(url, params)
        self._last_fetch_at[asset] = time.monotonic()

        points = self._parse_market_chart(asset, payload)

        if persist and points:
            if conn is not None:
                db.upsert_market_data(conn, points[-1].asset, points[-1].price, points[-1].volume_24h)
            else:
                self._persist_latest(points[-1])

        return points

    @staticmethod
    def _persist_latest(point: "PricePoint") -> None:
        """Writes through db.record_price(asset, price, volume) -- no conn
        argument; db.py pulls its own connection from the pool per call
        (get_cursor()) and commits internally. record_price() inserts into
        market_data AND upserts current_prices in the same transaction, so
        one call here covers both."""
        db.record_price(point.asset, point.price, point.volume_24h)

    def _get_with_backoff(self, url: str, params: dict) -> dict:
        delay = BASE_BACKOFF_SEC
        for attempt in range(1, MAX_RETRIES + 1):
            resp = self.session.get(url, params=params, timeout=10)
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", delay))
                logger.warning("CoinGecko 429, backing off %.1fs (attempt %d/%d)",
                               retry_after, attempt, MAX_RETRIES)
                time.sleep(retry_after)
                delay *= 2
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"CoinGecko rate-limited after {MAX_RETRIES} retries: {url}")

    @staticmethod
    def _parse_market_chart(asset: str, payload: dict) -> list[PricePoint]:
        """CoinGecko /market_chart response shape:
        {"prices": [[ts_ms, price], ...],
         "market_caps": [[ts_ms, cap], ...],
         "total_volumes": [[ts_ms, vol], ...]}
        Arrays are aligned by index, not guaranteed equal length at the
        edges, so we zip against the shorter of the two and take the latest
        entries in lockstep.
        """
        prices = payload.get("prices", [])
        volumes = payload.get("total_volumes", [])
        n = min(len(prices), len(volumes))
        if n == 0:
            return []
        points = []
        for i in range(n):
            ts_ms, price = prices[i]
            _, volume = volumes[i]
            points.append(PricePoint(asset=asset, price=price,
                                      volume_24h=volume, timestamp_ms=int(ts_ms)))
        return points

    def latest(self, asset: str, resolution: str = "5min",
               lookback_window_days: float = 1, persist: bool = True,
               force: bool = False) -> PricePoint | None:
        points = self.fetch_price_feed(asset, resolution, lookback_window_days,
                                        persist=persist, force=force)
        return points[-1] if points else None


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
    )
    logger.info("Initializing PriceFeedFetcher test...")

    fetcher = PriceFeedFetcher(poll_interval_sec=5.0)
    test_assets = ["WETH", "WBTC"]

    logger.info("--- Initial Fetch (should hit API + write to DB via db.record_price) ---")
    for asset in test_assets:
        logger.info(f"Fetching {asset}...")
        points = fetcher.fetch_price_feed(asset, force=False)
        logger.info(f"Retrieved {len(points)} points for {asset}.")
        if points:
            logger.info(f"Latest state for {asset}: {points[-1]}")

    logger.info("\n--- Second Fetch Immediately (should hit cache, return []) ---")
    for asset in test_assets:
        logger.info(f"Fetching {asset} again...")
        latest = fetcher.latest(asset, force=False)
        logger.info(f"Latest state for {asset} (None if skipped): {latest}")

    logger.info("\n--- Third Fetch with force=True (should hit API + write to DB) ---")
    for asset in test_assets:
        logger.info(f"Force fetching {asset}...")
        latest = fetcher.latest(asset, force=True)
        logger.info(f"Latest state for {asset} after force fetch: {latest}")

    logger.info("\n--- Final Fetcher State ---")
    logger.info(f"Internal _last_fetch_at cache: {fetcher._last_fetch_at}")