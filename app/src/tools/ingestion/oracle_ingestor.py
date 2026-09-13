#!/usr/bin/env python3
"""
oracle_ingestor.py — Data Ingestion Pipeline for CASCADE Oracle Agent.

Handles network requests, API retries, and raw market data fetching
for live (KuCoin/CoinGecko) and mock data sources.
"""

import asyncio
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional, Dict, Any, List

import httpx
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))
import constants

load_dotenv()

COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY")
MOCK_BASE = os.getenv("MOCK_API_BASE", "http://localhost:8086")
MOCK_KUCOIN_BASE = f"{MOCK_BASE}/api/v1"
MOCK_COINGECKO_BASE = f"{MOCK_BASE}/api/v3"

logger = logging.getLogger("oracle_ingestor")


class OracleIngestor:
    """
    Dedicated Market Ingestion Pipeline.
    Encapsulates raw data fetching and API communication.
    """
    def __init__(self, mode: str = "mock"):
        self.mode = mode
        self.client: Optional[httpx.AsyncClient] = None
        self.last_kline_fetch_ts: float = 0.0

    async def open(self):
        if not self.client or self.client.is_closed:
            self.client = httpx.AsyncClient()

    async def close(self):
        if self.client and not self.client.is_closed:
            await self.client.aclose()
            self.client = None

    async def _get_with_retry(self, url: str, params=None, headers=None, tries: int = 3) -> Optional[Dict[str, Any]]:
        if not self.client or self.client.is_closed:
            await self.open()
        
        assert self.client is not None
        for attempt in range(tries):
            try:
                resp = await self.client.get(url, params=params, headers=headers, timeout=10)
                if resp.status_code == 429:
                    wait = int(resp.headers.get("Retry-After", 5))
                    logger.warning(f"429 on {url}, waiting {wait}s")
                    await asyncio.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                logger.error(f"[{url}] attempt {attempt + 1} failed: {e}")
                await asyncio.sleep(2 ** attempt)
        return None

    # -----------------------------------------------------------------------
    # Live API Fetchers
    # -----------------------------------------------------------------------

    async def fetch_klines_live(self) -> List[Dict[str, Any]]:
        end_at = int(time.time())
        start_at = end_at - (constants.KLINE_WINDOW + 3) * 300
        data = await self._get_with_retry(
            f"{constants.KUCOIN_BASE}/api/v1/market/candles",
            params={"symbol": constants.SYMBOL, "type": "5min", "startAt": start_at, "endAt": end_at},
        )
        if not data or data.get("code") != "200000" or not data.get("data"):
            logger.error(f"klines fetch failed: {data}")
            return []
        rows = [
            {
                "timestamp": int(c[0]),
                "open": float(c[1]),
                "close": float(c[2]),
                "high": float(c[3]),
                "low": float(c[4]),
                "volume": float(c[5]),
            }
            for c in data["data"]
        ]
        rows.sort(key=lambda r: r["timestamp"])
        return rows[-constants.KLINE_WINDOW:]

    async def fetch_trades_live(self) -> List[Dict[str, Any]]:
        data = await self._get_with_retry(
            f"{constants.KUCOIN_BASE}/api/v1/market/histories",
            params={"symbol": constants.SYMBOL},
        )
        if not data or data.get("code") != "200000":
            logger.error(f"trades fetch failed: {data}")
            return []
        trades = data.get("data") or []
        return [
            {"price": float(t["price"]), "size": float(t["size"]), "side": t["side"]}
            for t in trades
        ]

    async def fetch_coingecko_price_live(self) -> Optional[float]:
        headers = {"x-cg-demo-api-key": COINGECKO_API_KEY} if COINGECKO_API_KEY else None
        data = await self._get_with_retry(
            f"{constants.COINGECKO_BASE}/simple/price",
            params={"ids": constants.COINGECKO_ID, "vs_currencies": "usd"},
            headers=headers,
        )
        if not data or constants.COINGECKO_ID not in data:
            return None
        return float(data[constants.COINGECKO_ID]["usd"])

    # -----------------------------------------------------------------------
    # Main Data Fetch Pipeline Entrypoint
    # -----------------------------------------------------------------------

    async def fetch_tick_data(self, mode: Optional[str] = None, current_klines: Optional[List[Dict]] = None, current_trades: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """
        Fetch latest market snapshot for tick processing.
        Returns a dict containing price, ground_truth_mode, klines, and trades.
        """
        active_mode = mode or self.mode
        now = time.time()
        
        result_klines = current_klines or []
        result_trades = current_trades or []
        kucoin_price = None
        ground_truth_mode = None

        if active_mode == "live":
            if now - self.last_kline_fetch_ts >= constants.KLINE_REFRESH_SECONDS or not result_klines:
                fresh_klines = await self.fetch_klines_live()
                if fresh_klines:
                    result_klines = fresh_klines
                    self.last_kline_fetch_ts = now
            
            fresh_trades = await self.fetch_trades_live()
            if fresh_trades:
                result_trades = (result_trades + fresh_trades)[-constants.TRADE_WINDOW:]

        elif active_mode == "mock":
            url = f"{MOCK_BASE}/api/v1/market/tick"
            data = await self._get_with_retry(url, tries=1)
            if data:
                kucoin_price = data.get("kucoin_price")
                ground_truth_mode = data.get("mode")
                
                # Parse klines
                kline_resp = data.get("klines", {})
                if kline_resp.get("code") == "200000" and kline_resp.get("data"):
                    result_klines = [
                        {
                            "timestamp": int(c[0]),
                            "open": float(c[1]),
                            "close": float(c[2]),
                            "high": float(c[3]),
                            "low": float(c[4]),
                            "volume": float(c[5]),
                        }
                        for c in kline_resp["data"]
                    ]

                # Parse trades
                trade_resp = data.get("trades", {})
                if trade_resp.get("code") == "200000" and trade_resp.get("data"):
                    fresh_trades = [
                        {"price": float(t["price"]), "size": float(t["size"]), "side": t["side"]}
                        for t in trade_resp["data"]
                    ]
                    if fresh_trades:
                        result_trades = (result_trades + fresh_trades)[-constants.TRADE_WINDOW:]
            else:
                # Standalone internal synthetic fallback when mock port 8086 server is not running
                if not hasattr(self, "_fallback_price"):
                    self._fallback_price = float(constants.DEFAULT_PRICE_FALLBACK)
                    self._fallback_tick = 0
                import random
                self._fallback_tick += 1
                drift = random.uniform(-0.0015, +0.0015)
                self._fallback_price = round(max(10.0, self._fallback_price * (1.0 + drift)), 2)
                kucoin_price = self._fallback_price
                ground_truth_mode = "flat" if abs(drift) < 0.001 else ("panic" if drift < -0.001 else "recovery")
                
                ts_now = int(time.time())
                fresh_trade = {"price": float(self._fallback_price), "size": round(random.uniform(1.0, 50.0), 4), "side": "buy" if drift >= 0 else "sell"}
                result_trades = (result_trades + [fresh_trade])[-constants.TRADE_WINDOW:]
                
                candle = {
                    "timestamp": ts_now,
                    "open": float(self._fallback_price),
                    "close": float(self._fallback_price),
                    "high": float(self._fallback_price * 1.0005),
                    "low": float(self._fallback_price * 0.9995),
                    "volume": round(random.uniform(500.0, 5000.0), 2),
                }
                result_klines = (result_klines + [candle])[-constants.KLINE_WINDOW:]

        if result_trades:
            kucoin_price = result_trades[-1]["price"]
        elif result_klines and kucoin_price is None:
            kucoin_price = result_klines[-1]["close"]
        elif kucoin_price is None:
            kucoin_price = float(constants.DEFAULT_PRICE_FALLBACK)


        return {
            "kucoin_price": kucoin_price,
            "ground_truth_mode": ground_truth_mode,
            "klines": result_klines,
            "trades": result_trades,
        }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="CASCADE Ingestion Pipeline Test")
    parser.add_argument("--mode", choices=["live", "mock"], default="mock")
    args = parser.parse_args()

    async def _test_run():
        ingestor = OracleIngestor(mode=args.mode)
        await ingestor.open()
        try:
            logger.info(f"Running Ingestion Pipeline test (mode={args.mode})...")
            payload = await ingestor.fetch_tick_data()
            logger.info(f"Ingested Payload: Price=${payload['kucoin_price']}, Mode={payload['ground_truth_mode']}, Klines={len(payload['klines'])}, Trades={len(payload['trades'])}")
        finally:
            await ingestor.close()

    asyncio.run(_test_run())


if __name__ == "__main__":
    main()
