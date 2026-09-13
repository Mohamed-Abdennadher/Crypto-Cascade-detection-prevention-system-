#!/usr/bin/env python3
"""
historical_market_api.py - Replay real historical crash data through the
SAME endpoint contract as mock_market_api.py, so the Oracle/Undertaker
agents can be pointed at it with zero code changes.

Where mock_market_api.py generates prices with StochasticMarket (random
regime-switching walk), this script replays real OHLCV rows pulled by
crash_data_fetcher.py (e.g. oct2025_flash_crash_binance_1m.csv) — one row
per tick, in order, with the same LAG/WARMUP cursor mechanic, the same
kline/trade JSON shapes, and the same /api/v1/market/tick response
envelope.

Ticks are 1 real exchange minute (matching the CSV granularity). "mode" is
NOT ground truth from the exchange - it's a heuristic label (flat /
normal_volatility / panic / cascade) derived from the tick's realized
return, using thresholds modeled on mock_market_api's own regime
parameters, so your agent still gets a comparable signal to score against.
Trades are still synthesized around the real price/volume for that minute
(free OHLCV APIs don't give you trade-level history for events this far
back) - same synthesis logic as the original mock.

The full CSV is served in order, start to finish, with no onset-detection
or lead-in trimming - whatever rows are in the file are what gets replayed.
If you want the feed to start closer to a crash, trim the CSV itself
upstream (e.g. via crash_data_fetcher.py) rather than relying on this API
to find and cut to the onset.

Usage:
    HIST_CSV_PATH=oct2025_flash_crash_binance_1m.csv python historical_market_api.py

Env vars:
    HIST_CSV_PATH   Path to a CSV from crash_data_fetcher.py (required)
    HIST_LOOP       "true"/"false" - loop back to the start when the CSV is
                     exhausted instead of holding the last price (default: true)
    HIST_PORT       Port to serve on (default: 8086, same as the mock)
"""

import logging
import os
import random
import time
from collections import deque
from typing import List, Optional, Tuple

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger("historical_market_api")
logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Config - LAG matches mock_market_api.py's constant. WARMUP defaults to just
# 3 ticks here (vs. the mock's 120) so the agent gets into the real data fast
# instead of polling through ~2 hours of calm lead-in before anything happens.
# ---------------------------------------------------------------------------

LAG = int(os.environ.get("HIST_LAG", "5"))
WARMUP = int(os.environ.get("HIST_WARMUP", "3"))

CSV_PATH = os.environ.get("HIST_CSV_PATH")
LOOP = os.environ.get("HIST_LOOP", "true").lower() != "false"
PORT = int(os.environ.get("HIST_PORT", "8086"))

if not CSV_PATH or not os.path.exists(CSV_PATH):
    raise SystemExit(
        f"HIST_CSV_PATH not set or file not found: {CSV_PATH!r}\n"
        f"Point it at a CSV produced by crash_data_fetcher.py, e.g.:\n"
        f"  HIST_CSV_PATH=oct2025_flash_crash_binance_1m.csv python historical_market_api.py"
    )

# ------------------- Historical Market Replayer -------------------


class HistoricalMarket:
    """
    Same public interface as StochasticMarket (history deque, total_steps,
    step(), get_klines_at, get_trades_at, get_prices_at, get_mode_at, plus
    the legacy get_klines/get_trades/get_latest_price), but every step()
    advances through a preloaded real OHLCV series instead of sampling a
    random walk.
    """

    def __init__(self, csv_path: str, seed: int = 42, loop: bool = True):
        self.rng = random.Random(seed)
        self.loop = loop

        df = pd.read_csv(csv_path, parse_dates=["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        if not {"timestamp", "open", "high", "low", "close", "volume"} <= set(df.columns):
            raise ValueError(
                f"{csv_path} doesn't look like a crash_data_fetcher.py OHLCV CSV "
                f"(need timestamp/open/high/low/close/volume columns, got {list(df.columns)})"
            )
        all_rows = df.to_dict("records")
        if len(all_rows) == 0:
            raise ValueError(f"{csv_path} has no rows")

        logger.info(f"Loaded {len(all_rows)} historical ticks from {csv_path}")

        # Full series, served start to finish, in order. No onset-detection
        # or lead-in trimming here - whatever rows are in the CSV are what
        # gets replayed. Trim upstream if you want a different starting point.
        self._rows = all_rows

        self._n = len(self._rows)

        self.price = float(self._rows[0]["open"])
        self.history = deque(maxlen=max(200, self._n))  # keep the full series in memory
        self.total_steps = 0
        self._row_cursor = 0  # index into self._rows, wraps if looping
        self.case_type = "historical"
        self.current_time = int(time.time())

    # --------------------- regime heuristic ---------------------

    @staticmethod
    def _classify(ret: float) -> str:
        """
        Heuristic-only regime label from a single tick's return, thresholds
        modeled on mock_market_api's own drift_per_tick ranges. Not ground
        truth - just a comparable signal for scoring your agent's calls.
        """
        if ret <= -0.025:
            return "cascade"
        if ret <= -0.008:
            return "panic"
        if abs(ret) < 0.0005:
            return "flat"
        return "normal_volatility"

    # --------------------- stepping through real data ---------------------

    def step(self) -> Tuple[float, float]:
        if self._row_cursor >= self._n:
            if self.loop:
                logger.info("Historical CSV exhausted - looping back to start")
                self._row_cursor = 0
            else:
                # Hold the last known price/volume flat rather than crash the server
                last = self.history[-1] if self.history else {"price": self.price, "volume": 0.0}
                self.current_time += 60
                self.history.append(
                    {
                        "timestamp": self.current_time,
                        "price": last["price"],
                        "volume": 0.0,
                        "mode": "flat",
                    }
                )
                self.total_steps += 1
                return last["price"], 0.0

        row = self._rows[self._row_cursor]
        prev_price = self.price
        self.price = float(row["close"])
        ret = (self.price - prev_price) / prev_price if prev_price else 0.0
        mode = self._classify(ret)
        volume = float(row["volume"])

        # Use the real timestamp from the CSV if present, else synthesize
        ts = row["timestamp"]
        ts_epoch = int(pd.Timestamp(ts).timestamp()) if pd.notna(ts) else self.current_time + 60
        self.current_time = ts_epoch

        self.history.append(
            {"timestamp": ts_epoch, "price": self.price, "volume": volume, "mode": mode}
        )

        self.total_steps += 1
        self._row_cursor += 1
        self.case_type = mode
        return self.price, volume

    # --------------------- cursor-aware accessors (unchanged logic) ---------------------

    def _history_slice(self, agent_tick: int) -> list:
        left_offset = max(0, self.total_steps - len(self.history))
        view_end = agent_tick - left_offset + 1
        if view_end <= 0:
            return []
        return list(self.history)[:view_end]

    def get_klines_at(self, agent_tick: int, limit: int = 24, candle_minutes: int = 5) -> List[dict]:
        hist = self._history_slice(agent_tick)
        if len(hist) < candle_minutes:
            return []
        total_ticks = candle_minutes * limit
        start_idx = max(0, len(hist) - total_ticks)
        selected = hist[start_idx:]
        candles = []
        for i in range(0, len(selected), candle_minutes):
            bucket = selected[i : i + candle_minutes]
            if len(bucket) < candle_minutes:
                break
            open_price = bucket[0]["price"]
            close_price = bucket[-1]["price"]
            high = max(t["price"] for t in bucket)
            low = min(t["price"] for t in bucket)
            volume = sum(t["volume"] for t in bucket)
            ts = bucket[0]["timestamp"]
            candles.append(
                {
                    "timestamp": ts,
                    "open": open_price,
                    "close": close_price,
                    "high": high,
                    "low": low,
                    "volume": volume,
                    "amount": volume * close_price,
                }
            )
        if len(candles) > limit:
            candles = candles[-limit:]
        return candles

    def get_trades_at(self, agent_tick: int, limit: int = 100) -> List[dict]:
        """Synthesize plausible trades around the real price/volume for recent ticks."""
        hist = self._history_slice(agent_tick)
        if not hist:
            return []
        recent = hist[-min(10, len(hist)) :]
        trades = []
        for tick in recent:
            price = tick["price"]
            for _ in range(self.rng.randint(1, 3)):
                trades.append(
                    {
                        "price": price * (1 + self.rng.uniform(-0.001, 0.001)),
                        "size": self.rng.uniform(0.01, 1.0),
                        "side": "buy" if self.rng.random() < 0.5 else "sell",
                        "time": tick["timestamp"] + self.rng.randint(1, 59),
                        "sequence": len(trades),
                    }
                )
        if len(trades) > limit:
            trades = trades[-limit:]
        return trades

    def get_prices_at(self, agent_tick: int) -> float:
        hist = self._history_slice(agent_tick)
        return hist[-1]["price"] if hist else 0.0

    def get_mode_at(self, agent_tick: int) -> Optional[str]:
        hist = self._history_slice(agent_tick)
        return hist[-1].get("mode") if hist else None

    # --------------------- legacy accessors (unchanged logic) ---------------------

    def get_latest_price(self) -> float:
        return self.price

    def get_klines(self, limit: int = 24, candle_minutes: int = 5) -> List[dict]:
        return self.get_klines_at(self.total_steps - 1, limit=limit, candle_minutes=candle_minutes)

    def get_trades(self, limit: int = 100) -> List[dict]:
        return self.get_trades_at(self.total_steps - 1, limit=limit)


# ------------------- FastAPI App (same routes/shapes as the mock) -------------------

app = FastAPI(title="Historical Replay Market API", description="Real-crash replay feed for CASCADE")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

market = HistoricalMarket(CSV_PATH, seed=42, loop=LOOP)
_serve_cursor: int = 0


@app.on_event("startup")
async def _startup():
    """Pre-generate WARMUP + LAG ticks, same cursor mechanic as the mock."""
    global _serve_cursor
    total_init = WARMUP + LAG
    for _ in range(total_init):
        market.step()
    _serve_cursor = WARMUP
    logger.info(
        f"Pre-loaded {total_init} ticks (warmup={WARMUP}, lag={LAG}) from {CSV_PATH}. "
        f"total_steps={market.total_steps}, serve_cursor={_serve_cursor}, loop={LOOP}"
    )


def _format_klines(candles: List[dict]) -> list:
    return [
        [
            int(c["timestamp"]),
            str(round(c["open"], 2)),
            str(round(c["close"], 2)),
            str(round(c["high"], 2)),
            str(round(c["low"], 2)),
            str(round(c["volume"], 4)),
            str(round(c["amount"], 2)),
        ]
        for c in candles
    ]


def _format_trades(trades: List[dict]) -> list:
    return [
        {
            "price": str(round(t["price"], 2)),
            "size": str(round(t["size"], 4)),
            "side": t["side"],
            "time": t["time"],
            "sequence": i,
        }
        for i, t in enumerate(trades)
    ]


@app.get("/api/v1/market/tick")
async def get_next_tick():
    global _serve_cursor

    klines = market.get_klines_at(_serve_cursor, limit=24, candle_minutes=5)
    trades = market.get_trades_at(_serve_cursor, limit=100)
    price = market.get_prices_at(_serve_cursor)
    mode = market.get_mode_at(_serve_cursor)

    result = {
        "tick_index": _serve_cursor,
        "lag": market.total_steps - _serve_cursor,
        "mode": mode,
        "klines": {"code": "200000", "data": _format_klines(klines)},
        "trades": {"code": "200000", "data": _format_trades(trades)},
        "coingecko": {"bitcoin": {"usd": round(price, 2)}},
        "kucoin_price": round(price, 2),
    }

    market.step()
    _serve_cursor += 1
    return result


@app.get("/api/v1/market/all_ticks")
async def get_all_ticks():
    hist = list(market.history)
    return {
        "total_steps": market.total_steps,
        "serve_cursor": _serve_cursor,
        "lag": market.total_steps - _serve_cursor,
        "buffer_size": len(hist),
        "ticks": [
            {"timestamp": h["timestamp"], "price": round(h["price"], 2), "volume": round(h["volume"], 4)}
            for h in hist
        ],
    }


@app.get("/api/v1/market/candles")
async def get_candles(
    symbol: str = Query("BTC-USDT"),
    type: str = Query("5min"),
    startAt: Optional[int] = Query(None),
    endAt: Optional[int] = Query(None),
):
    if type != "5min":
        raise HTTPException(status_code=400, detail="Only 5min interval supported")
    market.step()
    candles = market.get_klines(limit=24)
    return {"code": "200000", "data": _format_klines(candles)}


@app.get("/api/v1/market/histories")
async def get_trade_history(symbol: str = Query("BTC-USDT")):
    market.step()
    trades = market.get_trades(limit=100)
    return {"code": "200000", "data": _format_trades(trades)}


@app.get("/api/v3/simple/price")
async def get_price(ids: str = Query("bitcoin"), vs_currencies: str = Query("usd")):
    market.step()
    return {ids: {vs_currencies: round(market.get_latest_price(), 2)}}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "source_csv": CSV_PATH,
        "total_steps": market.total_steps,
        "serve_cursor": _serve_cursor,
        "row_cursor": market._row_cursor,
        "rows_in_csv": market._n,
    }


def main():
    uvicorn.run(app, host="localhost", port=PORT, log_level="info")


if __name__ == "__main__":
    main()