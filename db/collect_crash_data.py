#!/usr/bin/env python3
"""
crash_data_fetcher.py

Fetches historical OHLCV price data around known Aave-related liquidation
cascade events, using free public APIs (no API key required for any of
these on their free tiers):

  - Binance klines        -> best resolution (down to 1m), deep history
  - CryptoCompare histo*  -> good minute/hourly data, but histominute only
                              retains a rolling ~7 days on the free tier, so
                              it won't reach back to Oct 2025 or Apr 2026
                              anymore by the time you run this. Use histohour
                              (interval != "1m") for older events.
  - CoinGecko market_chart/range -> deep history, but granularity is decided
                              automatically by the API based on the range
                              (roughly 5-min buckets under ~1 day, hourly for
                              a few days, daily beyond ~90 days) and the free
                              tier is rate-limited (~10-30 req/min) and, as of
                              2025, restricts some lookback windows on the
                              public (no-key) plan.

Usage:
    python crash_data_fetcher.py --list-events
    python crash_data_fetcher.py --event oct2025_flash_crash --source binance --interval 1m
    python crash_data_fetcher.py --event oct2025_flash_crash --leadin-ticks 7
    python crash_data_fetcher.py --event kelpdao_exploit_2026 --source binance --interval 5m

Requires: pip install requests
"""

import argparse
import csv
import datetime as dt
import sys
import time
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Known cascade events -> (symbol, start UTC, end UTC)
#
# Windows are now trimmed tight: a short calm/buffer stretch, then the actual
# crash, rather than the full multi-hour/day aftermath. Confidence differs
# per event:
#
#   - oct2025_flash_crash: window is grounded in real fetched-and-analyzed
#     tick data. Onset confirmed at 2025-10-10 20:52 UTC (first panic-level
#     1-min return), low at 21:21 UTC. Window below gives ~52 min of calm
#     before onset, the full drop, and ~24 min of initial rebound.
#
#   - kelpdao_exploit_2026: window and onset ARE now validated - the detected
#     onset at 18:30 UTC isn't an isolated blip, it's the start of a dense
#     cluster of 10 panic/cascade-level ticks running through 19:42 UTC,
#     followed by a genuine multi-hour grind down from ~$111 to ~$90. Real
#     event, correctly captured.
#
# eth_rally_risk_2026 was dropped from this list - it's a rally (price goes
# UP), not a crash, so it has no cascade onset for --leadin-ticks to trim
# to and doesn't belong in a "crashes only" dataset. If you want it back for
# context/risk-buildup testing later, the old entry was:
#   symbol="ETH", start=2026-08-19T00:00Z, end=2026-08-20T00:00Z
#   (climbs from ~$1,920 to ~$2,270 - confirmed against real reporting)
# ---------------------------------------------------------------------------
EVENTS = {
    "oct2025_flash_crash": {
        "description": "Oct 10-11 2025 broad crypto flash crash / AAVE 64% wick",
        "symbol": "AAVE",
        "start": dt.datetime(2025, 10, 10, 20, 0, tzinfo=dt.timezone.utc),
        "end": dt.datetime(2025, 10, 10, 21, 45, tzinfo=dt.timezone.utc),
    },
    "kelpdao_exploit_2026": {
        "description": "Apr 18-19 2026 KelpDAO exploit / Aave bad-debt cascade",
        "symbol": "AAVE",
        "start": dt.datetime(2026, 4, 18, 18, 0, tzinfo=dt.timezone.utc),
        "end": dt.datetime(2026, 4, 19, 12, 0, tzinfo=dt.timezone.utc),
    },
}

BINANCE_INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

COINGECKO_IDS = {
    "AAVE": "aave",
    "ETH": "ethereum",
    "BTC": "bitcoin",
}


def fetch_binance(symbol: str, interval: str, start: dt.datetime, end: dt.datetime):
    """
    Binance public klines endpoint. No API key needed.
    Docs: https://binance-docs.github.io/apidocs/spot/en/#kline-candlestick-data
    Max 1000 candles per request, so we page through the range.
    """
    base = "https://api.binance.com/api/v3/klines"
    pair = f"{symbol.upper()}USDT"
    step_ms = BINANCE_INTERVAL_MS[interval]
    limit = 1000

    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)

    rows = []
    cursor = start_ms
    while cursor < end_ms:
        params = {
            "symbol": pair,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": limit,
        }
        resp = requests.get(base, params=params, timeout=15)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        for k in batch:
            rows.append(
                {
                    "timestamp": dt.datetime.fromtimestamp(
                        k[0] / 1000, tz=dt.timezone.utc
                    ).isoformat(),
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                }
            )
        next_cursor = batch[-1][0] + step_ms
        if next_cursor <= cursor:  # safety against an infinite loop
            break
        cursor = next_cursor
        time.sleep(0.25)  # be polite to the free-tier weight limits
    return rows


def fetch_cryptocompare(symbol: str, interval: str, start: dt.datetime, end: dt.datetime):
    """
    CryptoCompare histominute / histohour endpoints. Free, no key required
    (registering for a free key raises the rate limit but isn't mandatory).
    Docs: https://min-api.cryptocompare.com/documentation

    NOTE: histominute only keeps a rolling ~7 days of history on the free
    tier. For events further back than that, use interval="1h" (or coarser)
    to hit histohour instead, which retains much more history.
    """
    endpoint = "histominute" if interval == "1m" else "histohour"
    base = f"https://min-api.cryptocompare.com/data/v2/{endpoint}"
    end_ts = int(end.timestamp())
    start_ts = int(start.timestamp())
    limit_per_call = 2000  # API max

    rows = []
    to_ts = end_ts
    seen = set()
    while to_ts > start_ts:
        params = {
            "fsym": symbol.upper(),
            "tsym": "USD",
            "limit": limit_per_call,
            "toTs": to_ts,
        }
        resp = requests.get(base, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json().get("Data", {}).get("Data", [])
        if not data:
            break
        for point in data:
            ts = point["time"]
            if ts < start_ts or ts in seen:
                continue
            seen.add(ts)
            rows.append(
                {
                    "timestamp": dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).isoformat(),
                    "open": point["open"],
                    "high": point["high"],
                    "low": point["low"],
                    "close": point["close"],
                    "volume": point.get("volumeto", 0),
                }
            )
        earliest = data[0]["time"]
        if earliest >= to_ts:
            break
        to_ts = earliest - 1
        time.sleep(0.3)
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def fetch_coingecko(symbol_id: str, start: dt.datetime, end: dt.datetime):
    """
    CoinGecko market_chart/range endpoint. Free, no key required.
    Docs: https://www.coingecko.com/en/api/documentation
    """
    base = f"https://api.coingecko.com/api/v3/coins/{symbol_id}/market_chart/range"
    params = {
        "vs_currency": "usd",
        "from": int(start.timestamp()),
        "to": int(end.timestamp()),
    }
    resp = requests.get(base, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    prices = payload.get("prices", [])
    volumes = dict(payload.get("total_volumes", []))
    rows = []
    for ts_ms, price in prices:
        rows.append(
            {
                "timestamp": dt.datetime.fromtimestamp(ts_ms / 1000, tz=dt.timezone.utc).isoformat(),
                "price": price,
                "volume": volumes.get(ts_ms),
            }
        )
    return rows


SOURCES = {
    "binance": fetch_binance,
    "cryptocompare": fetch_cryptocompare,
    "coingecko": fetch_coingecko,
}


# ---------------------------------------------------------------------------
# Onset detection / trimming - same heuristic as historical_market_api.py's
# _classify, applied here at fetch time so the SAVED CSV already has exactly
# N calm rows before the cascade, rather than relying on precisely guessing
# --start against Binance's own candle alignment.
# ---------------------------------------------------------------------------

def _classify(ret: float) -> str:
    if ret <= -0.025:
        return "cascade"
    if ret <= -0.008:
        return "panic"
    if abs(ret) < 0.0005:
        return "flat"
    return "normal_volatility"


def find_crash_onset(rows: list) -> int:
    """Index of the first row whose close-to-close return is panic/cascade level, or None."""
    prev = None
    for i, row in enumerate(rows):
        price = row.get("close") if "close" in row else row.get("price")
        if price is None:
            continue
        if prev is not None:
            ret = (price - prev) / prev
            if _classify(ret) in ("panic", "cascade"):
                return i
        prev = price
    return None


def trim_to_leadin(rows: list, leadin_ticks: int) -> list:
    """Keep exactly `leadin_ticks` calm rows before the detected onset, plus everything after."""
    onset_idx = find_crash_onset(rows)
    if onset_idx is None:
        print("  No panic/cascade-level move detected in this window - saving the full fetch, untrimmed.")
        return rows
    start_idx = max(0, onset_idx - leadin_ticks)
    trimmed = rows[start_idx:]
    print(
        f"  Onset detected at row {onset_idx} ({rows[onset_idx]['timestamp']}). "
        f"Trimming to {leadin_ticks} calm rows before it: {len(rows)} rows -> {len(trimmed)} rows."
    )
    return trimmed


def run(event_key: str, source: str, interval: str, outdir: Path,
        start_override: dt.datetime = None, end_override: dt.datetime = None,
        leadin_ticks: int = None):
    event = EVENTS[event_key]
    symbol = event["symbol"]
    start = start_override or event["start"]
    end = end_override or event["end"]

    print(f"Fetching {symbol} data for '{event_key}' ({event['description']})")
    print(f"  window: {start.isoformat()} -> {end.isoformat()}  source={source} interval={interval}"
          f"{'  (custom window)' if start_override or end_override else ''}")

    if source == "binance":
        rows = fetch_binance(symbol, interval, start, end)
    elif source == "cryptocompare":
        rows = fetch_cryptocompare(symbol, interval, start, end)
    elif source == "coingecko":
        rows = fetch_coingecko(COINGECKO_IDS[symbol], start, end)
    else:
        raise ValueError(f"Unknown source: {source}")

    if not rows:
        print("No data returned - check symbol availability / date range / retention window for this source.")
        return

    if leadin_ticks is not None:
        rows = trim_to_leadin(rows, leadin_ticks)

    outdir.mkdir(parents=True, exist_ok=True)
    suffix = f"_leadin{leadin_ticks}" if leadin_ticks is not None else ""
    outfile = outdir / f"{event_key}_{source}_{interval}{suffix}.csv"
    with outfile.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {outfile}")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch historical price data around known Aave cascade events."
    )
    parser.add_argument("--event", choices=list(EVENTS.keys()), help="Which event window to fetch")
    parser.add_argument(
        "--source", choices=list(SOURCES.keys()), default="binance", help="Data source"
    )
    parser.add_argument(
        "--interval",
        default="1m",
        help="Candle interval (1m/5m/15m/1h/1d for binance & cryptocompare; ignored by coingecko)",
    )
    parser.add_argument("--outdir", default="./crash_data", help="Output directory for CSVs")
    parser.add_argument("--list-events", action="store_true", help="List available event windows and exit")
    parser.add_argument(
        "--start",
        help="Override the event's default start time, UTC, e.g. 2025-10-10T20:30:00. "
             "Use once you've inspected a wide pull and know the real onset minute.",
    )
    parser.add_argument(
        "--end",
        help="Override the event's default end time, UTC, same format as --start.",
    )
    parser.add_argument(
        "--leadin-ticks",
        type=int,
        default=None,
        help="Trim the saved CSV to exactly this many calm rows before the detected cascade "
             "onset (auto-detected the same way historical_market_api.py finds it). "
             "Omit to save the full fetched window untrimmed.",
    )
    args = parser.parse_args()

    if args.list_events or not args.event:
        print("Available events:")
        for key, ev in EVENTS.items():
            print(f"  {key:24s} {ev['symbol']:5s} {ev['start']} -> {ev['end']}  | {ev['description']}")
        if not args.event:
            sys.exit(0)

    start_override = (
        dt.datetime.fromisoformat(args.start).replace(tzinfo=dt.timezone.utc) if args.start else None
    )
    end_override = (
        dt.datetime.fromisoformat(args.end).replace(tzinfo=dt.timezone.utc) if args.end else None
    )

    run(args.event, args.source, args.interval, Path(args.outdir),
        start_override, end_override, args.leadin_ticks)


if __name__ == "__main__":
    main()