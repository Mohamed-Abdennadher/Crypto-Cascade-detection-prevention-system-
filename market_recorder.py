#!/usr/bin/env python3
"""
Multi-source market data recorder for BTC-USDT (public endpoints, no keys
required except an optional free CoinGecko Demo key).

Sources & default cadence (tune in INTERVALS below):
  - orderbook (KuCoin L2)      : 30s   - fast microstructure signal
  - trades    (KuCoin)         : 20s   - endpoint only returns last 100 trades
  - klines    (KuCoin 5m)      : 300s  - matches native candle size
  - onchain   (blockchain.info): 6h    - blockchain-level stats, slow-moving
  - coingecko (macro/dominance): 1h    - slow-moving, protects free API quota

Each source writes to its own append-only CSV under ./market_data/.
Join them later with pandas.merge_asof on timestamp when building your
training set.
"""
import os
from dotenv import load_dotenv
load_dotenv()
import csv
import time
import logging
import requests
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path

# ---------- CONFIG ----------
SYMBOL = "BTC-USDT"
DEPTH = 20

DATA_DIR = Path("./market_data")
DATA_DIR.mkdir(exist_ok=True)

# Free key from https://www.coingecko.com/en/developers/dashboard.
# Public calls work without one but are heavily rate-limited; register a
# free Demo key for a stable 10,000 calls/month, 100 calls/min.
COINGECKO_DEMO_API_KEY = os.getenv("COINGECKO_API_KEY")  # <-- fill in

INTERVALS = {
    "orderbook": 30,       # seconds
    "trades": 20,          # seconds
    "klines": 300,         # seconds (5 min)
    "onchain": 6 * 3600,   # seconds
    "coingecko": 3600,     # seconds
}

KUCOIN_BASE = "https://api.kucoin.com"
BLOCKCHAIN_METRICS = [
    "n-transactions", "estimated-transaction-volume-usd",
    "hash-rate", "n-unique-addresses",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(DATA_DIR / "recorder.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

session = requests.Session()

# ---------- GENERIC HELPERS ----------

def _get_with_retry(url, params=None, headers=None, tries=3):
    for attempt in range(tries):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=10)
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 5))
                logger.warning(f"429 on {url}, waiting {wait}s")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"[{url}] attempt {attempt + 1} failed: {e}")
            time.sleep(2 ** attempt)
    return None


def append_row_csv(filepath: Path, record: dict):
    """Append one row, writing the header only if the file is new.
    O(1) per call - never reads or rewrites existing data, so a crash
    mid-write only risks the last line, not the whole history."""
    is_new = not filepath.exists()
    with open(filepath, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(record.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(record)


def append_rows_csv(filepath: Path, rows: list):
    if not rows:
        return
    is_new = not filepath.exists()
    with open(filepath, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def upsert_rows_csv(filepath: Path, rows: list, key: str):
    """Merge rows into a CSV, de-duplicating on `key` (keeps the last
    occurrence). Used for klines: the most recent candle can still be
    forming, so a later pull with the same timestamp overwrites it."""
    new_df = pd.DataFrame(rows)
    if filepath.exists():
        existing = pd.read_csv(filepath)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    combined = combined.drop_duplicates(subset=[key], keep="last").sort_values(key)
    combined.to_csv(filepath, index=False)


# ---------- JOB: ORDERBOOK ----------

def record_orderbook():
    data = _get_with_retry(
        f"{KUCOIN_BASE}/api/v1/market/orderbook/level2_{DEPTH}",
        params={"symbol": SYMBOL},
    )
    if not data or data.get("code") != "200000":
        logger.error(f"orderbook fetch failed: {data}")
        return
    ob = data["data"]
    bids, asks = ob.get("bids") or [], ob.get("asks") or []
    if not bids or not asks:
        logger.warning("empty orderbook snapshot, skipping")
        return

    record = {"timestamp": datetime.now(timezone.utc).isoformat()}
    for i, (price, size) in enumerate(bids[:DEPTH]):
        record[f"bid_price_{i}"] = float(price)
        record[f"bid_size_{i}"] = float(size)
    for i, (price, size) in enumerate(asks[:DEPTH]):
        record[f"ask_price_{i}"] = float(price)
        record[f"ask_size_{i}"] = float(size)

    best_bid, best_ask = float(bids[0][0]), float(asks[0][0])
    total_bid_vol = sum(float(b[1]) for b in bids[:DEPTH])
    total_ask_vol = sum(float(a[1]) for a in asks[:DEPTH])
    record.update({
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread": best_ask - best_bid,
        "mid": (best_bid + best_ask) / 2,
        "total_bid_vol": total_bid_vol,
        "total_ask_vol": total_ask_vol,
        "imbalance": (total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol + 1e-9),
    })
    append_row_csv(DATA_DIR / "orderbook.csv", record)
    logger.info(f"orderbook snapshot recorded, mid={record['mid']:.1f}")


# ---------- JOB: TRADES ----------

_last_trade_seq = {"value": None}


def record_trades():
    data = _get_with_retry(f"{KUCOIN_BASE}/api/v1/market/histories", params={"symbol": SYMBOL})
    if not data or data.get("code") != "200000":
        logger.error(f"trades fetch failed: {data}")
        return
    trades = data.get("data") or []
    if not trades:
        return

    last_seq = _last_trade_seq["value"]
    new_trades = [t for t in trades if last_seq is None or int(t["sequence"]) > last_seq]
    if not new_trades:
        return
    new_trades.sort(key=lambda t: int(t["sequence"]))

    now = datetime.now(timezone.utc).isoformat()
    rows = [{
        "timestamp": now,
        "sequence": int(t["sequence"]),
        "price": float(t["price"]),
        "size": float(t["size"]),
        "side": t["side"],
        "trade_time_ns": int(t["time"]),
    } for t in new_trades]

    append_rows_csv(DATA_DIR / "trades.csv", rows)
    _last_trade_seq["value"] = int(new_trades[-1]["sequence"])
    logger.info(f"recorded {len(new_trades)} new trades (up to seq {_last_trade_seq['value']})")

    if len(trades) == 100 and last_seq is not None:
        logger.warning(
            "trade history endpoint returned a full 100-trade page; if "
            "volume is high you may be missing trades between polls - "
            "consider shortening the trades interval."
        )


# ---------- JOB: KLINES ----------

def record_klines():
    end_at = int(datetime.now(timezone.utc).timestamp())
    start_at = end_at - 15 * 60  # small overlap to catch/self-correct any still-forming candle
    data = _get_with_retry(
        f"{KUCOIN_BASE}/api/v1/market/candles",
        params={"symbol": SYMBOL, "type": "5min", "startAt": start_at, "endAt": end_at},
    )
    if not data or data.get("code") != "200000" or not data.get("data"):
        logger.error(f"klines fetch failed: {data}")
        return

    # KuCoin candle array order: [time, open, close, high, low, volume, amount]
    rows = [{
        "timestamp": int(c[0]),
        "open": float(c[1]),
        "close": float(c[2]),
        "high": float(c[3]),
        "low": float(c[4]),
        "volume": float(c[5]),
        "amount": float(c[6]),
    } for c in data["data"]]

    upsert_rows_csv(DATA_DIR / "klines.csv", rows, key="timestamp")
    logger.info(f"klines updated, {len(rows)} candles in this pull")


# ---------- JOB: ON-CHAIN ----------

def record_onchain():
    record = {"timestamp": datetime.now(timezone.utc).isoformat()}
    for metric in BLOCKCHAIN_METRICS:
        data = _get_with_retry(
            f"https://api.blockchain.info/charts/{metric}",
            params={"timespan": "2days", "format": "json"},
        )
        record[metric] = data["values"][-1]["y"] if data and data.get("values") else None
    append_row_csv(DATA_DIR / "onchain.csv", record)
    logger.info("onchain snapshot recorded")


# ---------- JOB: COINGECKO MACRO ----------

def record_coingecko():
    headers = {"x-cg-demo-api-key": COINGECKO_DEMO_API_KEY} if COINGECKO_DEMO_API_KEY else None

    g = _get_with_retry("https://api.coingecko.com/api/v3/global", headers=headers)
    b = _get_with_retry(
        "https://api.coingecko.com/api/v3/coins/bitcoin",
        params={"localization": "false", "tickers": "false",
                "community_data": "false", "developer_data": "false"},
        headers=headers,
    )

    record = {"timestamp": datetime.now(timezone.utc).isoformat()}
    if g and g.get("data"):
        gd = g["data"]
        record["total_mcap_usd"] = gd.get("total_market_cap", {}).get("usd")
        record["total_vol_usd"] = gd.get("total_volume", {}).get("usd")
        record["btc_dominance"] = gd.get("market_cap_percentage", {}).get("btc")
    if b and "market_data" in b:
        record["btc_mcap_usd"] = b["market_data"].get("market_cap", {}).get("usd")
        record["btc_circulating_supply"] = b["market_data"].get("circulating_supply")

    append_row_csv(DATA_DIR / "coingecko_macro.csv", record)
    logger.info("coingecko macro snapshot recorded")


# ---------- SCHEDULER ----------

JOBS = {
    "orderbook": (record_orderbook, INTERVALS["orderbook"]),
    "trades": (record_trades, INTERVALS["trades"]),
    "klines": (record_klines, INTERVALS["klines"]),
    "onchain": (record_onchain, INTERVALS["onchain"]),
    "coingecko": (record_coingecko, INTERVALS["coingecko"]),
}


def main():
    logger.info(f"Starting recorder for {SYMBOL}: {', '.join(JOBS)}")
    next_run = {name: 0.0 for name in JOBS}  # run everything once immediately
    while True:
        now = time.monotonic()
        for name, (fn, interval) in JOBS.items():
            if now >= next_run[name]:
                try:
                    fn()
                except Exception as e:
                    logger.error(f"job '{name}' crashed: {e}")
                next_run[name] = now + interval
        time.sleep(5)  # tick resolution


if __name__ == "__main__":
    main()