"""
Vulture Population Agent -- Tool 5: fetch_gas_oracle
Doc ref: Section 4.3, Tool 5.

Source: Etherscan gastracker API, or any Ethereum RPC's eth_feeHistory as a
fallback. Output is written to the gas_oracle table and is meant to be read
by every other agent as the "gas_update" blackboard value -- Vulture is the
only agent that calls this (Section 4.3 design rule); gas is a shared
protocol-level resource, not per-loan data.

Only gas_price_gwei is persisted -- Section 4.3's note says base_fee_gwei and
priority_fee_gwei aren't consumed anywhere downstream, so they're computed
transiently (for eth_feeHistory) or read off the response (for Etherscan) and
then dropped, not carried onto gas_oracle.

IMPORTANT -- API version: the doc's Section 7 URL (api.etherscan.io/api) is
Etherscan's now-deprecated V1 endpoint (sunset August 15, 2025). This module
targets the current V2 endpoint (api.etherscan.io/v2/api), which requires a
`chainid` query param (1 = Ethereum mainnet) but otherwise keeps the same
gastracker response shape.

NETWORK NOTE: api.etherscan.io is not reachable from this build sandbox --
see the network note in ingestion/oracle.py. Parsing logic is covered by a
mocked test in tests/test_ingestion_parsing.py.
"""
from __future__ import annotations

import time
import logging

import requests

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

import db

logger = logging.getLogger("cascade.vulture.gas")

ETHERSCAN_V2_API_BASE = "https://api.etherscan.io/v2/api"
ETH_MAINNET_CHAIN_ID = 1

MAX_RETRIES = 3
BASE_BACKOFF_SEC = 1.0


class GasOracleFetcher:
    def __init__(self, etherscan_api_key: str | None = None,
                 eth_rpc_url: str | None = None,
                 poll_interval_sec: float = 30.0,
                 session: requests.Session | None = None):
        """Either etherscan_api_key or eth_rpc_url (or both) should be set.
        If both are set, Etherscan is tried first and eth_rpc_url is the
        fallback on failure, matching the doc's "Etherscan API ... or any
        Ethereum RPC eth_feeHistory" phrasing."""
        self.etherscan_api_key = etherscan_api_key
        self.eth_rpc_url = eth_rpc_url
        self.poll_interval_sec = poll_interval_sec
        self.session = session or requests.Session()
        self._last_fetch_at = 0.0

        if not etherscan_api_key and not eth_rpc_url:
            raise ValueError("GasOracleFetcher needs etherscan_api_key and/or eth_rpc_url")

    def fetch_gas_oracle(self, conn=None, force: bool = False) -> float | None:
        """Output: gas_price_gwei (float), written to gas_oracle if a
        connection is supplied. Returns None if this call was skipped due to
        poll-interval throttling."""
        now = time.monotonic()
        if not force and (now - self._last_fetch_at) < self.poll_interval_sec:
            logger.debug("skip gas oracle: polled %.1fs ago", now - self._last_fetch_at)
            return None

        gas_price_gwei = None
        if self.etherscan_api_key:
            try:
                gas_price_gwei = self._fetch_from_etherscan()
            except Exception:
                logger.exception("Etherscan gas oracle failed, trying RPC fallback")

        if gas_price_gwei is None and self.eth_rpc_url:
            gas_price_gwei = self._fetch_from_fee_history()

        if gas_price_gwei is None:
            raise RuntimeError("Both Etherscan and eth_feeHistory gas fetches failed/unavailable")

        self._last_fetch_at = time.monotonic()
        if conn is not None:
            db.insert_gas_price(conn, gas_price_gwei)
        return gas_price_gwei

    def _fetch_from_etherscan(self) -> float:
        params = {
            "chainid": ETH_MAINNET_CHAIN_ID,
            "module": "gastracker",
            "action": "gasoracle",
            "apikey": self.etherscan_api_key,
        }
        delay = BASE_BACKOFF_SEC
        last_exc = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = self.session.get(ETHERSCAN_V2_API_BASE, params=params, timeout=10)
                resp.raise_for_status()
                return self._parse_etherscan_response(resp.json())
            except Exception as exc:  # noqa: BLE001 - deliberately broad, we retry
                last_exc = exc
                logger.warning("Etherscan gas oracle attempt %d/%d failed: %s",
                               attempt, MAX_RETRIES, exc)
                time.sleep(delay)
                delay *= 2
        raise last_exc

    @staticmethod
    def _parse_etherscan_response(payload: dict) -> float:
        """Etherscan gastracker.gasoracle response shape:
        {"status": "1", "message": "OK",
         "result": {"LastBlock": "...", "SafeGasPrice": "5",
                    "ProposeGasPrice": "6", "FastGasPrice": "8",
                    "suggestBaseFee": "5.1", "gasUsedRatio": "..."}}
        We use ProposeGasPrice ("standard" speed) as the single gas_price_gwei
        value the rest of CASCADE consumes -- FastGasPrice would bias the
        liquidation-freeze threshold (Section 4.3) toward assuming bots pay
        for the fastest inclusion, which overstates how much gas actually
        gates participation.
        """
        if payload.get("status") != "1":
            raise RuntimeError(f"Etherscan gasoracle error: {payload.get('result')}")
        result = payload["result"]
        return float(result["ProposeGasPrice"])

    def _fetch_from_fee_history(self) -> float:
        """Fallback: eth_feeHistory JSON-RPC. Returns the latest block's
        base fee plus a 1.5 gwei priority-fee estimate, converted to gwei --
        a simple, conservative stand-in for a full EIP-1559 fee-market model,
        which is out of scope for this MVP (same "calibrated heuristic, not
        derived" category as the impact constants in Section 3)."""
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "eth_feeHistory",
            "params": [1, "latest", []],
        }
        resp = self.session.post(self.eth_rpc_url, json=body, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
        if "error" in payload:
            raise RuntimeError(f"eth_feeHistory RPC error: {payload['error']}")
        base_fee_hex = payload["result"]["baseFeePerGas"][-1]
        base_fee_wei = int(base_fee_hex, 16)
        base_fee_gwei = base_fee_wei / 1e9
        priority_fee_gwei = 1.5  # conservative flat estimate, see docstring
        return base_fee_gwei + priority_fee_gwei


if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)
    fetcher = GasOracleFetcher(
        etherscan_api_key=os.environ.get("ETHERSCAN_API_KEY"),
        eth_rpc_url=os.environ.get("ETH_RPC_URL"),
    )
    conn = db.get_connection("cascade.db")
    db.init_db(conn)
    print(fetcher.fetch_gas_oracle(conn=conn, force=True))
