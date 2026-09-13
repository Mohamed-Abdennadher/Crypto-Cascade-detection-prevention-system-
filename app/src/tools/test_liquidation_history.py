import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from db import db
from app.src.tools.ingestion.sync_loan_book import LiquidationHistoryFetcher, LIQUIDATION_CALL_TOPIC0


def _mock_response(json_body):
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = json_body
    return resp


def _pad_address(addr_no_0x: str) -> str:
    return "0x" + "0" * 24 + addr_no_0x


def _build_log(collateral_addr, debt_addr, user_addr, liquidator_addr,
                debt_to_cover_raw, liquidated_collateral_raw, receive_a_token,
                tx_hash, block_number=21000000, timestamp_unix=1735689600):
    data_words = [
        format(debt_to_cover_raw, "064x"),
        format(liquidated_collateral_raw, "064x"),
        "0" * 24 + liquidator_addr[2:],
        format(int(receive_a_token), "064x"),
    ]
    return {
        "address": "0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2",
        "topics": [
            LIQUIDATION_CALL_TOPIC0,
            _pad_address(collateral_addr[2:]),
            _pad_address(debt_addr[2:]),
            _pad_address(user_addr[2:]),
        ],
        "data": "0x" + "".join(data_words),
        "blockNumber": hex(block_number),
        "timeStamp": hex(timestamp_unix),
        "transactionHash": tx_hash,
    }


WETH = "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2"
USDC = "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48"


class TestLiquidationHistory(unittest.TestCase):
    def setUp(self):
        self.conn = db.get_connection(":memory:")
        db.init_db(self.conn)

    def test_parses_real_shaped_log_into_liquidation_event_row(self):
        # WETH collateral (18 decimals) seized to cover a USDC debt (6
        # decimals): 2.5 WETH seized, 5000 USDC covered.
        log = _build_log(
            collateral_addr=WETH, debt_addr=USDC,
            user_addr="0x000000000000000000000000000000deadbeef",
            liquidator_addr="0x000000000000000000000000000000ba5eba11",
            debt_to_cover_raw=5000 * 10**6,
            liquidated_collateral_raw=int(2.5 * 10**18),
            receive_a_token=False,
            tx_hash="0xabc123",
        )
        fetcher = LiquidationHistoryFetcher(etherscan_api_key="TESTKEY")
        fetcher.session = MagicMock()
        fetcher.session.get.return_value = _mock_response(
            {"status": "1", "message": "OK", "result": [log]}
        )

        n = fetcher.fetch_liquidation_history(21_000_000, 21_000_100, self.conn)

        self.assertEqual(n, 1)
        row = self.conn.execute("SELECT * FROM liquidation_events").fetchone()
        self.assertEqual(row["tx_hash"], "0xabc123")
        self.assertEqual(row["collateral_asset"], "WETH")
        self.assertAlmostEqual(row["collateral_amount"], 2.5)
        self.assertEqual(row["debt_asset"], "USDC")
        self.assertAlmostEqual(row["debt_amount"], 5000.0)
        self.assertIsNone(row["collateral_price_at_liquidation"])

    def test_dedups_by_tx_hash_on_rerun(self):
        log = _build_log(
            collateral_addr=WETH, debt_addr=USDC,
            user_addr="0x000000000000000000000000000000deadbeef",
            liquidator_addr="0x000000000000000000000000000000ba5eba11",
            debt_to_cover_raw=1000 * 10**6,
            liquidated_collateral_raw=int(1.0 * 10**18),
            receive_a_token=True,
            tx_hash="0xdup",
        )
        fetcher = LiquidationHistoryFetcher(etherscan_api_key="TESTKEY")
        fetcher.session = MagicMock()
        fetcher.session.get.return_value = _mock_response(
            {"status": "1", "message": "OK", "result": [log]}
        )

        first = fetcher.fetch_liquidation_history(21_000_000, 21_000_100, self.conn)
        second = fetcher.fetch_liquidation_history(21_000_000, 21_000_100, self.conn)

        self.assertEqual(first, 1)
        self.assertEqual(second, 0)  # same tx_hash, should be ignored the 2nd time
        count = self.conn.execute("SELECT COUNT(*) c FROM liquidation_events").fetchone()["c"]
        self.assertEqual(count, 1)

    def test_unknown_reserve_falls_back_to_raw_address(self):
        random_token = "0x" + "1" * 36 + "beef"  # a valid 20-byte (40 hex char) address
        log = _build_log(
            collateral_addr=random_token, debt_addr=USDC,
            user_addr="0x000000000000000000000000000000deadbeef",
            liquidator_addr="0x000000000000000000000000000000ba5eba11",
            debt_to_cover_raw=100 * 10**6,
            liquidated_collateral_raw=50 * 10**18,
            receive_a_token=False,
            tx_hash="0xunknown",
        )
        fetcher = LiquidationHistoryFetcher(etherscan_api_key="TESTKEY")
        fetcher.session = MagicMock()
        fetcher.session.get.return_value = _mock_response(
            {"status": "1", "message": "OK", "result": [log]}
        )
        fetcher.fetch_liquidation_history(21_000_000, 21_000_100, self.conn)

        row = self.conn.execute("SELECT * FROM liquidation_events WHERE tx_hash='0xunknown'").fetchone()
        self.assertEqual(row["collateral_asset"], random_token)  # raw address, not a symbol

    def test_no_records_found_is_not_an_error(self):
        fetcher = LiquidationHistoryFetcher(etherscan_api_key="TESTKEY")
        fetcher.session = MagicMock()
        fetcher.session.get.return_value = _mock_response(
            {"status": "0", "message": "No records found", "result": []}
        )
        n = fetcher.fetch_liquidation_history(21_000_000, 21_000_100, self.conn)
        self.assertEqual(n, 0)

    def test_genuine_etherscan_error_raises(self):
        fetcher = LiquidationHistoryFetcher(etherscan_api_key="BADKEY")
        fetcher.session = MagicMock()
        fetcher.session.get.return_value = _mock_response(
            {"status": "0", "message": "NOTOK", "result": "Invalid API Key"}
        )
        with self.assertRaises(RuntimeError):
            fetcher.fetch_liquidation_history(21_000_000, 21_000_100, self.conn)

    def test_chunks_by_block_range(self):
        fetcher = LiquidationHistoryFetcher(etherscan_api_key="TESTKEY")
        fetcher.session = MagicMock()
        fetcher.session.get.return_value = _mock_response(
            {"status": "0", "message": "No records found", "result": []}
        )
        fetcher.fetch_liquidation_history(0, 249_999, self.conn, block_chunk_size=100_000)
        # 250,000 blocks / 100,000-block chunks -> 3 calls (0-99999, 100000-199999, 200000-249999)
        self.assertEqual(fetcher.session.get.call_count, 3)


if __name__ == "__main__":
    unittest.main()
