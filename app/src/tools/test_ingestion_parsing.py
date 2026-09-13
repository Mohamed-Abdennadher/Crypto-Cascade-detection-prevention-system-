"""
These tests mock every requests.Session call -- no live network hits any of
CoinGecko / Etherscan / Uniswap subgraph / AaveKit from here (see the
NETWORK NOTE in each ingestion module for why). They exist to pin the
parsing logic against a fixture payload matching each API's documented
response shape, so a future run against the real endpoint has something to
diff its actual response against.
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from db import db
from app.src.tools.ingestion.fetch_price_feed import PriceFeedFetcher
from app.src.tools.ingestion.fetch_gas_oracle import GasOracleFetcher
from app.src.tools.ingestion.fetch_market_depth import MarketDepthFetcher
from app.src.tools.ingestion.sync_loan_book import LoanBookSyncer


def _mock_response(json_body, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_body
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
    return resp


class TestOraclePriceFeed(unittest.TestCase):
    def test_parses_coingecko_market_chart_shape(self):
        fixture = {
            "prices": [[1735689600000, 2950.12], [1735693200000, 2971.55]],
            "market_caps": [[1735689600000, 3.5e11], [1735693200000, 3.6e11]],
            "total_volumes": [[1735689600000, 1.2e10], [1735693200000, 1.3e10]],
        }
        fetcher = PriceFeedFetcher(poll_interval_sec=0)
        fetcher.session = MagicMock()
        fetcher.session.get.return_value = _mock_response(fixture)

        conn = db.get_connection(":memory:")
        db.init_db(conn)

        points = fetcher.fetch_price_feed("WETH", conn=conn, force=True)

        self.assertEqual(len(points), 2)
        self.assertEqual(points[-1].price, 2971.55)
        self.assertEqual(points[-1].volume_24h, 1.3e10)

        row = conn.execute(
            "SELECT * FROM market_data WHERE asset='WETH' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual(row["price"], 2971.55)

        # confirms the CoinGecko id mapping, not just a raw symbol pass-through
        called_url = fetcher.session.get.call_args.args[0]
        self.assertIn("/coins/ethereum/market_chart", called_url)

    def test_backs_off_on_429_then_succeeds(self):
        fetcher = PriceFeedFetcher(poll_interval_sec=0)
        fetcher.session = MagicMock()
        rate_limited = _mock_response({}, status_code=429)
        rate_limited.headers = {"Retry-After": "0"}
        ok = _mock_response({"prices": [[1, 100.0]], "total_volumes": [[1, 1.0]]})
        fetcher.session.get.side_effect = [rate_limited, ok]

        with patch("time.sleep"):
            points = fetcher.fetch_price_feed("WETH", force=True)

        self.assertEqual(fetcher.session.get.call_count, 2)
        self.assertEqual(points[0].price, 100.0)

    def test_unknown_asset_raises(self):
        fetcher = PriceFeedFetcher()
        with self.assertRaises(ValueError):
            fetcher.fetch_price_feed("SHIBWIF", force=True)


class TestGasOracle(unittest.TestCase):
    def test_parses_etherscan_v2_gasoracle_shape(self):
        fixture = {
            "status": "1",
            "message": "OK",
            "result": {
                "LastBlock": "21000000",
                "SafeGasPrice": "4",
                "ProposeGasPrice": "6",
                "FastGasPrice": "9",
                "suggestBaseFee": "5.2",
                "gasUsedRatio": "0.5,0.4,0.6,0.3,0.5",
            },
        }
        fetcher = GasOracleFetcher(etherscan_api_key="TESTKEY", poll_interval_sec=0)
        fetcher.session = MagicMock()
        fetcher.session.get.return_value = _mock_response(fixture)

        conn = db.get_connection(":memory:")
        db.init_db(conn)

        gwei = fetcher.fetch_gas_oracle(conn=conn, force=True)

        self.assertEqual(gwei, 6.0)  # ProposeGasPrice, not Safe/Fast
        row = conn.execute("SELECT * FROM latest_gas").fetchone()
        self.assertEqual(row["gas_price_gwei"], 6.0)

        # confirms V2 base URL + chainid param, not the deprecated V1 shape
        call = fetcher.session.get.call_args
        self.assertIn("/v2/api", call.args[0])
        self.assertEqual(call.kwargs["params"]["chainid"], 1)

    def test_falls_back_to_rpc_when_etherscan_fails(self):
        fetcher = GasOracleFetcher(etherscan_api_key="TESTKEY",
                                    eth_rpc_url="https://rpc.example/mainnet",
                                    poll_interval_sec=0)
        fetcher.session = MagicMock()
        fetcher.session.get.side_effect = Exception("etherscan down")
        rpc_fixture = {"result": {"baseFeePerGas": ["0x3B9ACA00"]}}  # 1e9 wei = 1 gwei
        fetcher.session.post.return_value = _mock_response(rpc_fixture)

        with patch("time.sleep"):
            gwei = fetcher.fetch_gas_oracle(force=True)

        self.assertAlmostEqual(gwei, 1.0 + 1.5)  # base fee + flat priority estimate


class TestMarketDepth(unittest.TestCase):
    def test_parses_uniswap_subgraph_shape_into_bid_ladder(self):
        fixture = {
            "data": {
                "pool": {
                    "id": "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d",
                    "token0": {"symbol": "USDC", "decimals": "6"},
                    "token1": {"symbol": "WETH", "decimals": "18"},
                    "tick": "200000",
                    "sqrtPrice": "123456789",
                    "liquidity": "999999999",
                    "token0Price": "3000.0",
                    "token1Price": "0.000333",
                },
                "ticks": [
                    {"tickIdx": "199990", "liquidityNet": "5000000000000000000",
                     "liquidityGross": "5000000000000000000", "price0": "2990.0", "price1": "0.000334"},
                    {"tickIdx": "200010", "liquidityNet": "-3000000000000000000",
                     "liquidityGross": "3000000000000000000", "price0": "3010.0", "price1": "0.000332"},
                ],
            }
        }
        fetcher = MarketDepthFetcher(api_key="TESTKEY")
        fetcher.session = MagicMock()
        fetcher.session.post.return_value = _mock_response(fixture)

        result = fetcher.fetch_market_depth("0x8AD599c3A0fF1De082011EfDdc58f1908Eb6E6D")

        self.assertEqual(len(result["bids"]), 1)
        self.assertEqual(len(result["asks"]), 1)
        self.assertEqual(result["bids"][0]["price"], 2990.0)
        self.assertEqual(result["asks"][0]["price"], 3010.0)
        self.assertEqual(result["current_price"], 3000.0)

        # pool_id lowercased before being sent, per subgraph convention
        sent_variables = fetcher.session.post.call_args.kwargs["json"]["variables"]
        self.assertEqual(sent_variables["poolId"], "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d")


class TestLoanBookSync(unittest.TestCase):
    def test_extracts_positions_and_upserts_loans(self):
        # Shape matches USER_POSITIONS_QUERY in ingestion/undertaker.py --
        # NOT confirmed against the live AaveKit schema, see that module's
        # docstring. This test only pins parsing behavior against that
        # assumed shape.
        fixture = {
            "data": {
                "marketPositions": {
                    "items": [
                        {
                            "user": {"address": "0xdead"},
                            "supplies": [
                                {
                                    "reserve": {"underlyingToken": {"symbol": "WETH"},
                                                "liquidationThreshold": {"value": "0.80"}},
                                    "amount": {"value": "10"},
                                    "usageAsCollateralEnabled": True,
                                },
                                {
                                    "reserve": {"underlyingToken": {"symbol": "USDC"},
                                                "liquidationThreshold": {"value": "0.80"}},
                                    "amount": {"value": "500"},
                                    "usageAsCollateralEnabled": False,
                                },
                            ],
                            "borrows": [
                                {"reserve": {"underlyingToken": {"symbol": "USDC"}},
                                 "amount": {"value": "20000"}},
                            ],
                        }
                    ],
                    "pageInfo": {"next": None},
                }
            }
        }
        syncer = LoanBookSyncer()
        syncer.session = MagicMock()
        syncer.session.post.return_value = _mock_response(fixture)

        conn = db.get_connection(":memory:")
        db.init_db(conn)

        count = syncer.sync_loan_book("0xmarket", 1, conn)

        self.assertEqual(count, 1)
        row = conn.execute("SELECT * FROM loans WHERE wallet='0xdead'").fetchone()
        self.assertEqual(row["collateral_asset"], "WETH")
        self.assertEqual(row["collateral_amount"], 10.0)
        self.assertEqual(row["debt_asset"], "USDC")
        self.assertEqual(row["debt_amount"], 20000.0)
        self.assertEqual(row["liquidation_threshold"], 0.80)  # from API, not the fallback constant

    def test_falls_back_to_constants_when_api_omits_lt(self):
        fixture = {
            "data": {
                "marketPositions": {
                    "items": [
                        {
                            "user": {"address": "0xnolt"},
                            "supplies": [
                                {
                                    "reserve": {"underlyingToken": {"symbol": "WBTC"}},  # no liquidationThreshold key
                                    "amount": {"value": "1"},
                                    "usageAsCollateralEnabled": True,
                                },
                            ],
                            "borrows": [
                                {"reserve": {"underlyingToken": {"symbol": "USDC"}},
                                 "amount": {"value": "10000"}},
                            ],
                        }
                    ],
                    "pageInfo": {"next": None},
                }
            }
        }
        syncer = LoanBookSyncer()
        syncer.session = MagicMock()
        syncer.session.post.return_value = _mock_response(fixture)

        conn = db.get_connection(":memory:")
        db.init_db(conn)
        syncer.sync_loan_book("0xmarket", 1, conn)

        row = conn.execute("SELECT * FROM loans WHERE wallet='0xnolt'").fetchone()
        import constants
        self.assertEqual(row["liquidation_threshold"], constants.LT_WBTC)
        self.assertEqual(row["liquidation_bonus"], constants.BONUS_WBTC)


if __name__ == "__main__":
    unittest.main()
