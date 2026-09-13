import sqlite3
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.tools.processing.oracle_tools import (
    calculate_velocity, calculate_velocity_for_asset, classify_drop, volume_ratio,
)


class TestCalculateVelocity(unittest.TestCase):
    def test_flat_price_has_zero_velocity(self):
        prices = [3000, 3000, 3000, 3000]
        times = [0, 1, 2, 3]
        self.assertAlmostEqual(calculate_velocity(prices, times), 0.0)

    def test_steady_drop_gives_negative_velocity(self):
        # Drops $30/min from 3000 -> 2940 over 2 minutes = -1%/min at the end.
        prices = [3000, 2970, 2940]
        times = [0, 1, 2]
        v = calculate_velocity(prices, times)
        self.assertAlmostEqual(v, -30 / 2940, places=6)
        self.assertLess(v, 0)

    def test_rising_price_gives_positive_velocity(self):
        prices = [3000, 3030, 3060]
        times = [0, 1, 2]
        self.assertGreater(calculate_velocity(prices, times), 0)

    def test_single_point_returns_zero_not_error(self):
        self.assertEqual(calculate_velocity([3000], [0]), 0.0)

    def test_no_points_returns_zero_not_error(self):
        self.assertEqual(calculate_velocity([], []), 0.0)


class TestVelocityForAsset(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("CREATE TABLE market_data (id INTEGER PRIMARY KEY, asset TEXT, price REAL, volume REAL, timestamp TIMESTAMP)")

    def _insert_tick(self, asset, price, minutes_ago):
        ts = (datetime.now() - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%d %H:%M:%S")
        self.conn.execute("INSERT INTO market_data (asset, price, volume, timestamp) VALUES (?, ?, ?, ?)", (asset, price, 1_000_000, ts))

    def test_reads_history_and_detects_a_crash(self):
        # Simulate a crash: flat for a while, then a sharp drop over the
        # last 5 minutes, all written the same way ingestion/oracle.py would.
        self._insert_tick("WETH", 3000, minutes_ago=10)
        self._insert_tick("WETH", 3005, minutes_ago=8)
        self._insert_tick("WETH", 2990, minutes_ago=6)
        self._insert_tick("WETH", 2850, minutes_ago=4)
        self._insert_tick("WETH", 2700, minutes_ago=2)
        self._insert_tick("WETH", 2550, minutes_ago=0)

        v = calculate_velocity_for_asset(self.conn, "WETH", lookback_minutes=20)
        self.assertLess(v, -0.01, "a real crash should register as clearly negative velocity")

    def test_no_history_returns_zero(self):
        v = calculate_velocity_for_asset(self.conn, "WETH", lookback_minutes=20)
        self.assertEqual(v, 0.0)

    def test_lookback_window_excludes_old_ticks(self):
        # An old crash outside the lookback window shouldn't affect a
        # currently-flat price.
        self._insert_tick("WETH", 3000, minutes_ago=60)
        self._insert_tick("WETH", 1000, minutes_ago=45)  # old crash, outside 20-min window
        self._insert_tick("WETH", 3000, minutes_ago=5)
        self._insert_tick("WETH", 3000, minutes_ago=0)

        v = calculate_velocity_for_asset(self.conn, "WETH", lookback_minutes=20)
        self.assertAlmostEqual(v, 0.0, places=3)


class TestVolumeRatioAndClassifyDrop(unittest.TestCase):
    def test_volume_ratio_basic(self):
        self.assertEqual(volume_ratio(2_000_000, 1_000_000), 2.0)

    def test_classify_manipulation_thin_volume_fast_drop(self):
        self.assertEqual(classify_drop(velocity=-0.05, volume_ratio_value=0.5), "manipulation")

    def test_classify_panic_heavy_volume_fast_drop(self):
        self.assertEqual(classify_drop(velocity=-0.06, volume_ratio_value=2.5), "panic")

    def test_classify_noise_tiny_move(self):
        self.assertEqual(classify_drop(velocity=0.002, volume_ratio_value=1.0), "noise")

    def test_classify_normal_volatility_fallthrough(self):
        self.assertEqual(classify_drop(velocity=-0.02, volume_ratio_value=1.0), "normal_volatility")

    def test_manipulation_checked_before_panic(self):
        # velocity/volume combo that satisfies neither manipulation's nor
        # panic's volume condition individually is fine, but this pins the
        # doc's exact if/elif order: thin-volume fast drop wins even though
        # the velocity alone (-0.06) would also clear panic's -0.05 bar --
        # panic requires volume_ratio > 2.0, which 0.5 fails, so this only
        # matters as a regression check on the ordering itself.
        self.assertEqual(classify_drop(velocity=-0.06, volume_ratio_value=0.3), "manipulation")


if __name__ == "__main__":
    unittest.main()
