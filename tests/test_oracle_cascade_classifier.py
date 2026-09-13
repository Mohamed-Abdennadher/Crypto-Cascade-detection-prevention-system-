"""
Fix E – Back-test harness for the CASCADE Oracle market-regime classifier.

Replays oct2025_flash_crash_binance_1m.csv through OracleCalculator and asserts:
  1. No "manipulation" emitted between 20:50 and 21:30 UTC.
  2. Classification at 21:13–21:19 UTC is "cascade".
  3. volume_ratio at 21:13 UTC is > 10.0.
  4. Prints % correct vs gt=panic during the crisis window.
"""

import csv
import datetime
import os
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Path setup so we can import without installing the package
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.src.tools.processing.oracle_tools import OracleCalculator  # noqa: E402
import constants  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
CSV_PATH = ROOT / "crash_data" / "oct2025_flash_crash_binance_1m.csv"

CRISIS_START = datetime.time(20, 50)   # 20:50 UTC – beginning of the sell-off
CRISIS_END   = datetime.time(21, 30)   # 21:30 UTC
CASCADE_START = datetime.time(21, 13)  # first confirmed cascade bar
CASCADE_END   = datetime.time(21, 19)  # last confirmed cascade bar (inclusive)
ANCHOR_TIME   = datetime.time(21, 13)  # bar used for vol_ratio assertion


def _parse_rows():
    """Return list of (time, open, high, low, close, volume) from CSV."""
    rows = []
    with open(CSV_PATH, newline="") as fh:
        reader = csv.reader(fh)
        for raw in reader:
            ts_str, o, h, l, c, v = raw
            if ts_str == "timestamp":  # skip header
                continue
            ts = datetime.datetime.fromisoformat(ts_str).astimezone(datetime.timezone.utc)
            rows.append((ts, float(o), float(h), float(l), float(c), float(v)))
    return rows



def _build_kline(o, h, l, c, v):
    """Return a kline dict matching what OracleCalculator expects."""
    return {
        "open":   o,
        "high":   h,
        "low":    l,
        "close":  c,
        "volume": v,
    }


# ---------------------------------------------------------------------------
# Replay fixture
# ---------------------------------------------------------------------------

WARMUP_ROWS = 3   # rows consumed before tick 0 (matches scratch_test_calc.py / mock API)


def _replay():
    """Replay the CSV through OracleCalculator; return list of result dicts.

    Mirrors scratch_test_calc.py exactly: accumulate full klines + price_history
    from row 0 so calculate_velocity() has the same context as the verified run.
    """
    rows = _parse_rows()
    calc = OracleCalculator()

    history: list  = []
    klines:  list  = []
    results: list  = []

    for i, (ts, o, h, l, c, v) in enumerate(rows):
        history.append((float(i), c))
        klines.append({"timestamp": i, "open": o, "high": h, "low": l, "close": c, "volume": v})

        calc.update_state(tick=i, klines=klines, kucoin_price=c, price_history=history)
        calc.calculate_velocity()
        calc.calculate_classification()

        results.append({
            "tick":           i,
            "ts":             ts,
            "close":          c,
            "velocity":       calc.velocity,
            "volume_ratio":   calc.volume_ratio,
            "classification": calc.classification,
        })

    return results






# ---------------------------------------------------------------------------
# Pre-compute once for all tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def replay_results():
    if not CSV_PATH.exists():
        pytest.skip(f"CSV not found: {CSV_PATH}")
    return _replay()


# ---------------------------------------------------------------------------
# Test 1: No "manipulation" in crisis window
# ---------------------------------------------------------------------------

def test_no_manipulation_in_crisis_window(replay_results):
    """Between 20:50 and 21:30 UTC, the classifier must never emit 'manipulation'."""
    violations = []
    for r in replay_results:
        bar_time = r["ts"].time()
        if CRISIS_START <= bar_time <= CRISIS_END:
            if r["classification"] == "manipulation":
                violations.append(r)

    msgs = [
        f"tick {r['tick']} @ {r['ts'].strftime('%H:%M')} close={r['close']:.2f} "
        f"vel={r['velocity']:.5f} vol_ratio={r['volume_ratio']:.2f}"
        for r in violations
    ]
    assert not violations, (
        f"'manipulation' emitted {len(violations)} time(s) in crisis window:\n"
        + "\n".join(msgs)
    )


# ---------------------------------------------------------------------------
# Test 2: Cascade regime at 21:13–21:19
# ---------------------------------------------------------------------------

def test_cascade_regime_during_flash_crash(replay_results):
    """Between 21:13 and 21:19 UTC every bar must be classified as 'cascade'."""
    non_cascade = []
    for r in replay_results:
        bar_time = r["ts"].time()
        if CASCADE_START <= bar_time <= CASCADE_END:
            if r["classification"] != "cascade":
                non_cascade.append(r)

    msgs = [
        f"tick {r['tick']} @ {r['ts'].strftime('%H:%M')} class={r['classification']} "
        f"close={r['close']:.2f}"
        for r in non_cascade
    ]
    assert not non_cascade, (
        f"Expected 'cascade' between 21:13–21:19, got wrong class {len(non_cascade)} time(s):\n"
        + "\n".join(msgs)
    )


# ---------------------------------------------------------------------------
# Test 3: vol_ratio at 21:13 must be > 10.0
# ---------------------------------------------------------------------------

def test_volume_ratio_spike_at_cascade_start(replay_results):
    """volume_ratio at the 21:13 bar must exceed 10.0 (baseline-freeze is working)."""
    anchor_bars = [
        r for r in replay_results if r["ts"].time() == ANCHOR_TIME
    ]
    assert anchor_bars, f"No bar found at {ANCHOR_TIME}"
    bar = anchor_bars[0]
    assert bar["volume_ratio"] > 10.0, (
        f"Expected vol_ratio > 10.0 at 21:13, got {bar['volume_ratio']:.2f} "
        f"(baseline may not be frozen properly)"
    )


# ---------------------------------------------------------------------------
# Test 4: Print accuracy summary (informational, never fails)
# ---------------------------------------------------------------------------

def test_print_accuracy_vs_ground_truth(replay_results, capsys):
    """Prints classification accuracy vs gt=panic in the crisis window."""
    total = correct = 0
    for r in replay_results:
        bar_time = r["ts"].time()
        if CRISIS_START <= bar_time <= CASCADE_END:
            total += 1
            # ground truth is panic (or cascade which maps to panic)
            if r["classification"] in ("panic", "cascade"):
                correct += 1

    pct = (correct / total * 100) if total else 0.0

    header = "\n" + "=" * 60
    header += f"\nOracle Back-test: Oct 10 2025 Flash Crash"
    header += f"\n  Window : {CRISIS_START}–{CASCADE_END} UTC"
    header += f"\n  Bars   : {total}"
    header += f"\n  Correct: {correct}  ({pct:.1f}%)"
    header += "\n" + "=" * 60

    detail_lines = []
    for r in replay_results:
        bar_time = r["ts"].time()
        if CRISIS_START <= bar_time <= CASCADE_END:
            gt = "panic"
            mark = "OK" if r["classification"] in ("panic", "cascade") else "FAIL"
            detail_lines.append(
                f"  {r['ts'].strftime('%H:%M')}  close={r['close']:7.2f}  "
                f"class={r['classification']:<20} gt={gt}  {mark}"
            )

    print(header)
    print("\n".join(detail_lines))
    with capsys.disabled():
        print(header)
        print("\n".join(detail_lines))

    # Non-fatal: just assert something was evaluated
    assert total > 0, "No bars in crisis window – check CSV timestamps"
