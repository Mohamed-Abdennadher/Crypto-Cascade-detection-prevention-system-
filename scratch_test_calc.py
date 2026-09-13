import pandas as pd
import numpy as np
import constants
from app.src.tools.processing.oracle_tools import OracleCalculator, _SEVERITY, _CRISIS_CLASSES, _ANCHOR_STATES, _TRACKED_STATES

# Update constants
constants.VOLUME_RATIO_HIGH = 5.0

df = pd.read_csv("crash_data/oct2025_flash_crash_binance_1m.csv")
calc = OracleCalculator()

history = []
klines = []

print(f"{'Time':<20} {'Close':<8} {'Vel':<10} {'Vol':<8} {'Base':<8} {'Ratio':<8} {'Class':<15} {'Streak':<6}")
for i, row in df.iterrows():
    ts = row["timestamp"]
    c = float(row["close"])
    o = float(row["open"])
    h = float(row["high"])
    l = float(row["low"])
    v = float(row["volume"])
    
    history.append((float(i), c))
    klines.append({
        "timestamp": i,
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": v
    })
    
    calc.update_state(tick=i, klines=klines, kucoin_price=c, price_history=history)
    calc.calculate_velocity()
    calc.calculate_classification()
    
    time_str = ts.split("T")[1][:5]
    print(f"{time_str:<20} {c:<8.2f} {calc.velocity:<+10.5f} {v:<8.1f} {calc.volume_baseline:<8.1f} {calc.volume_ratio:<8.2f} {calc.classification:<15} {calc._sharp_streak:<6}")

