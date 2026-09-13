#!/usr/bin/env python3
"""
Generates seed_data.sql for the CASCADE schema.

Design decisions (mirroring the schema's own doc comments):
  - liquidation_events: the historical validation dataset. No retention
    policy, so this holds the full Jan-Feb 2026 broad crash AND the
    March 2026 wstETH de-peg incident, self-contained (each row carries
    its own price/gas context, so it doesn't depend on market_data or
    gas_oracle still having rows from that period).
  - loans / current_prices: the LIVE state, as of "now" (2026-08-25).
  - market_data / gas_oracle: both have a 7-day retention policy, so
    seeding them with January data would misrepresent what a running
    system actually contains -- that data would already have been
    pruned. They're seeded with a realistic rolling 7-day window
    instead (2026-08-18 -> 2026-08-25).
"""
import random
import math
from datetime import datetime, timedelta, timezone

random.seed(42)

NOW = datetime(2026, 8, 25, 12, 0, 0, tzinfo=timezone.utc)

ASSETS = ["WETH", "wstETH", "WBTC", "USDC", "DAI", "USDT"]

CURRENT_PRICES = {
    "WETH": 3412.50,
    "wstETH": 3908.30,   # ~1.1453x WETH -- accrued staking-yield premium
    "WBTC": 91850.00,
    "USDC": 1.0002,
    "DAI": 0.9989,
    "USDT": 1.0004,
}

# (liquidation_threshold, liquidation_bonus) -- protocol-level params per asset
ASSET_PARAMS = {
    "WETH":   (0.825, 0.050),
    "wstETH": (0.800, 0.050),
    "WBTC":   (0.780, 0.075),
    "USDC":   (0.860, 0.045),
    "DAI":    (0.830, 0.050),
    "USDT":   (0.800, 0.050),
}

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def rand_hex(n):
    return ''.join(random.choice('0123456789abcdef') for _ in range(n))

def rand_address():
    return '0x' + rand_hex(40)

def rand_txhash():
    return '0x' + rand_hex(64)

def esc(s):
    return "'" + s.replace("'", "''") + "'"

def ts_lit(ts):
    return "'" + ts.strftime("%Y-%m-%d %H:%M:%S+00") + "'"

def interp(ts, anchors):
    if ts <= anchors[0][0]:
        return anchors[0][1]
    if ts >= anchors[-1][0]:
        return anchors[-1][1]
    for i in range(len(anchors) - 1):
        t0, v0 = anchors[i]
        t1, v1 = anchors[i + 1]
        if t0 <= ts <= t1:
            frac = (ts - t0).total_seconds() / (t1 - t0).total_seconds()
            return v0 + (v1 - v0) * frac
    return anchors[-1][1]

# Ethereum mainnet block estimate (post-Merge, ~12s blocks)
MERGE_BLOCK = 15537394
MERGE_TIME = datetime(2022, 9, 15, 6, 42, 42, tzinfo=timezone.utc)

def block_at(ts):
    delta = (ts - MERGE_TIME).total_seconds()
    return MERGE_BLOCK + int(delta / 12)

# ---------------------------------------------------------------------------
# price curves (WETH / WBTC absolute; wstETH modeled as a ratio to WETH)
# ---------------------------------------------------------------------------

WETH_ANCHORS = [
    (datetime(2026, 1, 1, tzinfo=timezone.utc), 3850),
    (datetime(2026, 1, 12, tzinfo=timezone.utc), 3620),
    (datetime(2026, 1, 18, 6, 0, tzinfo=timezone.utc), 2460),   # acute low #1
    (datetime(2026, 1, 20, tzinfo=timezone.utc), 2740),
    (datetime(2026, 1, 27, tzinfo=timezone.utc), 2540),
    (datetime(2026, 2, 2, 14, 0, tzinfo=timezone.utc), 2080),   # acute low #2
    (datetime(2026, 2, 10, tzinfo=timezone.utc), 2460),
    (datetime(2026, 2, 20, tzinfo=timezone.utc), 2680),
    (datetime(2026, 2, 28, tzinfo=timezone.utc), 2790),
    (datetime(2026, 3, 4, tzinfo=timezone.utc), 2910),
    (datetime(2026, 3, 6, 12, 0, tzinfo=timezone.utc), 2895),
    (datetime(2026, 3, 10, tzinfo=timezone.utc), 2960),
    (datetime(2026, 3, 20, tzinfo=timezone.utc), 3080),
    (datetime(2026, 4, 15, tzinfo=timezone.utc), 3180),
    (datetime(2026, 5, 15, tzinfo=timezone.utc), 3050),
    (datetime(2026, 6, 15, tzinfo=timezone.utc), 3220),
    (datetime(2026, 7, 15, tzinfo=timezone.utc), 3300),
    (datetime(2026, 8, 18, tzinfo=timezone.utc), 3360),
    (datetime(2026, 8, 25, 12, 0, tzinfo=timezone.utc), 3412.50),
]

WBTC_ANCHORS = [
    (datetime(2026, 1, 1, tzinfo=timezone.utc), 98000),
    (datetime(2026, 1, 12, tzinfo=timezone.utc), 93500),
    (datetime(2026, 1, 18, 6, 0, tzinfo=timezone.utc), 68500),
    (datetime(2026, 1, 20, tzinfo=timezone.utc), 74800),
    (datetime(2026, 1, 27, tzinfo=timezone.utc), 71200),
    (datetime(2026, 2, 2, 14, 0, tzinfo=timezone.utc), 61400),
    (datetime(2026, 2, 10, tzinfo=timezone.utc), 68900),
    (datetime(2026, 2, 20, tzinfo=timezone.utc), 74300),
    (datetime(2026, 2, 28, tzinfo=timezone.utc), 77600),
    (datetime(2026, 3, 4, tzinfo=timezone.utc), 80100),
    (datetime(2026, 3, 6, 12, 0, tzinfo=timezone.utc), 79800),
    (datetime(2026, 3, 10, tzinfo=timezone.utc), 81200),
    (datetime(2026, 3, 20, tzinfo=timezone.utc), 83900),
    (datetime(2026, 4, 15, tzinfo=timezone.utc), 86200),
    (datetime(2026, 5, 15, tzinfo=timezone.utc), 83100),
    (datetime(2026, 6, 15, tzinfo=timezone.utc), 87400),
    (datetime(2026, 7, 15, tzinfo=timezone.utc), 89600),
    (datetime(2026, 8, 18, tzinfo=timezone.utc), 90900),
    (datetime(2026, 8, 25, 12, 0, tzinfo=timezone.utc), 91850),
]

# wstETH:WETH ratio -- the March 2026 incident is a de-peg, not an ETH move
RATIO_ANCHORS = [
    (datetime(2026, 1, 1, tzinfo=timezone.utc), 1.145),
    (datetime(2026, 3, 4, tzinfo=timezone.utc), 1.140),
    (datetime(2026, 3, 5, 8, 0, tzinfo=timezone.utc), 1.120),
    (datetime(2026, 3, 5, 20, 0, tzinfo=timezone.utc), 1.040),
    (datetime(2026, 3, 6, 10, 0, tzinfo=timezone.utc), 0.910),  # de-peg trough
    (datetime(2026, 3, 6, 22, 0, tzinfo=timezone.utc), 0.945),
    (datetime(2026, 3, 7, 12, 0, tzinfo=timezone.utc), 1.020),
    (datetime(2026, 3, 8, 12, 0, tzinfo=timezone.utc), 1.075),
    (datetime(2026, 3, 10, tzinfo=timezone.utc), 1.110),
    (datetime(2026, 3, 20, tzinfo=timezone.utc), 1.128),
    (datetime(2026, 8, 25, 12, 0, tzinfo=timezone.utc), 1.1453),
]

def weth_price(ts, noise=0.004):
    return interp(ts, WETH_ANCHORS) * (1 + random.uniform(-noise, noise))

def wbtc_price(ts, noise=0.004):
    return interp(ts, WBTC_ANCHORS) * (1 + random.uniform(-noise, noise))

def wsteth_ratio(ts, noise=0.003):
    return interp(ts, RATIO_ANCHORS) * (1 + random.uniform(-noise, noise))

def wsteth_price(ts, noise=0.004):
    return weth_price(ts, 0.0) * wsteth_ratio(ts, noise)

def price_of(asset, ts):
    if asset == "WETH":
        return weth_price(ts)
    if asset == "WBTC":
        return wbtc_price(ts)
    if asset == "wstETH":
        return wsteth_price(ts)
    # stables: tiny wobble around peg
    base = {"USDC": 1.0, "DAI": 0.999, "USDT": 1.0005}[asset]
    return base * (1 + random.uniform(-0.0015, 0.0015))

GAS_SPIKES = [
    (datetime(2026, 1, 18, 4, 0, tzinfo=timezone.utc), datetime(2026, 1, 18, 14, 0, tzinfo=timezone.utc), 420),
    (datetime(2026, 1, 27, 10, 0, tzinfo=timezone.utc), datetime(2026, 1, 27, 18, 0, tzinfo=timezone.utc), 210),
    (datetime(2026, 2, 2, 10, 0, tzinfo=timezone.utc), datetime(2026, 2, 2, 20, 0, tzinfo=timezone.utc), 340),
    (datetime(2026, 3, 6, 6, 0, tzinfo=timezone.utc), datetime(2026, 3, 6, 20, 0, tzinfo=timezone.utc), 260),
]

def gas_at(ts):
    base = 19 + 9 * math.sin(ts.hour / 24 * 2 * math.pi)
    for start, end, peak in GAS_SPIKES:
        if start <= ts <= end:
            mid = start + (end - start) / 2
            half = (end - start).total_seconds() / 2
            dist = abs((ts - mid).total_seconds()) / half
            factor = max(0.0, 1 - dist)
            base += peak * factor
    return round(max(4.0, base + random.uniform(-3, 3)), 2)

# ---------------------------------------------------------------------------
# liquidator pool -- power law: a handful of bots do most of the work
# ---------------------------------------------------------------------------
LIQUIDATORS = [rand_address() for _ in range(28)]
LIQUIDATOR_WEIGHTS = [34, 27, 21, 16, 11] + [2] * (len(LIQUIDATORS) - 5)

def pick_liquidator():
    return random.choices(LIQUIDATORS, weights=LIQUIDATOR_WEIGHTS, k=1)[0]

def weighted_choice(weights_dict, exclude=None):
    items = [(k, v) for k, v in weights_dict.items() if k != exclude]
    total = sum(v for _, v in items)
    r = random.uniform(0, total)
    upto = 0
    for k, v in items:
        upto += v
        if upto >= r:
            return k
    return items[-1][0]

out = []
def w(line=""):
    out.append(line)

# ===========================================================================
w("-- =============================================================================")
w("-- CASCADE seed data")
w("-- Generated from Formulas doc v2.2 / Section 5 schema")
w("--")
w("-- Table roles (mirrors the schema's own comments):")
w("--   current_prices, loans        -> LIVE snapshot, as of 2026-08-25")
w("--   market_data, gas_oracle      -> rolling 7-day window (2026-08-18..25),")
w("--                                   consistent with their retention policies")
w("--   liquidation_events           -> full historical crash record, no pruning:")
w("--                                     * Jan 12 - Feb 5 2026 broad market crash")
w("--                                     * Mar 5 - Mar 9 2026 wstETH de-peg incident")
w("-- =============================================================================")
w()
w("BEGIN;")
w()

# ---------------------------------------------------------------------------
# current_prices
# ---------------------------------------------------------------------------
w("-- ---------------------------------------------------------------------------")
w("-- current_prices")
w("-- ---------------------------------------------------------------------------")
w("INSERT INTO current_prices (asset, price, volume, updated_at) VALUES")
rows = []
vol_base = {"WETH": 1_450_000_000, "wstETH": 210_000_000, "WBTC": 980_000_000,
            "USDC": 3_100_000_000, "DAI": 340_000_000, "USDT": 4_200_000_000}
for a in ASSETS:
    v = vol_base[a] * random.uniform(0.85, 1.2)
    rows.append(f"    ({esc(a)}, {CURRENT_PRICES[a]}, {v:.2f}, {ts_lit(NOW - timedelta(minutes=random.randint(0,4)))})")
w(",\n".join(rows) + "\nON CONFLICT (asset) DO UPDATE SET price = EXCLUDED.price, volume = EXCLUDED.volume, updated_at = EXCLUDED.updated_at;")
w()

# ---------------------------------------------------------------------------
# loans (live open positions)
# ---------------------------------------------------------------------------
w("-- ---------------------------------------------------------------------------")
w("-- loans (current open positions)")
w("-- ---------------------------------------------------------------------------")

COLLATERAL_WEIGHTS = {"WETH": 0.35, "wstETH": 0.20, "WBTC": 0.20, "USDC": 0.12, "DAI": 0.08, "USDT": 0.05}
DEBT_WEIGHTS = {"USDC": 0.35, "DAI": 0.18, "USDT": 0.15, "WETH": 0.17, "WBTC": 0.10, "wstETH": 0.05}

def amount_for_asset(asset):
    if asset == "WETH":
        return round(random.uniform(0.4, 60), 4)
    if asset == "wstETH":
        return round(random.uniform(0.4, 45), 4)
    if asset == "WBTC":
        return round(random.uniform(0.03, 6), 6)
    return round(random.uniform(400, 650_000), 2)

loan_wallets = [rand_address() for _ in range(230)]
loans = []
for wallet in loan_wallets:
    n_positions = random.choices([1, 2, 3], weights=[68, 26, 6])[0]
    used_pairs = set()
    for _ in range(n_positions):
        collateral = weighted_choice(COLLATERAL_WEIGHTS)
        debt = weighted_choice(DEBT_WEIGHTS, exclude=collateral)
        if (collateral, debt) in used_pairs:
            continue
        used_pairs.add((collateral, debt))

        collateral_amount = amount_for_asset(collateral)
        lt, bonus = ASSET_PARAMS[collateral]
        c_price = CURRENT_PRICES[collateral]
        d_price = CURRENT_PRICES[debt]

        # realistic HF distribution: mostly healthy, a meaningful risky tail
        bucket = random.choices(["risky", "moderate", "safe"], weights=[15, 35, 50])[0]
        if bucket == "risky":
            target_hf = random.uniform(1.02, 1.15)
        elif bucket == "moderate":
            target_hf = random.uniform(1.15, 1.4)
        else:
            target_hf = random.uniform(1.4, 3.2)

        collateral_value = collateral_amount * c_price
        debt_amount = (collateral_value * lt) / (target_hf * d_price)
        if debt_amount <= 0:
            continue
        debt_amount = round(debt_amount, 6 if debt in ("WETH", "wstETH", "WBTC") else 2)

        created_days_ago = random.randint(1, 240)
        created_at = NOW - timedelta(days=created_days_ago, hours=random.randint(0, 23))
        updated_at = NOW - timedelta(hours=random.uniform(0, 72))

        loans.append((wallet, collateral, collateral_amount, debt, debt_amount, lt, bonus, created_at, updated_at))

w(f"-- {len(loans)} open positions across {len(loan_wallets)} wallets")
BATCH = 150
for i in range(0, len(loans), BATCH):
    chunk = loans[i:i+BATCH]
    w("INSERT INTO loans (wallet, collateral_asset, collateral_amount, debt_asset, debt_amount, liquidation_threshold, liquidation_bonus, created_at, updated_at) VALUES")
    rows = []
    for (wallet, collateral, c_amt, debt, d_amt, lt, bonus, cat, uat) in chunk:
        rows.append(f"    ({esc(wallet)}, {esc(collateral)}, {c_amt}, {esc(debt)}, {d_amt}, {lt}, {bonus}, {ts_lit(cat)}, {ts_lit(uat)})")
    w(",\n".join(rows) + "\nON CONFLICT (wallet, collateral_asset, debt_asset) DO NOTHING;")
    w()

# ---------------------------------------------------------------------------
# market_data (rolling 7-day window, 15-min ticks)
# ---------------------------------------------------------------------------
w("-- ---------------------------------------------------------------------------")
w("-- market_data (rolling 7-day window -- matches the 7-day retention policy)")
w("-- ---------------------------------------------------------------------------")
start_md = NOW - timedelta(days=7)
md_rows = []
t = start_md
while t <= NOW:
    for a in ASSETS:
        p = price_of(a, t)
        vol = vol_base[a] * random.uniform(0.03, 0.09)  # per-tick slice of daily volume
        md_rows.append((t, a, round(p, 6), round(vol, 2)))
    t += timedelta(minutes=15)

w(f"-- {len(md_rows)} ticks ({len(ASSETS)} assets x 15-min intervals, 2026-08-18 -> 2026-08-25)")
BATCH = 500
for i in range(0, len(md_rows), BATCH):
    chunk = md_rows[i:i+BATCH]
    w("INSERT INTO market_data (time, asset, price, volume) VALUES")
    rows = [f"    ({ts_lit(t)}, {esc(a)}, {p}, {v})" for (t, a, p, v) in chunk]
    w(",\n".join(rows) + ";")
    w()

# ---------------------------------------------------------------------------
# gas_oracle (rolling 7-day window, 15-min ticks)
# ---------------------------------------------------------------------------
w("-- ---------------------------------------------------------------------------")
w("-- gas_oracle (rolling 7-day window)")
w("-- ---------------------------------------------------------------------------")
go_rows = []
t = start_md
while t <= NOW:
    go_rows.append((t, gas_at(t)))
    t += timedelta(minutes=15)

w(f"-- {len(go_rows)} ticks")
BATCH = 500
for i in range(0, len(go_rows), BATCH):
    chunk = go_rows[i:i+BATCH]
    w("INSERT INTO gas_oracle (time, gas_price_gwei) VALUES")
    rows = [f"    ({ts_lit(t)}, {g})" for (t, g) in chunk]
    w(",\n".join(rows) + ";")
    w()

# ---------------------------------------------------------------------------
# liquidation_events -- Jan-Feb 2026 broad crash
# ---------------------------------------------------------------------------
w("-- ---------------------------------------------------------------------------")
w("-- liquidation_events: Jan-Feb 2026 broad market crash")
w("-- ---------------------------------------------------------------------------")

def sample_time_around(center, spread_hours, window_start, window_end):
    while True:
        ts = center + timedelta(hours=random.gauss(0, spread_hours))
        if window_start <= ts <= window_end:
            return ts

JANFEB_START = datetime(2026, 1, 12, 0, 0, tzinfo=timezone.utc)
JANFEB_END = datetime(2026, 2, 5, 23, 59, tzinfo=timezone.utc)
SPIKE1 = datetime(2026, 1, 18, 9, 0, tzinfo=timezone.utc)
SPIKE2 = datetime(2026, 1, 27, 13, 0, tzinfo=timezone.utc)
SPIKE3 = datetime(2026, 2, 2, 15, 0, tzinfo=timezone.utc)

JF_COLLATERAL_W = {"WETH": 0.45, "WBTC": 0.30, "wstETH": 0.15, "USDC": 0.06, "DAI": 0.04}
JF_DEBT_W = {"USDC": 0.45, "DAI": 0.20, "USDT": 0.15, "WETH": 0.10, "WBTC": 0.10}
ETH_CORRELATED = {"WETH", "wstETH"}

def gen_event(ts, collateral, debt, e_mode_bias):
    c_price = price_of(collateral, ts)
    d_price = price_of(debt, ts)

    if collateral in ("WETH", "wstETH"):
        c_amount = round(random.uniform(1.5, 210), 4)
    elif collateral == "WBTC":
        c_amount = round(random.uniform(0.08, 14), 6)
    else:
        c_amount = round(random.uniform(2000, 380_000), 2)

    debt_notional_usd = c_amount * c_price * random.uniform(0.35, 0.62)  # partial/close-factor liquidation
    d_amount = round(debt_notional_usd / d_price, 6 if debt in ("WETH", "wstETH", "WBTC") else 2)

    e_mode = (collateral in ETH_CORRELATED and debt in ETH_CORRELATED) and (random.random() < e_mode_bias)
    receive_a_token = random.random() < (0.45 if e_mode else 0.32)

    return dict(
        time=ts,
        block_number=block_at(ts),
        tx_hash=rand_txhash(),
        liquidated_user=rand_address(),
        liquidator=pick_liquidator(),
        collateral_asset=collateral,
        collateral_amount=c_amount,
        debt_asset=debt,
        debt_amount=d_amount,
        collateral_price_at_liquidation=round(c_price, 6),
        gas_price_gwei=gas_at(ts),
        receive_a_token=receive_a_token,
        e_mode=e_mode,
    )

janfeb_events = []
N_JANFEB = 460
for _ in range(N_JANFEB):
    bucket = random.choices(["spike1", "spike2", "spike3", "background"], weights=[30, 18, 24, 28])[0]
    if bucket == "spike1":
        ts = sample_time_around(SPIKE1, 2.5, JANFEB_START, JANFEB_END)
    elif bucket == "spike2":
        ts = sample_time_around(SPIKE2, 2.5, JANFEB_START, JANFEB_END)
    elif bucket == "spike3":
        ts = sample_time_around(SPIKE3, 2.5, JANFEB_START, JANFEB_END)
    else:
        span = (JANFEB_END - JANFEB_START).total_seconds()
        ts = JANFEB_START + timedelta(seconds=random.uniform(0, span))

    collateral = weighted_choice(JF_COLLATERAL_W)
    debt = weighted_choice(JF_DEBT_W, exclude=collateral)
    janfeb_events.append(gen_event(ts, collateral, debt, e_mode_bias=0.35))

janfeb_events.sort(key=lambda e: e["time"])

# ---------------------------------------------------------------------------
# liquidation_events -- March 2026 wstETH de-peg incident
# ---------------------------------------------------------------------------
w_events_march_header_note = None

MARCH_START = datetime(2026, 3, 5, 0, 0, tzinfo=timezone.utc)
MARCH_END = datetime(2026, 3, 9, 23, 59, tzinfo=timezone.utc)
MARCH_SPIKE = datetime(2026, 3, 6, 11, 0, tzinfo=timezone.utc)

MARCH_COLLATERAL_W = {"wstETH": 0.85, "WETH": 0.10, "WBTC": 0.05}

march_events = []
N_MARCH = 250
for _ in range(N_MARCH):
    bucket = random.choices(["spike", "background"], weights=[72, 28])[0]
    if bucket == "spike":
        ts = sample_time_around(MARCH_SPIKE, 4.0, MARCH_START, MARCH_END)
    else:
        span = (MARCH_END - MARCH_START).total_seconds()
        ts = MARCH_START + timedelta(seconds=random.uniform(0, span))

    collateral = weighted_choice(MARCH_COLLATERAL_W)
    if collateral == "wstETH":
        debt = weighted_choice({"WETH": 0.72, "USDC": 0.18, "DAI": 0.10})
    elif collateral == "WETH":
        debt = weighted_choice({"USDC": 0.55, "DAI": 0.25, "USDT": 0.20})
    else:
        debt = weighted_choice({"USDC": 0.6, "WETH": 0.4})

    march_events.append(gen_event(ts, collateral, debt, e_mode_bias=0.85))

march_events.sort(key=lambda e: e["time"])

def write_events(events, batch=150):
    BATCHN = batch
    for i in range(0, len(events), BATCHN):
        chunk = events[i:i+BATCHN]
        w("INSERT INTO liquidation_events (time, block_number, tx_hash, liquidated_user, liquidator, collateral_asset, collateral_amount, debt_asset, debt_amount, collateral_price_at_liquidation, gas_price_gwei, receive_a_token, e_mode) VALUES")
        rows = []
        for e in chunk:
            rows.append(
                "    (" + ", ".join([
                    ts_lit(e["time"]),
                    str(e["block_number"]),
                    esc(e["tx_hash"]),
                    esc(e["liquidated_user"]),
                    esc(e["liquidator"]),
                    esc(e["collateral_asset"]),
                    str(e["collateral_amount"]),
                    esc(e["debt_asset"]),
                    str(e["debt_amount"]),
                    str(e["collateral_price_at_liquidation"]),
                    str(e["gas_price_gwei"]),
                    "TRUE" if e["receive_a_token"] else "FALSE",
                    "TRUE" if e["e_mode"] else "FALSE",
                ]) + ")"
            )
        w(",\n".join(rows) + "\nON CONFLICT (time, tx_hash) DO NOTHING;")
        w()

w(f"-- {len(janfeb_events)} liquidation events, 2026-01-12 -> 2026-02-05")
w("-- three intensity clusters: 2026-01-18 (acute), 2026-01-27 (secondary), 2026-02-02 (acute)")
write_events(janfeb_events)

w("-- ---------------------------------------------------------------------------")
w("-- liquidation_events: March 2026 wstETH de-peg incident")
w("-- ---------------------------------------------------------------------------")
w(f"-- {len(march_events)} liquidation events, 2026-03-05 -> 2026-03-09")
w("-- concentrated around the 2026-03-06 de-peg trough; mostly E-Mode wstETH/WETH pairs")
write_events(march_events)

w("COMMIT;")
w()

with open("/home/claude/seed_data.sql", "w") as f:
    f.write("\n".join(out))

print("loans:", len(loans))
print("market_data:", len(md_rows))
print("gas_oracle:", len(go_rows))
print("janfeb liquidation_events:", len(janfeb_events))
print("march liquidation_events:", len(march_events))
print("total liquidation_events:", len(janfeb_events) + len(march_events))