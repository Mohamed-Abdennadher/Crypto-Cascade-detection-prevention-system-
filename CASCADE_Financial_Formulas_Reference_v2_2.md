# CASCADE — Financial & Market Formulas Reference (v2.2)

> **Version:** 2.2  
> **Last Updated:** 2026-08-09  
> **Purpose:** Engineering reference for all mathematical formulas used by the CASCADE agent swarm. No LLM hallucination — every formula here is deterministic. Section 1 and 2 (Aave mechanics) are sourced directly from Aave documentation and on-chain constants. Section 3 (market/trading formulas) is **calibrated heuristics built for this simulation**, not derived from formal market microstructure models (e.g. square-root impact laws, Kyle's lambda) — flagged per-formula below so the distinction is never lost.  
> **Rule:** If it can be done in SQL, do it in SQL. Use Python only for logic SQL cannot express (simulation loops, scoring, agent personality). Ingestion tools (calling external APIs) are owned per-agent — see Section 4 — not a separate service.

---

## Table of Contents

1. [Aave Lending Protocol Formulas](#1-aave-lending-protocol-formulas)
2. [Liquidation Mechanics](#2-liquidation-mechanics)
3. [Market & Trading Formulas](#3-market--trading-formulas)
4. [Agent Tool Specifications](#4-agent-tool-specifications)
   - 4.1 [Oracle Agent Tools](#41-oracle-agent-tools)
   - 4.2 [Undertaker Agent Tools](#42-undertaker-agent-tools)
   - 4.3 [Vulture Population Agent Tools](#43-vulture-population-agent-tools)
   - 4.4 [Whale Watcher Agent Tools](#44-whale-watcher-agent-tools)
   - 4.5 [General Agent Tools](#45-general-agent-tools)
5. [Database Schema & SQL Queries](#5-database-schema--sql-queries)
6. [Constants & Parameters](#6-constants--parameters)
7. [Data Sources & References](#7-data-sources--references)

---

## 1. Aave Lending Protocol Formulas

### 1.1 Health Factor (HF)

```
HF = (Collateral Amount x Collateral Price x Liquidation Threshold) / Debt Amount
```

**Python:**
```python
def health_factor(collateral_amount: float, collateral_price: float,
                  liquidation_threshold: float, debt: float) -> float:
    return (collateral_amount * collateral_price * liquidation_threshold) / debt
```

| Threshold      | Status               |
| ----------------| ----------------------|
| HF > 1.5       | Safe                 |
| 1.0 < HF < 1.5 | Warning              |
| HF < 1.0       | **Liquidatable**     |
| HF < 0.95      | **Full liquidation** |

---

### 1.2 Liquidation Price

```
Liquidation Price = Debt / (Collateral Amount x Liquidation Threshold)
```

**Python:**
```python
def liquidation_price(debt: float, collateral_amount: float,
                      liquidation_threshold: float) -> float:
    return debt / (collateral_amount * liquidation_threshold)
```

---

### 1.3 Distance to Liquidation

```
Distance = (Current Price - Liquidation Price) / Current Price
```

**Python:**
```python
def distance_to_liquidation(current_price: float, liquidation_price: float) -> float:
    return (current_price - liquidation_price) / current_price
```

> **Sign convention (binding across the whole doc):** positive = safe (the value is the fractional buffer left before liquidation), negative = already underwater. This is the *only* distance convention used anywhere in CASCADE — the SQL queries in Sections 4.2 and 5.4 compute the same formula, not an inverted one. Sorting `ORDER BY distance ASC` therefore always puts the most urgent (smallest / most negative) loans first, which is what "death queue" and "sorted by proximity to liquidation" mean throughout this document.

---

### 1.4 Maximum Borrow Capacity

> **Fix:** Borrow capacity and the liquidation trigger are two different Aave parameters, not one. **LTV** caps how much you can borrow; **Liquidation Threshold (LT)** is the higher ratio at which the position becomes liquidatable — the gap between them is the borrower's safety buffer. Using LT for both (as the previous version did) means `max_borrow()` would let someone borrow right up to the point that already flags them as liquidatable, with zero buffer. LT stays reserved for `health_factor()` / `liquidation_price()` / the DB views — never for borrow capacity.

```
Max Borrow = Collateral Amount x Collateral Price x LTV
```

**Python:**
```python
def max_borrow(collateral_amount: float, collateral_price: float,
               ltv: float) -> float:
    return collateral_amount * collateral_price * ltv
```

---

## 2. Liquidation Mechanics

### 2.1 Liquidation Bonus

```
Collateral Seized = Debt Repaid x (1 + Liquidation Bonus)
```

**Python:**
```python
def collateral_seized(debt_repaid: float, liquidation_bonus: float) -> float:
    return debt_repaid * (1 + liquidation_bonus)
```

| Asset | Bonus |
|-------|-------|
| ETH (WETH) | 5% |
| WBTC | 10% |
| USDC/DAI/USDT | 5% |
| Risky altcoins | 10% |

---

### 2.2 Close Factor

| Condition | Close Factor |
|-----------|-------------|
| HF > 0.95 AND position > $2,000 | 50% |
| HF <= 0.95 OR position <= $2,000 | 100% |

**Python:**
```python
def close_factor(health_factor: float, position_value: float,
                 min_position_size: float = 2000) -> float:
    if health_factor <= 0.95 or position_value <= min_position_size:
        return 1.0
    return 0.5
```

---

### 2.3 Liquidator Net Profit

```
Gross Profit = Debt Repaid x Liquidation Bonus
Net Profit = Gross Profit - Gas Cost - Flash Loan Fee - Slippage
```

**Python:**
```python
def liquidator_profit(debt_repaid: float, liquidation_bonus: float,
                      gas_cost_usd: float, flash_loan_fee: float,
                      slippage_usd: float) -> float:
    gross = debt_repaid * liquidation_bonus
    return gross - gas_cost_usd - flash_loan_fee - slippage_usd
```

**Cost Breakdown:**

| Cost | Formula |
|------|---------|
| Gas | `Gas_Units x Gas_Price_Gwei x 1e-9 x ETH_Price` |
| Flash Loan | `Debt x 0.0009` |
| Slippage | Variable (0.1% - 5%) |

---

### 2.4 Flash Loan Liquidation Profit

**Python:**
```python
def flash_loan_liquidation_profit(debt: float, bonus_rate: float = 0.05,
                                  flash_fee_rate: float = 0.0009,
                                  gas_usd: float = 100,
                                  slippage_usd: float = 50) -> float:
    bonus = debt * bonus_rate
    flash_fee = debt * flash_fee_rate
    return bonus - flash_fee - gas_usd - slippage_usd
```

---

### 2.5 Seized Collateral (What Actually Hits the Market)

> **Fix:** The Vulture race sim and General's cascade loop previously used the borrower's *full posted collateral* (`collateral_amount x price`) as the sell-pressure input. A liquidator never receives that — they receive `debt_repaid x (1 + bonus)`, where `debt_repaid` depends on `close_factor()` (partial vs. full liquidation, Section 2.2). Since positions are typically overcollateralized, posted collateral is routinely well above what's actually seized and sold, so using it overstates cascade sell pressure. Use this function everywhere sell-pressure or dump size is computed — never raw `collateral_amount x price`.

```python
def seized_collateral_value(debt: float, health_factor: float, position_value: float,
                             collateral_asset: str) -> float:
    debt_repaid = debt * close_factor(health_factor, position_value)
    bonus_rate = get_bonus_rate(collateral_asset)  # Section 6.1
    return collateral_seized(debt_repaid, bonus_rate)  # Section 2.1 — same formula, not reimplemented
```

---

## 3. Market & Trading Formulas

> **Note on provenance:** 3.1, 3.2, and 3.5–3.6 are standard, established techniques (linear regression, volume ratios, standard deviation, Bollinger Bands). **3.3 and 3.4 (absorption capacity, safe sell limit, price impact) are simplifying assumptions calibrated for this simulation** — the `0.10` impact constant and `2.0` safety multiplier are not derived from a market-impact model in the literature. That's a fine MVP choice; just don't present them in the demo or report as empirically derived.

### 3.1 Price Velocity

```python
import numpy as np
from scipy.stats import linregress

def price_velocity(prices: list[float], times_min: list[float]) -> float:
    """Returns velocity as fractional change per minute."""
    slope, _, _, _, _ = linregress(times_min, prices)
    return slope / prices[-1]
```

---

### 3.2 Volume Ratio

```python
def volume_ratio(current_volume: float, avg_24h_volume: float) -> float:
    return current_volume / avg_24h_volume
```

| Ratio | Meaning |
|-------|---------|
| > 2.0 | High conviction (real panic) |
| 0.8 - 2.0 | Normal volatility |
| < 0.5 | Low volume (possible manipulation) |

---

### 3.3 Market Absorption Capacity

```python
def absorption_capacity(order_book_bids: list[dict], from_price: float) -> float:
    total = 0.0
    for level in order_book_bids:
        if level["price"] <= from_price:
            total += level["price"] * level["volume"]
    return total

def safe_sell_limit(absorption: float, safety_mult: float = 2.0) -> float:
    return absorption / safety_mult
```

---

### 3.4 Price Impact

```python
def estimated_price_impact(sell_size_usd: float, absorption_capacity: float,
                           impact_constant: float = 0.10) -> float:
    if absorption_capacity == 0:
        return 1.0
    return min(1.0, (sell_size_usd / absorption_capacity) * impact_constant)
```

---

### 3.5 Volatility

```python
def volatility(prices: list[float]) -> float:
    return np.std(prices, ddof=1)

def annualized_volatility(daily_prices: list[float]) -> float:
    return np.std(daily_prices) * np.sqrt(365)
```

---

### 3.6 Bollinger Bands

```python
def bollinger_bands(prices: list[float], window: int = 20) -> tuple:
    sma = np.mean(prices[-window:])
    std = np.std(prices[-window:])
    return (sma + 2*std, sma, sma - 2*std)
```

---

## 4. Agent Tool Specifications

### 4.1 Oracle Agent Tools

**Tool 1: `fetch_price_feed`** *(ingestion — Oracle owns this; no other agent calls it)*
- **Input:** `asset`, `resolution`, `lookback_window`
- **Output:** `[{timestamp, price, volume}]`, written to `market_data` and broadcast as `price_update`
- **Source:** CoinGecko `/coins/{id}/market_chart`. Free tier is rate-limited (~10–30 calls/min) — poll every 15–30s, cache, exponential backoff on HTTP 429.
- **Design rule:** Oracle is the *only* agent permitted to call this. Undertaker, Whale Watcher, and General consume price via `price_update` on the blackboard rather than fetching independently — otherwise agents can drift onto slightly different prices a few seconds apart, which breaks the cascade simulation's assumption of one shared price per step.

**Tool 2: `calculate_velocity`**
- **Input:** `prices[]`, `timestamps[]`
- **Output:** `velocity` (%/min)
- **Formula:** Linear regression slope / last price

**Tool 3: `classify_drop`**
- **Input:** `velocity`, `volume_ratio`, `pattern_history[]`
- **Output:** Classification string
- **Logic:**
```python
def classify_drop(velocity: float, volume_ratio: float) -> str:
    if volume_ratio < 0.8 and velocity < -0.03:
        return "manipulation"
    elif volume_ratio > 2.0 and velocity < -0.05:
        return "panic"
    elif abs(velocity) < 0.01:
        return "noise"
    else:
        return "normal_volatility"
```

**Tool 4: `calculate_confidence`**
- **Input:** `current_pattern`, `historical_matches[]`
- **Output:** `confidence` (0.0 - 1.0)
- **Formula:** `correct_predictions / total_matches`

---

### 4.2 Undertaker Agent Tools

**Tool 1: `sync_loan_book`** *(ingestion — Undertaker owns this)*
- **Input:** Market/chain, pagination cursor
- **Output:** Normalized rows upserted into the `loans` table
- **Source:** Aave's AaveKit GraphQL API (`api.v3.aave.com/graphql`). Paginate, map reserve addresses to liquidation threshold/bonus constants (Section 6.1), handle the multi-collateral/multi-debt aggregation caveat (see Section 5.1 note).
- **Cadence:** Every ~5 minutes in live mode — loan positions don't need sub-second freshness the way price does.

**Tool 2: `fetch_liquidation_history`** *(ingestion — Undertaker owns this)*
- **Input:** Block range or date range
- **Output:** Rows into `liquidation_events` (Section 5.3)
- **Source:** `LiquidationCall` event logs on the Aave V3 Pool contract, via subgraph or `getLogs`, chunked by block range to stay under provider result caps, deduped by `tx_hash`.
- **Use case:** Week 6 historical validation — see the scoping note in Section 7.

**Tool 3: `build_death_queue` (SQL)**
- **Input:** Current price
- **Output:** Loans sorted by distance to liquidation
- **SQL:** *(uses the same sign convention as Section 1.3 — was previously inverted, which silently sorted the safest loans first instead of the most urgent ones)*
```sql
SELECT wallet, collateral_amount, debt_amount, liquidation_price,
       (:current_price - liquidation_price) / :current_price AS distance
FROM loans
WHERE liquidation_price >= :current_price * 0.90
ORDER BY distance ASC;
```

**Tool 4: `detect_clusters` (SQL)**
- **Input:** Price radius (default $500)
- **Output:** Clusters of loans sharing similar liquidation prices
- **SQL:** *(reads from the `loan_risk` view, not `loans` directly — see Section 5.1 for why `health_factor` isn't a column on `loans`)*
```sql
SELECT 
    FLOOR(liquidation_price / :radius) * :radius AS trigger_bucket,
    COUNT(*) AS loan_count,
    SUM(collateral_amount * :current_price) AS total_collateral_usd,
    SUM(debt_amount) AS total_debt_usd,
    MAX(collateral_amount * :current_price) AS biggest_loan_usd
FROM loan_risk
WHERE health_factor < 1.15
GROUP BY trigger_bucket
HAVING loan_count > 5
ORDER BY loan_count DESC;
```

**Tool 5: `calculate_health_factor` (Python)**
- **Input:** Loan object, current price
- **Output:** Health factor
- **Formula:** `(Collateral x Price x Threshold) / Debt`

**Tool 6: `sequence_prediction` (Python)**
- **Input:** Death queue, price trajectory
- **Output:** Step-by-step liquidation sequence
- **Logic:** Iterate price levels, collect loans where `liquidation_price >= price_level`

---

### 4.3 Vulture Population Agent Tools

**Tool 1: `generate_traders`**
- **Input:** Population size (default 200)
- **Output:** List of VirtualTrader objects
- **Distributions:**
```python
self.capital = np.random.lognormal(12, 2)      # Power-law wealth
self.aggression = np.random.normal(50, 20)     # 0-100
self.speed = np.random.randint(1, 11)          # 1-10
self.patience = np.random.normal(50, 25)       # 0-100
self.risk_appetite = np.random.normal(0.05, 0.02)  # Min profit margin
```

**Tool 2: `simulate_race`**
- **Input:** Loan, trader population, current price
- **Output:** Winner + sell behavior + `seized_collateral` (what the winner actually receives — see Section 2.5)
- **Note:** `traders` here is expected to already be the gas-viable population returned by `adjust_trader_participation_by_gas` (Tool 6, below), not the full 200-trader pool from `generate_traders`. This tool's own `capital`/`risk_appetite` filters then run on top of that.
- **Logic:**
```python
debt_repaid = loan.debt * close_factor(loan.health_factor, loan.collateral_amount * current_price)
bonus_rate = get_bonus_rate(loan.collateral_asset)
seized_collateral = debt_repaid * (1 + bonus_rate)  # Section 2.5 — what the trader actually gets, not loan.collateral_amount * current_price

capable = [t for t in traders if t.capital >= debt_repaid]
# (seized_collateral - debt_repaid) / debt_repaid reduces algebraically to bonus_rate —
# a trader's margin here IS the bonus, not the loan's overcollateralization ratio
interested = [t for t in capable if bonus_rate >= t.risk_appetite]
winner = max(interested, key=lambda t: t.speed * random.uniform(0.8, 1.0))
```

**Tool 3: `aggregate_behavior`**
- **Input:** Race results for all loans
- **Output:** Distribution of sell behavior
- **Formulas:** *(sums `seized_collateral` from Tool 2 — what liquidators actually received and would sell — not the loans' full posted collateral)*
```python
immediate_dump = sum(r.seized_collateral for r in results if r.sell_time < 5)
fast_dump = sum(r.seized_collateral for r in results if 5 <= r.sell_time < 15)
slow_dump = sum(r.seized_collateral for r in results if r.sell_time >= 15)
total_seized_value = sum(r.seized_collateral for r in results)
immediate_ratio = immediate_dump / total_seized_value
```

**Tool 4: `calculate_cascade_risk_score`**
- **Input:** Immediate ratio
- **Output:** 0-100 score
- **Formula:** `min(100, immediate_ratio * 200)`

**Tool 5: `fetch_gas_oracle`** *(ingestion — Vulture Population owns this)*
- **Input:** None (pulls current network state)
- **Output:** `{gas_price_gwei: float, timestamp: int}`, written to a shared `gas_oracle` cache and broadcast as `gas_update`
- **Source:** Etherscan API (`api.etherscan.io/api?module=gastracker&action=gasoracle&apikey=...`) or any Ethereum RPC `eth_feeHistory`. Free tier on Etherscan is 5 calls/sec — poll every 30s, cache aggressively.
- **Design rule:** Vulture is the *only* agent that calls this. Other agents read `gas_update` from the blackboard. Gas is a shared protocol-level resource, not per-loan data.
- **Impact on simulation:** High gas directly reduces liquidator profitability. When `gas_cost_usd > (debt * bonus_rate * 0.5)`, most traders sit out — this is the "liquidation freeze" threshold that turns a manageable drop into a protocol bankruptcy event.
- **Note:** The raw Etherscan/`eth_feeHistory` response also includes `base_fee_gwei` and `priority_fee_gwei`. Only `gas_price_gwei` is consumed anywhere downstream, so those two fields are dropped at ingestion rather than carried as dead weight on `gas_update`. Re-add them if a future tool needs EIP-1559-aware fee estimation.

**Tool 6: `adjust_trader_participation_by_gas`**
- **Input:** Trader population, loan (debt, collateral_asset), current gas price/ETH price
- **Output:** Filtered trader population (some traders now sit out)
- **Sequencing:** Runs *before* `simulate_race` (Tool 2), as a prefilter — not in parallel with it and not a replacement for it. It first asks "is this loan even worth any bot attempting, given current gas" (via `is_liquidation_profitable`, Section 6.2); only if that gate passes does it then narrow the population by each trader's individual economics. Its output list is what gets passed as the `traders` argument into `simulate_race`, which then applies its own `capital >= debt` and per-trader `risk_appetite` checks on top of that already-narrowed population.
- **Logic:**
```python
def adjust_trader_participation_by_gas(traders, loan, gas_price_gwei, eth_price):
    bonus_rate = get_bonus_rate(loan.collateral_asset)  # Section 6.1 — never hardcode BONUS_WETH
    gas_cost = gas_cost_usd(GAS_UNITS_LIQUIDATION, gas_price_gwei, eth_price)

    # Loan-level gate: if no bot could clear this profitably even under the
    # conservative 2x-gas-buffer rule, nobody bothers — skip the per-trader pass.
    if not is_liquidation_profitable(loan.debt, bonus_rate, gas_price_gwei, eth_price):
        return []

    active = []
    for t in traders:
        gross = loan.debt * bonus_rate
        flash_fee = loan.debt * FLASH_LOAN_FEE
        net = gross - gas_cost - flash_fee
        # Trader only participates if net profit clears their own risk appetite
        if net > loan.debt * t.risk_appetite:
            active.append(t)
    return active
```
- **Note:** This replaces the static `gas_usd=100` assumption in `flash_loan_liquidation_profit`. The Vulture simulation now uses *live* gas costs, making cascade predictions accurate during network congestion — the general failure mode this models is MakerDAO's Black Thursday (March 2020), where a gas spike made keeper auctions unprofitable, liquidations didn't clear, and the protocol accrued bad debt.

---

### 4.4 Whale Watcher Agent Tools

**Tool 1: `fetch_market_depth`** *(ingestion — Whale Watcher owns this)*
- **Input:** Asset pair, venue
- **Output:** Bid/ask ladder, feeds `calculate_absorption_capacity`
- **Source decision:** Liquidated Aave collateral is actually sold through DEX pools (Uniswap/Curve) or liquidator-routed aggregators, not a centralized order book — so **primary source is on-chain DEX liquidity (Uniswap V3 tick data via its subgraph)**, converted into a synthetic bid ladder. CEX order book depth (Binance/Coinbase `/depth`) can be pulled as a secondary comparison source but isn't where Aave liquidations actually clear.
- **Cadence:** ~1 minute — depth doesn't need sub-second freshness for this use case.

**Tool 2: `calculate_absorption_capacity`**
- **Input:** Order book bids (from `fetch_market_depth`), from_price
- **Output:** Total USD absorption
- **Formula:** `Sum(bid_price x bid_volume)` for all bids <= from_price

**Tool 3: `find_air_pocket`**
- **Input:** Order book levels, threshold (default 5%)
- **Output:** Air pocket detection
- **Logic:**
```python
def find_air_pocket(levels: list, threshold: float = 0.05) -> dict:
    for i in range(len(levels) - 1):
        price_drop = (levels[i]["price"] - levels[i+1]["price"]) / levels[i]["price"]
        if price_drop > threshold and levels[i+1]["depth"] < 100000:
            return {"exists": True, "price": levels[i+1]["price"], "drop": price_drop}
    return {"exists": False}
```

**Tool 4: `challenge_vulture_estimate`**
- **Input:** Vulture immediate dump, absorption capacity
- **Output:** Gap analysis
- **Formula:**
```python
gap = vulture_immediate_dump - safe_sell_limit
will_crash = gap > 0
```

---

### 4.5 General Agent Tools

**Tool 1: `run_cascade_simulation`**
- **Input:** Starting price, death sequence, vulture sim, absorption
- **Output:** Full cascade forecast
- **Loop Logic:** *(uses `seized_collateral_value()` from Section 2.5, not raw posted collateral — same fix as the Vulture race sim, applied here since this is the step that actually drives price impact)*
```python
for price_level in death_sequence:
    dead = [l for l in loans if l.liquidation_price >= price_level]
    seized_value = sum(
        seized_collateral_value(l.debt, l.health_factor,
                                 l.collateral_amount * current_price, l.collateral_asset)
        for l in dead
    )
    fast_dump = seized_value * vulture_sim["immediate_ratio"]

    if fast_dump > absorption["safe_sell_limit"]:
        excess = fast_dump - absorption["safe_sell_limit"]
        price_drop = (excess / absorption["total_capacity"]) * 0.10 * starting_price
        current_price -= price_drop

    # NOTE: Simplified linear scan over a precomputed death_sequence. `dead` is
    # re-derived from `price_level`, not from the just-updated `current_price` —
    # if price_drop jumps past an unscheduled level within one step, loans in
    # that gap aren't picked up until the loop reaches them. Production version
    # would re-evaluate the death queue against current_price each iteration
    # (or use a while loop) to capture these secondary liquidations immediately.

    steps.append({...})
```

**Tool 2: `calculate_health_score`**
- **Input:** At-risk count, total loans, immediate dump ratio, absorption stress
- **Output:** 0-100 score
- **Formula:**
```python
score = 100
score -= (at_risk_count / total_loans) * 30
score -= immediate_dump_ratio * 40
score -= absorption_stress * 30
return max(0, min(100, score))
```

**Tool 3: `generate_rescue_plan`**
- **Input:** Cascade forecast, death queue, health score
- **Output:** List of actions
- **Decision Tree:**
```python
if health_score < EMERGENCY_THRESHOLD:  # Section 6.3 — was hardcoded as 50; constant now matches
    actions.append({"action": "pause_liquidations", "duration": 30})

# Gas-based freeze detection: if gas is so high that liquidators won't show up,
# the protocol is in "ghost liquidation" territory — loans are underwater but nobody
# will clear them, leaving bad debt. Emergency liquidity injection becomes critical.
if gas_price_gwei > GAS_GWEI_CRITICAL:
    actions.append({"action": "emergency_liquidity_injection", 
                    "reason": "GAS_TOO_HIGH_LIQUIDATORS_FROZEN"})

if cascade_triggered:
    at_risk = [l for l in death_queue if l.health_factor < ALERT_THRESHOLD_HF]  # Section 6.3 — this is Python, unlike the SQL queries, so it can and now does reference the constant directly
    actions.append({
        "action": "alert_borrowers",
        "targets": at_risk[:50],
        "expected_response_rate": 0.30
    })
```

**Tool 4: `weighted_consensus`**
- **Input:** Agent reports, trust scores
- **Output:** Weighted decision
- **Formula:**
```python
consensus = sum(report.weight * trust_scores[report.sender] for report in reports)
consensus /= sum(trust_scores[report.sender] for report in reports)
```

---

## 5. Database Schema & SQL Queries

### 5.1 Loans Table

> **Fix:** The original schema had `health_factor` as a `STORED` generated column referencing `current_price` — a column that doesn't exist on this table. That fails on `CREATE TABLE` outright. Even with a `current_price` column added, `STORED` generated values only recompute when their own row is written, so `health_factor` would never move as market price ticks. Since price is a shared, constantly-changing value (owned by Oracle, not by any individual loan row), it belongs in its own table joined at query time — not baked into `loans`.

```sql
CREATE TABLE loans (
    id INTEGER PRIMARY KEY,
    wallet TEXT NOT NULL,
    collateral_asset TEXT NOT NULL,      -- "WETH", "WBTC", "USDC"
    collateral_amount REAL NOT NULL,     -- Raw token amount
    debt_asset TEXT NOT NULL,
    debt_amount REAL NOT NULL,           -- In USD or stablecoin units
    liquidation_threshold REAL NOT NULL, -- e.g., 0.80
    liquidation_bonus REAL NOT NULL,     -- e.g., 0.05
    liquidation_price REAL GENERATED ALWAYS AS (
        debt_amount / (collateral_amount * liquidation_threshold)
    ) STORED,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_liquidation_price ON loans(liquidation_price);

-- health_factor lives in a view, joined against the latest price Oracle
-- has ingested into market_data (Section 5.2), not as a column on loans.
CREATE VIEW latest_prices AS
SELECT asset, price
FROM market_data m
WHERE timestamp = (SELECT MAX(timestamp) FROM market_data WHERE asset = m.asset);

CREATE VIEW loan_risk AS
SELECT l.*,
       p.price AS current_price,
       (l.collateral_amount * p.price * l.liquidation_threshold) / l.debt_amount AS health_factor
FROM loans l
JOIN latest_prices p ON p.asset = l.collateral_asset;
```

> **Simplification note:** One row = one collateral asset against one debt asset. Real Aave V3 health factor is computed at the *account* level across all of a wallet's supplied and borrowed reserves. Fine for synthetic/MVP data — worth stating explicitly in the report.

### 5.2 Market Data Table

```sql
CREATE TABLE market_data (
    id INTEGER PRIMARY KEY,
    asset TEXT NOT NULL,
    price REAL NOT NULL,
    volume_24h REAL NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### 5.3 Liquidation Events Table (Historical Validation)

```sql
CREATE TABLE liquidation_events (
    id INTEGER PRIMARY KEY,
    tx_hash TEXT UNIQUE,
    liquidated_user TEXT,
    liquidator TEXT,
    collateral_asset TEXT,
    collateral_amount REAL,
    debt_asset TEXT,
    debt_amount REAL,
    collateral_price_at_liquidation REAL,
    timestamp TIMESTAMP
);
```

### 5.4 Key SQL Queries

**Query 1: All loans at risk (HF < 1.15)** — *reads `loan_risk`, not `loans` (health_factor is a view column, see 5.1)*
```sql
SELECT wallet, collateral_asset, collateral_amount, debt_amount,
       liquidation_price, health_factor
FROM loan_risk
WHERE health_factor < 1.15
ORDER BY health_factor ASC;
```

**Query 2: Death queue (sorted by proximity to liquidation)** *(same sign convention as Section 1.3/4.2 — see fix note there)*
```sql
SELECT wallet, collateral_amount, debt_amount, liquidation_price,
       (:current_price - liquidation_price) / :current_price AS distance
FROM loans
WHERE liquidation_price >= :current_price
ORDER BY distance ASC;
```

**Query 3: Cluster detection** — *reads `loan_risk`, not `loans`*
```sql
SELECT 
    FLOOR(liquidation_price / :bucket_size) * :bucket_size AS trigger_bucket,
    COUNT(*) AS loan_count,
    SUM(collateral_amount * :current_price) AS total_collateral_usd,
    SUM(debt_amount) AS total_debt_usd,
    MAX(collateral_amount * :current_price) AS biggest_loan_usd
FROM loan_risk
WHERE health_factor < 1.15
GROUP BY trigger_bucket
HAVING loan_count > 5
ORDER BY loan_count DESC;
```

**Query 4: Whale loans (>$1M)**
```sql
SELECT wallet, collateral_amount, debt_amount, liquidation_price
FROM loans
WHERE collateral_amount * :current_price > 1000000
ORDER BY collateral_amount * :current_price DESC;
```

**Query 5: Total protocol exposure** — *reads `loan_risk`, not `loans`*
```sql
SELECT 
    SUM(collateral_amount * :current_price) AS total_collateral,
    SUM(debt_amount) AS total_debt,
    COUNT(*) AS total_loans,
    COUNT(CASE WHEN health_factor < 1.15 THEN 1 END) AS at_risk_count
FROM loan_risk;
```

---

## 6. Constants & Parameters

### 6.1 Aave V3 Protocol Constants

```python
# Loan-to-Value (borrow capacity cap — Section 1.4 max_borrow() only)
# Illustrative simulation values, kept 5pp below the matching LT to preserve
# the borrower safety buffer that's the whole point of LTV != LT (Section 1.4).
# Not sourced the way Section 1/2 claims to be — sync_loan_book should overwrite
# these with live per-reserve LTV from the AaveKit API at ingestion, same as
# it already does for LT/bonus (Section 4.2, Tool 1).
LTV_WETH = 0.75
LTV_WBTC = 0.70
LTV_USDC = 0.75
LTV_DAI = 0.75
LTV_USDT = 0.75

# Liquidation Thresholds (liquidation trigger only — health_factor/liquidation_price/DB views)
LT_WETH = 0.80
LT_WBTC = 0.75
LT_USDC = 0.80
LT_DAI = 0.80
LT_USDT = 0.80

# Liquidation Bonuses
BONUS_WETH = 0.05
BONUS_WBTC = 0.10
BONUS_STABLE = 0.05
BONUS_ALTCOIN = 0.10  # "Risky altcoins" row, Section 2.1 — was silently falling through to BONUS_WETH

# Close Factors
CLOSE_FACTOR_PARTIAL = 0.50
CLOSE_FACTOR_FULL = 1.00
MIN_POSITION_SIZE = 2000

# Health Factor Thresholds
HF_LIQUIDATION = 1.0
HF_FULL_LIQUIDATION = 0.95
HF_ALERT = 1.10

# Flash Loan Fee
FLASH_LOAN_FEE = 0.0009  # 0.09%

def get_bonus_rate(collateral_asset: str) -> float:
    """Asset -> liquidation bonus lookup, matching the table in Section 2.1.
    Use this everywhere a liquidation profit is computed — never hardcode
    BONUS_WETH, since scoring a WBTC or altcoin loan (10% bonus) against a 5%
    assumption understates its profitability, which matters most at exactly
    the high-gas margin this is used to evaluate."""
    if collateral_asset == "WETH":
        return BONUS_WETH
    if collateral_asset == "WBTC":
        return BONUS_WBTC
    if collateral_asset in ("USDC", "DAI", "USDT"):
        return BONUS_STABLE
    return BONUS_ALTCOIN  # anything else — "Risky altcoins" row, Section 2.1
```

### 6.2 Gas & Transaction Costs

> **Note on provenance:** `GAS_UNITS_LIQUIDATION` and the Aave-sourced constants in 6.1 come from documented protocol values. `GAS_GWEI_LOW/NORMAL/HIGH/CRITICAL` below are **calibrated heuristics for this simulation, not derived or sourced** — same category as the `0.10` impact constant and `2.0` safety multiplier flagged in Section 3. Fine for the MVP; don't present them as empirically derived.
>
> **Two profitability checks, and how they compose:** `is_liquidation_profitable()` below and `adjust_trader_participation_by_gas()` (Section 4.3, Tool 6) answer different questions and are not interchangeable. `is_liquidation_profitable()` is a cheap, conservative **loan-level gate** — "would any bot plausibly bother" — using a flat 2x-gas buffer. `adjust_trader_participation_by_gas()` is the finer-grained **per-trader pass** that only runs if the gate passes, filtering by each trader's own `risk_appetite` instead of the flat buffer. See Tool 6 for the call sequence.

```python
GAS_UNITS_LIQUIDATION = 150_000

# Gas oracle thresholds (dynamic) — calibrated heuristic, not sourced (see note above)
GAS_GWEI_LOW = 10
GAS_GWEI_NORMAL = 30
GAS_GWEI_HIGH = 100
GAS_GWEI_CRITICAL = 200  # Above this, most flash-loan liquidations become unprofitable

def gas_cost_usd(gas_units: int, gas_price_gwei: float, eth_price: float) -> float:
    return gas_units * (gas_price_gwei * 1e-9) * eth_price

# Liquidator profitability freeze check — loan-level gate, see note above
def is_liquidation_profitable(debt: float, bonus_rate: float, 
                               gas_price_gwei: float, eth_price: float) -> bool:
    gross = debt * bonus_rate
    gas = gas_cost_usd(GAS_UNITS_LIQUIDATION, gas_price_gwei, eth_price)
    flash_fee = debt * FLASH_LOAN_FEE
    # Conservative: need at least 2x gas cost as buffer
    return (gross - gas - flash_fee) > (gas * 2)
```

### 6.3 Agent Parameters

```python
# Oracle
VELOCITY_THRESHOLD = 0.02
VOLUME_SPIKE_THRESHOLD = 1.5
PATTERN_LOOKBACK = 20
PRICE_POLL_INTERVAL_SEC = 20        # fetch_price_feed cadence (CoinGecko free tier)

# Undertaker
CLUSTER_RADIUS_USD = 500
WHALE_THRESHOLD_USD = 1_000_000
ALERT_THRESHOLD_HF = 1.15           # Was 1.05, unused; queries throughout (Section 5.4 Q1/Q3/Q5) hardcode 1.15 — SQL can't reference this constant directly, so keep them in sync by hand if this changes
LOAN_SYNC_INTERVAL_SEC = 300        # sync_loan_book cadence (5 min — positions move slowly)

# Vulture Population
POPULATION_SIZE = 200
AGGRESSION_MEAN = 50
AGGRESSION_STD = 20
MIN_PROFIT_MARGIN = 0.05

# Whale Watcher
SAFETY_MULTIPLIER = 2.0
AIR_POCKET_THRESHOLD = 0.05
DEPTH_POLL_INTERVAL_SEC = 60        # fetch_market_depth cadence

# General
EMERGENCY_THRESHOLD = 50             # Was 70, unused; generate_rescue_plan (Section 4.5) now references this constant directly instead of a hardcoded 50
TRUST_DECAY = 0.95
```

---

## 7. Data Sources & References

| Source | URL | Use | Owning Tool |
|--------|-----|-----|-------------|
| Aave Docs | aave.com/docs | Health factor, liquidation mechanics | — (reference only) |
| Aave AaveKit API | api.v3.aave.com/graphql | Live market/user position data — **verify it actually exposes historical liquidation events before relying on it for Week 6, its docs emphasize current state and transaction building** | Undertaker → `sync_loan_book` |
| The Graph (Network) | `https://gateway.thegraph.com/api/<api-key>/subgraphs/id/<subgraph-id>` — **not** the old `api.thegraph.com/subgraphs/name/...` hosted-service URL, which was shut down June 12, 2024. Requires a Subgraph Studio API key; small free monthly allowance, then paid | On-chain `LiquidationCall` events for historical validation | Undertaker → `fetch_liquidation_history` |
| DeFiLlama | api.llama.fi/protocol/aave-v3 | TVL, protocol metrics | Not currently consumed by any agent tool — optional |
| CoinGecko | api.coingecko.com/api/v3 | Live + historical prices. Free tier rate-limited (~10–30 calls/min) — cache | Oracle → `fetch_price_feed` |
| Uniswap Subgraph | via Graph Network gateway | On-chain DEX pool liquidity, primary market-depth source | Whale Watcher → `fetch_market_depth` |
| Etherscan | etherscan.io | Transaction verification, fallback for `getLogs` if the subgraph is unavailable | Undertaker (fallback) |
| Otomato Calculator | otomato.xyz/tools/liquidation-calculator | Validate math | — (reference only) |

---

## 8. Quick Reference Card

```
+-------------------------------------------------------------+
|  HEALTH FACTOR                                              |
|  HF = (Collateral x Price x Threshold) / Debt              |
|  HF < 1.0  ->  Liquidatable                                 |
|  HF < 0.95 ->  Full liquidation (100% debt)                 |
+-------------------------------------------------------------+
|  LIQUIDATION PRICE                                          |
|  P_liq = Debt / (Collateral x Threshold)                   |
+-------------------------------------------------------------+
|  LIQUIDATOR PROFIT                                          |
|  Net = (Debt x Bonus) - Gas - FlashFee - Slippage          |
+-------------------------------------------------------------+
|  ABSORPTION CAPACITY                                        |
|  Cap = Sum(Bid_Price x Bid_Volume)                         |
|  Safe_Limit = Cap / 2.0                                    |
+-------------------------------------------------------------+
|  PRICE IMPACT                                               |
|  Impact = (Sell_Size / Cap) x 0.10                         |
+-------------------------------------------------------------+
|  HEALTH SCORE                                               |
|  Score = 100 - (Risk*30) - (Dump*40) - (Stress*30)        |
|  Score < 50  ->  EMERGENCY                                  |
+-------------------------------------------------------------+
|  CLUSTER DETECTION (SQL)                                    |
|  GROUP BY FLOOR(liquidation_price / 500) * 500             |
|  HAVING COUNT(*) > 5                                        |
+-------------------------------------------------------------+
```

---

*This document is a living reference. Update constants as Aave governance changes parameters. SQL first, Python second.*