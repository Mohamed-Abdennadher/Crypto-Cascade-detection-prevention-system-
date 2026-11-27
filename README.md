# CASCADE — Autonomous Multi-Agent DeFi Cascade Detection & Prevention System

> **A production-grade, LLM-enhanced multi-agent swarm for real-time detection, analysis, and prevention of liquidation cascades on Aave V3 (and compatible DeFi protocols).**

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Technology Stack](#3-technology-stack)
4. [System Components](#4-system-components)
   - [4.1 Shared Blackboard](#41-shared-blackboard)
   - [4.2 Event Schema](#42-event-schema)
   - [4.3 Agent: Oracle](#43-agent-oracle)
   - [4.4 Agent: Undertaker](#44-agent-undertaker)
   - [4.5 Agent: Vulture](#45-agent-vulture)
   - [4.6 Agent: General (Supervisor)](#46-agent-general-supervisor)
   - [4.7 Base Agent Framework](#47-base-agent-framework)
   - [4.8 LLM Engine — ReAct Loop](#48-llm-engine--react-loop)
5. [Data Layer](#5-data-layer)
6. [API Layer (FastAPI)](#6-api-layer-fastapi)
7. [Financial Domain Logic](#7-financial-domain-logic)
8. [Key Design Patterns](#8-key-design-patterns)
9. [Configuration and Environment](#9-configuration-and-environment)
10. [Running the System](#10-running-the-system)
11. [Project File Map](#11-project-file-map)

---

## 1. Project Overview

**CASCADE** is a multi-agent AI system that monitors DeFi lending protocols (modelled after **Aave V3**) for signs of imminent liquidation cascades — the self-reinforcing feedback loop where falling asset prices trigger mass liquidations, whose sell pressure further depresses prices, triggering yet more liquidations.

The system combines three layers:

- **Deterministic financial mathematics** (health factors, liquidation prices, cascade risk scores) as the ground-truth analytical layer.
- **LLM-driven reasoning** (via NVIDIA NIM / OpenRouter / Groq) as the interpretive and communication layer — agents reason in natural language about what the numbers mean and publish structured conclusions to the swarm.
- **Blackboard-based multi-agent coordination** — a shared in-memory event log where agents post findings, challenge each other's conclusions, and collaboratively reach verdicts under a supervisor.

**Core problem addressed:** Liquidation cascades are a systemic DeFi risk that unfolds in minutes. CASCADE detects the early-warning signatures (price velocity, volume anomalies, health factor distributions, liquidator bot behavior) fast enough for operators to act — or for automated countermeasures (rescue plans) to be triggered.

---

## 2. High-Level Architecture

```
+-------------------------------------------------------------------------+
|                     CASCADE MULTI-AGENT SWARM                           |
|                                                                         |
|  +---------+  market   +------------------------------------------+   |
|  | KuCoin  | -ticks--> |           BLACKBOARD (bus)               |   |
|  |CoinGecko|           |  Append-only event log, global seq       |   |
|  | Aave V3 |           |  Thread lifecycle enforcement            |   |
|  | GraphQL |           |  Synchronous push to all subscribers     |   |
|  +---------+           +------+------------------+----------------+   |
|                               |                  |                     |
|            +------------------+                  +-----------------+   |
|            v                                                       v   |
|  +--------------+ alert  +--------------+ report  +-----------+       |
|  |   ORACLE     |------->|  UNDERTAKER  |-------->|  GENERAL  |       |
|  | (market      |        | (loan risk   |         |  (Boss /  |       |
|  |  watcher)    |        |  analyst)    |         | Supervisor)|       |
|  +--------------+        +--------------+         +-----------+       |
|                                  |                      ^             |
|  +--------------+ report         |                      |             |
|  |   VULTURE    |----------------+                      |             |
|  | (liquidator  |                                       |             |
|  |  sim 200bot) |---------------------------------------+             |
|  +--------------+                                                     |
|                                                                         |
|  +---------------------------------------------------------------------+|
|  |  FastAPI  (HTTP REST + SSE + WebSocket)                             ||
|  |  /api/stream/blackboard  /api/stream/agent/{name}  /ws/chat        ||
|  +---------------------------------------------------------------------+|
|                              |                                          |
|                 +------------v-----------+                              |
|                 |  Web Dashboard (SPA)   |                              |
|                 |  HTML + JS + CSS       |                              |
|                 +------------------------+                              |
+-------------------------------------------------------------------------+
                              |
                              v
            +----------------------------------+
            |  PostgreSQL 16 + TimescaleDB     |
            |  loans / current_prices /        |
            |  market_data / gas_oracle /      |
            |  liquidation_events (hypertable) |
            +----------------------------------+
```

**Two launch modes:**

| Mode | Command | Description |
|------|---------|-------------|
| `api` | `python main.py --mode api` | FastAPI server + swarm auto-started. Dashboard at `http://localhost:8000`. |
| `swarm` | `python main.py --mode swarm` | Headless CLI swarm for debugging / integration testing. |

---

## 3. Technology Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| Language | Python | >= 3.13 |
| Async runtime | asyncio | stdlib |
| Web framework | FastAPI | >= 0.141.1 |
| HTTP server | Uvicorn | >= 0.52.1 |
| HTTP client (async) | httpx | >= 0.28.1 |
| HTTP client (sync) | requests | >= 2.31 |
| Agent orchestration | LangGraph | >= 1.2.10 |
| Numerical computing | NumPy | >= 1.24 |
| Data manipulation | Pandas | >= 3.0.5 |
| Statistical analysis | SciPy | >= 1.11 |
| Database driver | psycopg2 | >= 2.9.12 |
| Database | PostgreSQL 16 + TimescaleDB 2.26.1 | Docker |
| Environment config | python-dotenv | >= 1.0.0 |
| LLM providers | NVIDIA NIM, OpenRouter, Groq | OpenAI-compatible API |
| Data validation | Pydantic v2 | via FastAPI |
| Package manager | uv / pip | — |
| Frontend | Vanilla HTML5 + JS + CSS | — |
| Infrastructure | Docker Compose | — |

---

## 4. System Components

### 4.1 Shared Blackboard

**File:** `app/src/blackboard.py`

The `Blackboard` class is the **single shared communication medium** for all agents — a process-wide singleton exposed as `bus = Blackboard()`.

**Architecture:**
- **Append-only log** (`List[Event]`) with global monotonic sequence numbers (`seq`) as the authoritative ordering signal.
- **Synchronous push model** — when any agent calls `bus.publish(...)`, every registered subscriber's `on_publish(event)` is called immediately and synchronously in the same calling thread.
- **Thread lifecycle enforcement** at publish time:
  - Only `general` and `system` may publish `close_case` or `final_summary` topics.
  - Acts `SUPPORT`, `CHALLENGE`, `QUESTION`, `ACK`, `WITHDRAW` must supply `replies_to` (parent event ID).
  - `ALERT` and `PROPOSE` open new threads; `INFORM` is exempt from all thread rules.
- **Deduplication guard** — same-tick, same-sender, same-message events are suppressed to prevent alert storms.
- **Price provenance check** — warns when the price in `metrics` diverges >5% from any price mentioned in the prose `message`.
- **Discussion log** — every event is appended to `logs/blackboard.log` in structured human-readable format.

**Key methods:**

| Method | Description |
|--------|-------------|
| `publish(act, topic, message, sender, tick, urgency, interact, metrics, thread_id, entity_id)` | Creates, validates, and distributes an immutable `Event` |
| `subscribe(callback: Callable[[Event], None])` | Registers a synchronous push subscriber; all agents call this in `__init__` |
| `get_thread_events(thread_id)` | All events on a thread sorted by `seq` |
| `get_event(event_id)` | UUID lookup |

---

### 4.2 Event Schema

**File:** `app/src/events.py`

All inter-agent messages are **immutable frozen dataclasses**:

```python
@dataclass(frozen=True)
class Event:
    id: str                   # UUID4 — blackboard-generated
    thread_id: str            # Case thread grouping
    seq: int                  # Global monotonic counter — authoritative ordering
    tick: int                 # Simulation tick (informational)
    sender: str               # "oracle" | "undertaker" | "vulture" | "general" | "user"
    act: Act                  # Speech act enum
    topic: str                # Domain routing label for cheap subscriber filtering
    urgency: Urgency          # LOW | NORMAL | HIGH | CRITICAL
    interact: Interaction     # replies_to + to fields
    message: str              # LLM-authored prose
    metrics: Dict             # Structured numerical payload
    entity_id: Optional[str]
    computed_at_tick: Optional[int]
    price_tick: Optional[int] # Tick when price data was generated
```

**Act taxonomy (speech acts):**

| Act | Role | Thread Rule |
|-----|------|-------------|
| `INFORM` | Routine broadcast / status update | Exempt from thread rules |
| `ALERT` | Starts a crisis case thread | Opens a new thread |
| `PROPOSE` | Proposes an action or rescue plan | Opens a new thread |
| `SUPPORT` | Agrees with a peer's finding | Requires `replies_to` |
| `CHALLENGE` | Disputes a peer's finding | Requires `replies_to` |
| `QUESTION` | Requests clarification | Requires `replies_to` |
| `ACK` | Acknowledgement | Requires `replies_to` |
| `WITHDRAW` | Retracts a previous statement | Requires `replies_to` |

**Urgency to classification severity mapping:**

| Urgency | Oracle Classifications |
|---------|----------------------|
| `CRITICAL` | cascade, panic |
| `HIGH` | manipulation |
| `NORMAL` | slow_bleed, recovery |
| `LOW` | flat, normal_volatility |

---

### 4.3 Agent: Oracle

**Files:** `app/src/agents/oracle.py` · `app/src/tools/processing/oracle_tools.py` · `app/src/tools/ingestion/`

**Role:** Market intelligence and price-direction prediction. The **only** agent permitted to ingest raw price data.

**Operating modes:**
- `live` — Polls **KuCoin** (klines, trades) and **CoinGecko** (macro/price) via real HTTP.
- `mock` — Reads from a local mock API server (`db/mock_oracle_data_api.py`) seeded with the Oct 2025 SOL flash crash dataset.

**Tick loop (configurable, default 10 s):**
1. Ingests price tick from `OracleIngestor` (KuCoin klines + CoinGecko price).
2. Runs `OracleCalculator.compute(price, volume, klines)` — deterministic math only.
3. Calls LLM with computed metrics for narrative generation.
4. Publishes findings to the blackboard.

**OracleCalculator — stateful metrics engine (`oracle_tools.py`):**

| Computed Metric | Algorithm |
|----------------|-----------|
| `velocity` | Linear regression slope over `FAST_WINDOW=3` ticks on log-price |
| `slow_velocity` | Same over `SLOW_WINDOW=8` ticks |
| `acceleration` | Delta-velocity between fast and slow windows |
| `volume_ratio` | Current volume / rolling median baseline (`BASELINE_WINDOW=20`) |
| `volume_baseline` | Frozen during crisis regimes to prevent self-distortion |
| `air_pocket` | Wick detection: `(high-low)/open > WICK_RANGE_PCT` AND `body/range < WICK_BODY_RATIO_MAX` |
| `bleed_cum_return` | Cumulative log-return over `BLEED_WINDOW=5` bars |
| `bleed_down_ratio` | Fraction of bars that were down in the bleed window |
| `divergence_pct` | `(KuCoin_price - CoinGecko_price) / CoinGecko_price` — manipulation signal |

**Market regime classification state machine:**

```
flat / normal_volatility
    +-- slow_bleed    : cum_return < -1.2% over 5 bars AND >60% down bars
    +-- panic         : sharp move confirmed over SHARP_CONFIRM_TICKS=2 bars
    +-- manipulation  : sharp move + low volume ratio (< VOLUME_RATIO_LOW = 0.7)
    +-- cascade       : highest severity -> triggers CRITICAL alert

panic / manipulation  -->  recovery         (retrace >= 15% of drawdown, 1 confirm tick)
recovery              -->  normal_volatility (3 calm confirm ticks, price within 3% of anchor)
```

**LLM tools registered for Oracle:**

| Tool | Purpose |
|------|---------|
| `get_market_snapshot` | Full `OracleCalculator` state serialised as JSON |
| `get_price_history` | Recent price/volume tuples from DB |
| `compute_price_velocity` | Linear regression on price history |
| `check_cross_exchange_divergence` | KuCoin vs CoinGecko comparison |
| `adopt_regime` | Finalise regime classification with LLM reasoning |
| `publish_to_blackboard` | Post Oracle alert/inform event to swarm |

**Case lifecycle gatekeeper:** Oracle is the only agent that publishes `case_open` or `case_reopen`. All other agents remain in `case_closed` idle mode until Oracle activates them. When price breaks the General's `reopen_trigger_price` threshold, Oracle publishes `case_reopen`.

---

### 4.4 Agent: Undertaker

**Files:** `app/src/agents/undertaker.py` · `app/src/tools/processing/undertaker_tools.py` · `app/src/tools/ingestion/sync_loan_book.py`

**Role:** DeFi loan book risk analyst. Tracks positions, computes health factors, ranks liquidation proximity, detects whale clusters, and predicts liquidation waterfalls.

**Triggered by:** `case_open`, `pattern_alert`, `case_reopen`, `whale_spotted`, `question`, `challenge`, `user_query`, `regime_shift`.

**UndertakerCalculator tool suite:**

| Tool | Algorithm | Key Outputs |
|------|-----------|-------------|
| `get_risk_summary(asset, price)` | Queries `loan_risk` view; computes HF, counts at-risk loans, aggregates dump volume | `loans_at_risk`, `loans_liquidatable`, `total_collateral_at_risk_usd`, `estimated_liquidation_dump_usd`, `min_health_factor`, `closest_liquidation_price` |
| `build_death_queue(asset, price)` | Ranks loans by liquidation proximity (HF < 1.15); whale privacy masking applied | Ordered list of at-risk positions |
| `detect_clusters(asset, price)` | Groups loans within `CLUSTER_RADIUS_USD = $500` of each other's liquidation prices | Cluster count, largest cluster size and USD value |
| `predict_liquidation_sequence(asset, price, price_drop_pct)` | Waterfall simulation: iterates price drops, triggers loans crossing HF=1.0, accumulates dump, feeds into next step | Multi-step cascade prediction |
| `get_liquidation_waterfall(...)` | Higher-level wrapper over `predict_liquidation_sequence` | Simplified waterfall dict for LLM |
| `get_gas_impact(gas_gwei, eth_price)` | Applies `is_liquidation_profitable()` against current gas | Boolean freeze detection |

**Wallet privacy rule:**
- `collateral_usd >= $1,000,000` (WHALE_THRESHOLD_USD) → full wallet address revealed for systemic risk tracking.
- Below threshold → `0x1234...abcd` masked.

**2-tier data resilience:** When `DATABASE_URL` is absent or the DB returns no data, `UndertakerCalculator` falls back to `_generate_dynamic_synthetic_loans()` — a deterministic generator (seeded by asset name) producing 8 realistic position profiles at varying LTVs. Every output includes `data_source: "db" | "synthetic"`.

**Loan book sync:** `sync_loan_book.py` fetches live positions from **Aave V3 GraphQL** (`api.v3.aave.com/graphql`) using cursor-based paginated `marketPositions` queries, then upserts into `loans` via `ON CONFLICT (wallet, collateral_asset, debt_asset) DO UPDATE`.

---

### 4.5 Agent: Vulture

**Files:** `app/src/agents/vulture.py` · `app/src/tools/processing/vulture_tools.py`

**Role:** Liquidation bot swarm simulator. Models the predator ecosystem of **200 competing autonomous liquidation bots** to predict how much collateral will be dumped, how fast, and whether gas prices will freeze liquidator activity.

**Triggered by:** `liquidation_risk`, `cluster_alert`, `whale_spotted`, `specialist_query`, `loan_rescue_proposal`, `rescue_validation`.

**VirtualTrader population model — 5 statistically-drawn parameters per bot:**

| Parameter | Distribution | Range | Meaning |
|-----------|-------------|-------|---------|
| `capital` | Lognormal(mu=12, sigma=2) | $10k–$50M+ | Power-law wealth (realistic bot ecosystem) |
| `aggression` | Normal(50, 20) clipped [0,100] | 0–100 | Gas bidding intensity |
| `speed` | Uniform(1, 10) | 1–10 | Mempool execution speed / node latency |
| `patience` | Normal(50, 25) clipped [0,100] | 0–100 | Propensity to TWAP vs. instant dump |
| `risk_appetite` | Normal(0.05, 0.02) clipped [0.01,0.20] | 1%–20% | Minimum required profit margin |

**Simulation pipeline:**
1. `generate_traders(population_size=200, seed=42)` — deterministic, reproducible population.
2. `_filter_by_gas(gas_gwei, eth_price)` — removes bots whose `risk_appetite` is eaten by gas cost. Models the **MakerDAO Black Thursday freeze** (March 2020).
3. `simulate_race(loan, active_traders)` — competitive race per loan; winner executes; sell timing drawn from `patience` distribution.
4. Sell timing bucketed: **Immediate** (< 5t) — instant dump; **Fast** (5–15t) — TWAP; **Slow** (>= 15t) — patient.
5. `cascade_risk_score = min(100, immediate_ratio * 200)`.

**Gas freeze detection:** When gas costs exceed the profitable threshold for >50% of bots → `gas_freeze_detected = True`.

**Key LLM tools:**

| Tool | Description |
|------|-------------|
| `run_vulture_simulation` | Full population simulation for a given loan book snapshot |
| `get_cascade_risk_score` | Returns the 0–100 cascade risk score |
| `check_gas_freeze` | Checks if current gas prices freeze liquidators |
| `get_population_stats` | Bot population summary statistics |
| `publish_to_blackboard` | Posts vulture findings to swarm |

---

### 4.6 Agent: General (Supervisor)

**File:** `app/src/agents/general.py`

**Role:** Supervisory coordinator. Does **not** own market data or loan data directly. Instead it:
- Watches the blackboard for specialist reports.
- Assigns and decays **trust scores** to peer agents.
- Resolves contradictions between specialists.
- Issues operator-facing cascade forecasts, rescue plans, and final verdicts.
- Is the **only agent authorised** to close a case (`close_case`, `final_summary` topics).

**Trust score system:**
- All agents start at `trust = 1.00`.
- Adjusted based on report internal consistency and prediction validation.
- Decay factor: `TRUST_DECAY = 0.95` applied over time.
- Emergency threshold: if swarm health < `EMERGENCY_THRESHOLD = 50` → escalate urgency.

**Case lifecycle:**
```
[Oracle: case_open / case_reopen]
        |
[Undertaker + Vulture publish specialist reports]
        |
[General: synthesises -> cascade_risk + health_score + rescue_plan tools]
        |
[General: publishes final_verdict (close_case or cascade_forecast)]
        |
[All agents -> case_closed idle mode]
        |
[Oracle monitors -> if price breaks reopen_trigger_price -> case_reopen]
```

**General's LLM tools:**

| Tool | Description |
|------|-------------|
| `compute_swarm_health` | Aggregates specialist reports into a 0–100 health score |
| `generate_cascade_forecast` | Synthesises cascade probability and expected price impact |
| `generate_rescue_plan` | Proposes operator actions (raise LTV caps, pause protocol, inject liquidity) |
| `assign_trust_score` | Updates trust weights for a specific specialist |
| `close_case` | Issues final verdict and locks the case |
| `publish_to_blackboard` | Posts verdict to swarm |

**General's trigger topics:** `case_open`, `liquidation_risk`, `simulation_report`, `pattern_alert`, `specialist_query`, `case_reopen`, `user_query`, `question`.

---

### 4.7 Base Agent Framework

**File:** `app/src/agents/base_agent.py`

All four agents inherit from `BaseAgent`, which provides:

**Zero-cost relevance filtering (`is_relevant(event)`):**
Pure-Python synchronous gate that runs before any LLM call. Checks in strict order:
1. Never react to own messages (anti-loop guard).
2. Direct `@tag` or `interact.to` address → always wake.
3. Explicit recipient filter check.
4. **Case closed guard** — non-Oracle agents are silenced when no crisis is active.
5. Untagged user broadcast → keyword domain match only.
6. Pipeline topic match (`trigger_topics` set).
7. HIGH/CRITICAL peer message → keyword match (fallback).

**Event coalescing (`_pending: Dict[thread_id, Event]`):**
Each thread has exactly one pending slot. A new relevant event overwrites the older one, so the LLM always reasons on the latest state rather than a stale snapshot.

**Priority queue (`pop_next_pending_event()`):**
Selects the thread with the highest urgency event. Ties broken by global `seq`.

**Thread memory formatting (`format_thread_for_llm()`):**
Packs the last 6 events on a thread into a compact, cost-optimised `user` message — key metrics inline, context-aware instructions (first report vs. refresh, direct query vs. broadcast).

**Single-flight guard (`_thinking`):**
Boolean flag preventing concurrent LLM executions for the same agent. Set while the ReAct loop runs; cleared in a `finally` block.

**LLM timeout handling:**
Dynamic timeout: `max(360s, max_loops × LLM_TIMEOUT + 60s)`. On timeout, `after_llm_loop()` publishes a deterministic fallback response from the calculator.

**Anti-reasoning-leak filters:**
`REASONING_LEAK_PHRASES`, `FORBIDDEN_LEAK_PATTERNS`, and `_COT_LEAK_PATTERNS` detect and strip chain-of-thought scratchpad before any blackboard publication — a critical safety guard for reasoning models like DeepSeek-R1 that embed deliberation in their text output.

**State synchronisation (`sync_state_from_event()`):**
Passively updates agent-local state (`current_price`, `tick`, `case_closed`) from passing events without triggering an LLM loop.

---

### 4.8 LLM Engine — ReAct Loop

**File:** `app/src/agents/llm_engine.py`

`LLMEngine` implements a **ReAct (Reason + Act)** agentic loop compatible with any OpenAI-API-compatible LLM provider.

**ReAct loop (`run_loop()`) — up to `max_loops=3` iterations:**
```
1. [REASON]  Call LLM API -> get model output
2.           Extract thoughts (reasoning_content / <think>...</think> tags)
3. [ACT]     If tool_calls present -> execute each tool
             - Tool results appended as "tool" role messages
             - publish_to_blackboard -> outcome["published"] = True -> break
4.           If no tool calls -> record content -> break
5.           If last iteration and not published -> force publish_to_blackboard
```

**Multi-provider compatibility:**

| Provider | Detection | Special Handling |
|----------|-----------|-----------------|
| NVIDIA NIM | `"integrate.api.nvidia.com"` in `base_url` | Adds `top_p=0.95`, `reasoning_budget` |
| DeepSeek-R1 | `"r1"` or `"reasoning"` in model name | Extracts `reasoning_content` field |
| Anthropic (via OpenRouter) | `"thinking"` in message | Extracts `thinking.text` block |
| All providers | `<think>...</think>` tags in content | Strips tags, captures as thoughts |

**Pseudo-tool call recovery:**
Some models (e.g., `nemotron-3-nano-30b`) emit tool calls as plain-text JSON inside `content`. The engine parses top-level JSON objects, matches their `name` against the `tool_map`, and executes them as real tool calls.

**HTTP error healing (auto-retry, up to 3 attempts):**
- `429 Rate Limit` → exponential backoff with jitter.
- `400 Bad Request` → strips unsupported fields (`reasoning_budget`, `top_p`, `tool_choice`) and retries.

**Tool result caching:** Results cached per `(function_name, arguments)` within a single ReAct loop. Cache cleared between ticks.

**ReAct trace logging (`_log_react_trace()`):** After every loop, renders a 78-column Unicode box-drawing trace to the agent log — stimulus, context, per-iteration thoughts, tool calls and results, final decision/publication status.

---

## 5. Data Layer

### 5.1 Database Schema (`db/cascade_schema.sql`)

Docker image: `timescale/timescaledb:2.26.1-pg16`, port-mapped to `5433:5432`.

| Table / View | Type | Purpose |
|-------------|------|---------|
| `loans` | Regular table | Open lending positions: wallet, collateral, debt, LT, bonus. Generated column `liquidation_price` |
| `current_prices` | Regular table | Hot-read price cache — Oracle upserts on every tick |
| `market_data` | TimescaleDB Hypertable | Time-series price/volume history — 7-day retention |
| `gas_oracle` | TimescaleDB Hypertable | Gas price history — 7-day retention |
| `liquidation_events` | TimescaleDB Hypertable | Historical Aave liquidation events — **no retention** (permanent validation dataset) |
| `loan_risk` | View | `LEFT JOIN loans + current_prices` → computes `health_factor` at query time |
| `latest_gas` | View | Latest gas price row |

**`loan_risk` view — the primary query surface for Undertaker:**
```sql
SELECT l.*, p.price AS current_price,
  (l.collateral_amount * p.price * l.liquidation_threshold)
  / NULLIF(l.debt_amount, 0) AS health_factor
FROM loans l
LEFT JOIN current_prices p ON p.asset = l.collateral_asset;
```
`LEFT JOIN` (not `INNER JOIN`) ensures loans with missing price data surface as `health_factor = NULL` rather than silently disappearing. `NULLIF` guards against division-by-zero.

**`loans.liquidation_price` generated column:**
```sql
liquidation_price DOUBLE PRECISION GENERATED ALWAYS AS (
    debt_amount / NULLIF(collateral_amount * liquidation_threshold, 0)
) STORED
```

**DB connection pool (`db/db_setup.py`):** `ThreadedConnectionPool(minconn=1, maxconn=10)` with double-checked locking for thread-safe lazy init. Startup retry loop (5 attempts, 2 s delay) handles Docker healthcheck timing.

**`liquidation_events` extended columns for validation:**
- `block_number` — canonical on-chain ordering key for pagination/deduplication.
- `gas_price_gwei` — validates gas-freeze model against real historical data.
- `receive_a_token` — if True, liquidator kept aTokens (no open-market sell → no price impact).
- `e_mode` — E-Mode positions use different thresholds and bonuses.

---

### 5.2 Data Ingestion Tools

| File | Source | Frequency | Data |
|------|--------|-----------|------|
| `fetch_price_feed.py` | CoinGecko `/coins/{id}/market_chart` | Every 20 s | Price, volume — upserts `current_prices`, appends latest point to `market_data` |
| `fetch_market_depth.py` | KuCoin L2 order book | Configurable | Bid/ask depth — market microstructure |
| `fetch_gas_oracle.py` | Gas API / mock | Configurable | Gas price in Gwei — appended to `gas_oracle` |
| `oracle_ingestor.py` | KuCoin klines + trades + CoinGecko | Per Oracle tick | Aggregated ingestion pipeline |
| `sync_loan_book.py` | Aave V3 GraphQL (`api.v3.aave.com/graphql`) | Every 300 s | Full position sync with cursor-based pagination |

**`market_recorder.py`** (standalone utility): Multi-source parallel recorder — orderbook (30 s), trades (20 s), klines (5 m), on-chain stats (6 h), CoinGecko macro (1 h). Writes per-source append-only CSVs under `./market_data/` for training dataset construction.

---

### 5.3 Processing Tools

**Oracle Tools (`oracle_tools.py`):**
- `OracleCalculator` — stateful regime classifier with velocity regression, volume baseline freezing, bleed detection, air-pocket (wick) detection, and the full panic/manipulation/cascade/recovery state machine.
- `Prediction` dataclass — issued/pending price direction predictions with tick provenance.
- Severity ordering: `{"normal_volatility": 1, "slow_bleed": 2, "recovery": 2, "panic": 3, "manipulation": 3, "cascade": 4}`.

**Undertaker Tools (`undertaker_tools.py`):**
- `UndertakerCalculator` — wraps all DB queries and synthetic fallback logic.
- Health factor: `HF = (collateral_amount × price × liquidation_threshold) / debt_amount`
- Seized collateral: `seized = debt × close_factor × (1 + bonus_rate)`
- `mask_wallet_address()` — privacy-preserving masking for retail (<$1 M) positions.

**Vulture Tools (`vulture_tools.py`):**
- `VultureCalculator` — full population simulation engine.
- `VirtualTrader` dataclass — bot profile (capital, aggression, speed, patience, risk_appetite).
- `RaceResult` dataclass — competition outcome per loan (winner, sell_time, sell_category: immediate / fast / slow / unliquidated).

---

## 6. API Layer (FastAPI)

**File:** `app/api/main.py` | **Base URL:** `http://localhost:8000` | **Swagger UI:** `http://localhost:8000/docs`

### 6.1 REST Endpoints

| Route | Method | Description |
|-------|--------|-------------|
| `/` | GET | Serves the real-time dashboard (`index.html`) |
| `/api/health` | GET | Swarm health — `is_running`, `active_agents` |
| `/api/agents` | GET | All agent state snapshots (`AgentStateOut`) |
| `/api/agents/{name}` | GET | Single agent state |
| `/api/blackboard` | GET | Full blackboard log (paginated) |
| `/api/blackboard/threads` | GET | Thread summaries (`ThreadSummaryOut`) |
| `/api/verdicts` | GET | Historical verdict list |
| `/api/verdicts/latest` | GET | Latest General verdict |
| `/api/chat` | POST | Inject user message to swarm via REST |
| `/api/swarm/start` | POST | Start swarm with `SwarmConfigIn` payload |
| `/api/swarm/stop` | POST | Graceful swarm shutdown |
| `/api/swarm/status` | GET | Swarm status (`SwarmStatusOut`) |

### 6.2 Server-Sent Events (SSE)

| Endpoint | Description |
|----------|-------------|
| `/api/stream/blackboard` | All blackboard events in real time |
| `/api/stream/agent/{name}` | Single-agent event stream |
| `/api/stream/verdicts` | Only General verdict events |

Each SSE stream uses an `asyncio.Queue(maxsize=500)` per subscriber, populated by the blackboard's synchronous `_on_blackboard_event` callback.

### 6.3 WebSocket Full-Duplex Chat

**Endpoint:** `ws://localhost:8000/ws/chat`

- **On connect:** sends `init` payload — current swarm status, all agent state snapshots, latest verdict.
- **Client → Server:** JSON `{"type": "chat", "message": "..."}` → published to blackboard as a `user` event.
- **Server → Client:** all blackboard events streamed in real time.
- **Ping/pong:** `{"type": "ping"}` → `{"type": "pong"}`.

### 6.4 StreamManager (`app/api/stream_manager.py`)

Singleton that:
- Manages per-subscriber `asyncio.Queue` sets for blackboard, per-agent, verdict, and unified streams.
- Subscribes to `bus` and fans out all events to registered queues.
- Captures General verdicts (`close_case`, `final_summary`, `cascade_forecast`, `verdict` topics) into `verdicts_history`.
- Orchestrates swarm lifecycle: `start_swarm()`, `stop_swarm()`, tracks `is_running` and `uptime_seconds`.
- `inject_user_message(UserMessageIn)` — publishes a `user` event; optionally targets a specific agent via `@mention` parsing.

**Pydantic API models (`app/api/models.py`):**

| Model | Key Fields |
|-------|-----------|
| `EventOut` | id, thread_id, seq, tick, sender, act, topic, urgency, message, metrics, interact |
| `AgentStateOut` | name, is_active, is_thinking, tick, current_price, current_classification, pending_events_count |
| `VerdictOut` | health_score, will_cascade, rescue_plan, trust_scores, reopen_trigger_price, expected_price_drop_pct |
| `ThreadSummaryOut` | event_count, participants, topics, acts, is_closed, latest_event |
| `UserMessageIn` | message, target, topic, urgency, thread_id |
| `SwarmConfigIn` | oracle_mode, oracle_interval, undertaker_interval, vulture_interval, general_interval, *_llm flags |
| `SwarmStatusOut` | is_running, uptime_seconds, active_agents, total_events_count, current_price, case_status, latest_verdict |

---

## 7. Financial Domain Logic

**File:** `constants.py` — single source of truth for all numerical parameters.

### 7.1 Market Regime Classification

| Regime | Severity | Detection Criteria |
|--------|----------|-------------------|
| `flat` | 0 | No significant movement |
| `normal_volatility` | 1 | Normal market activity |
| `slow_bleed` | 2 | `cum_return < -1.2%` over 5 bars AND `>60%` down bars |
| `recovery` | 2 | Retracing >= 15% of drawdown from pre-crisis price anchor |
| `manipulation` | 3 | Sharp move on low volume ratio (< `VOLUME_RATIO_LOW = 0.7`) |
| `panic` | 4 | Sharp move with high volume (velocity > `VELOCITY_SHARP = 0.0075`) |
| `cascade` | 5 | Self-reinforcing liquidation loop — CRITICAL |

**Flicker suppression:** Downgrading severity requires `MIN_DWELL_TICKS = 3` consecutive calmer readings.  
**Sharp-move confirmation:** `SHARP_CONFIRM_TICKS = 2` consecutive sharp bars before triggering panic/manipulation.

---

### 7.2 Aave V3 Protocol Constants

| Asset | Liquidation Threshold | Liquidation Bonus | Max LTV |
|-------|----------------------|-------------------|---------|
| WETH | 80% | 5% | 80% |
| WBTC | 75% | 10% | 73% |
| SOL | 75% | 7.5% | 70% |
| USDC / DAI / USDT | 80% | 5% | 80% |

**Close Factor:**
```
HF <= 0.95  OR  position_value <= $2,000  ->  100% (full liquidation)
HF >  0.95  AND position_value >  $2,000  ->   50% (partial liquidation)
```

**Health Factor zones:**
```
HF = (collateral_amount × price × liquidation_threshold) / debt_amount

HF < 1.00  ->  Liquidatable now
HF < 1.10  ->  Alert zone      (ALERT_THRESHOLD_HF)
HF < 1.15  ->  At-risk zone
```

**Seized collateral:**
```
debt_repaid   = debt × close_factor(HF, position_value)
seized_tokens = debt_repaid × (1.0 + bonus_rate)
```

---

### 7.3 Cascade Risk Score

```
cascade_risk_score = min(100, immediate_dump_ratio × 200)
where: immediate_dump_ratio = immediate_dump_usd / total_dump_usd
```

| Score | Interpretation |
|-------|---------------|
| 0–30 | Low risk, orderly liquidations expected |
| 30–60 | Moderate — monitor closely |
| 60–80 | High — likely significant price impact |
| > 80 | Critical — self-reinforcing cascade probable; operator action advised |

---

### 7.4 Liquidation Profitability Model

```python
gross_profit  = debt × bonus_rate
gas_cost      = GAS_UNITS_LIQUIDATION × (gas_price_gwei × 1e-9) × eth_price
               # GAS_UNITS_LIQUIDATION = 300,000
flash_fee     = debt × FLASH_LOAN_FEE        # FLASH_LOAN_FEE = 0.0009
net_profit    = gross_profit - gas_cost - flash_fee
is_profitable = net_profit > (gas_cost × SAFETY_MULTIPLIER)  # = 2.0
```

When `is_profitable = False` for >50% of the bot population → `gas_freeze_detected = True`.

---

## 8. Key Design Patterns

### Blackboard Pattern (Shared Memory)
All agents communicate exclusively via the shared `bus` singleton. No direct agent-to-agent calls exist. Every message is logged, providing complete observability and full auditability.

### ReAct (Reason + Act) Loop
Each agent's LLM reasoning follows ReAct: observe (read thread context) → reason (LLM call) → act (call tools) → observe results → reason again → publish findings. Up to 3 iterations per activation.

### Case Lifecycle (Open / Close / Reopen)
The swarm is a lazy idle system — agents sleep when no crisis is detected. Oracle is the sole gatekeeper for activating (`case_open` / `case_reopen`) the swarm, preventing wasteful LLM API calls during stable markets.

### Deterministic Math + LLM Narrative Separation
All numerical signals (health factors, cascade scores, velocity, volume ratios) are computed deterministically in Python **before** any LLM call. The LLM synthesises, interprets, and communicates — it cannot alter the numbers, only contextualise them. This prevents hallucinated risk figures.

### 2-Tier Data Resilience
Undertaker and Vulture degrade gracefully when PostgreSQL is unavailable, using dynamically generated synthetic loan books. Every output carries `data_source: "db" | "synthetic"`.

### Event Coalescing (Per-Thread Pending Slot)
Each agent maintains exactly one pending event slot per case thread. Rapid Oracle updates do not flood downstream agents — only the latest state on each thread is processed.

### Anti-Reasoning Leak Guards
Extensive pattern matching strips LLM chain-of-thought scratchpad from blackboard publication — critical for reasoning models like DeepSeek-R1 and NVIDIA Nemotron that embed deliberation in their text output.

### Pseudo-Tool Call Recovery
Handles LLM models that emit tool invocations as plain-text JSON instead of structured `tool_calls`, ensuring cross-provider compatibility without modifying agent logic.

---

## 9. Configuration and Environment

Copy `.env.sample` to `.env` before running.

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | — | PostgreSQL DSN e.g. `postgresql://cascade:cascade@localhost:5433/cascade` |
| `ORACLE_MODE` | `mock` | `live` (KuCoin + CoinGecko) or `mock` (local mock API) |
| `ORACLE_INTERVAL` | `10` | Oracle tick period in seconds |
| `UNDERTAKER_INTERVAL` | `15` | Undertaker tick period in seconds |
| `VULTURE_INTERVAL` | `15` | Vulture tick period in seconds |
| `GENERAL_INTERVAL` | `15` | General tick period in seconds |
| `LLM_API_KEY` | — | Fallback API key for all agents |
| `NVIDEA_API_KEY` | — | Oracle LLM API key (NVIDIA NIM) |
| `NVIDEA_API_KEY2` | — | Undertaker LLM API key |
| `NVIDEA_API_KEY3` | — | Vulture LLM API key |
| `NVIDEA_API_KEY4` | — | General LLM API key |
| `LLM_BASE_URL` | `https://integrate.api.nvidia.com/v1` | LLM provider endpoint |
| `NVIDIA_MODEL` | `nvidia/nemotron-3-nano-30b-a3b` | Default model for all agents |
| `LLM_MAX_TOKENS` | `2048` | Max completion tokens per LLM call |
| `LLM_REASONING_BUDGET` | `256` | NVIDIA NIM reasoning budget tokens |
| `LLM_TIMEOUT` | `300.0` | Per-call LLM timeout in seconds |
| `LLM_TOOL_RESULT_MAX_CHARS` | `2500` | Max chars fed back from tool results |
| `COINGECKO_API_KEY` | — | CoinGecko free demo key (optional) |
| `MOCK_API_BASE` | `http://localhost:8086` | Base URL for mock data server |
| `AUTO_START_SWARM` | `true` | Auto-start swarm on API server boot |
| `ORACLE_LLM` | `true` | Enable/disable LLM for Oracle |
| `UNDERTAKER_LLM` | `true` | Enable/disable LLM for Undertaker |
| `VULTURE_LLM` | `true` | Enable/disable LLM for Vulture |
| `GENERAL_LLM` | `true` | Enable/disable LLM for General |

---

## 10. Running the System

### Prerequisites
- Python >= 3.13
- Docker and Docker Compose (for PostgreSQL + TimescaleDB)
- `uv` or `pip`

### 1. Start the Database
```bash
cd db
docker compose up -d
# cascade_schema.sql auto-applied on first container init
```

### 2. Install Dependencies
```bash
uv sync
# or: pip install -r requirements.txt
```

### 3. Configure Environment
```bash
cp .env.sample .env
# Edit .env: set DATABASE_URL and LLM API keys
```

### 4. Launch

**API mode (recommended)** — Dashboard + REST + SSE + WebSocket:
```bash
python main.py --mode api --oracle-mode mock --interval 10
# Dashboard: http://localhost:8000
# Swagger:   http://localhost:8000/docs
```

**Swarm CLI mode (headless):**
```bash
python main.py --mode swarm --oracle-mode mock --interval 30
```

**Disable LLMs (analytics-only, no API key required):**
```bash
python main.py --mode api --no-llm
```

### 5. Seed Database (optional)
```bash
psql $DATABASE_URL < db/cascade_seed_oct2025_big.sql
```

### Poe Tasks
```bash
poe dev         # python main.py --interval 30
poe swarm       # python -m app.src.agents.swarm --oracle-mode mock --oracle-interval 60
poe mock-api    # python -m db.mock_oracle_data_api
poe oracle      # python -m app.src.agents.oracle --mode mock --interval 10
poe undertaker  # python -m app.src.agents.undertaker
poe vulture     # python -m app.src.agents.vulture
```

---

## 11. Project File Map

```
swarm_fin_agent/
+-- main.py                          # CLI entrypoint: --mode api | swarm
+-- constants.py                     # Single source of truth for all parameters
+-- market_recorder.py               # Standalone multi-source market data recorder
+-- pyproject.toml                   # Project metadata + poe task definitions
+-- requirements.txt                 # Pip-compatible dependency list
+-- .env / .env.sample               # Environment configuration
|
+-- app/
|   +-- api/                         # FastAPI web layer
|   |   +-- main.py                  # App factory, lifespan, routers, static files
|   |   +-- models.py                # Pydantic schemas (EventOut, VerdictOut, ...)
|   |   +-- stream_manager.py        # SSE/WS subscriber queues + swarm lifecycle
|   |   +-- routes/
|   |   |   +-- agents.py            # GET /api/agents, /api/agents/{name}
|   |   |   +-- blackboard.py        # GET /api/blackboard, /api/blackboard/threads
|   |   |   +-- chat.py              # POST /api/chat
|   |   |   +-- stream.py            # SSE: /api/stream/blackboard|agent/{n}|verdicts
|   |   |   +-- swarm.py             # POST /api/swarm/start|stop, GET /api/swarm/status
|   |   |   +-- verdicts.py          # GET /api/verdicts, /api/verdicts/latest
|   |   |   +-- websockets.py        # WS /ws/chat -- full-duplex operator chat
|   |   +-- static/
|   |       +-- index.html           # Real-time dashboard SPA
|   |       +-- app.js               # Dashboard JS (SSE + WS client, live charts)
|   |       +-- style.css            # Dashboard CSS
|   |
|   +-- src/                         # Core swarm logic
|       +-- blackboard.py            # Shared event bus singleton
|       +-- events.py                # Immutable Event, Act, Urgency, Interaction types
|       +-- agents/
|       |   +-- base_agent.py        # BaseAgent: filtering, coalescing, LLM loop wrapper
|       |   +-- llm_engine.py        # LLMEngine: ReAct loop, multi-provider, tool execution
|       |   +-- tool_runtime.py      # Shared tool utilities and coerce helpers
|       |   +-- oracle.py            # OracleAgent: market watcher, regime classifier
|       |   +-- undertaker.py        # UndertakerAgent: loan book risk analyst
|       |   +-- vulture.py           # VultureAgent: liquidation bot swarm simulator
|       |   +-- general.py           # GeneralAgent: supervisor, verdict issuer
|       |   +-- swarm.py             # Orchestrator: asyncio.gather of all 4 agents
|       +-- tools/
|           +-- ingestion/
|           |   +-- fetch_price_feed.py      # CoinGecko price/volume ingestion
|           |   +-- fetch_market_depth.py    # KuCoin L2 order book ingestion
|           |   +-- fetch_gas_oracle.py      # Gas price ingestion
|           |   +-- oracle_ingestor.py       # Combined Oracle ingestion pipeline
|           |   +-- sync_loan_book.py        # Aave V3 GraphQL loan book sync
|           +-- processing/
|               +-- oracle_tools.py          # OracleCalculator + LLM tool functions
|               +-- undertaker_tools.py      # UndertakerCalculator + LLM tool functions
|               +-- vulture_tools.py         # VultureCalculator + LLM tool functions
|
+-- db/
|   +-- cascade_schema.sql           # Full PostgreSQL + TimescaleDB schema
|   +-- cascade_seed_oct2025_big.sql # Seed dataset: Oct 2025 SOL flash crash
|   +-- db.py                        # Legacy DB module (thin wrapper)
|   +-- db_setup.py                  # ThreadedConnectionPool, query helpers
|   +-- docker-compose.yml           # TimescaleDB Docker service
|   +-- mock_oracle_data_api.py      # Flask mock API serving synthetic market data
|   +-- synthetize_data.py           # Synthetic loan/price data generator
|   +-- collect_crash_data.py        # Historical crash data collector
|
+-- notebooks/
    +-- crypto_stat_analyser.ipynb   # Exploratory data analysis notebook
```

---

*CASCADE — Deterministic math decides the facts; LLMs communicate them.*

