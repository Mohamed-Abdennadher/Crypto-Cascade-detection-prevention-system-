# CASCADE — Autonomous Financial Risk & Liquidation Swarm

> **CASCADE** (*Command and Autonomous Swarm for Cascade Analysis in Decentralized Ecosystems*) is an autonomous multi-agent risk command center and simulation platform for decentralized finance (DeFi) lending markets (modeled after Aave V3).
>
> **Core LLM Engine:** NVIDIA Nemotron-3-Nano (30B-A3B) via NVIDIA NIM
> **Database:** PostgreSQL + TimescaleDB  
> **Backend & Streaming:** Python 3.12+, FastAPI, Server-Sent Events (SSE), Full-Duplex WebSockets  
> **Frontend:**  (HTML5, CSS3, JavaScript)

---

## 📑 Table of Contents
1. [Overview & Problem Statement](#1-overview--problem-statement)
2. [What is in the Demo? (October 2025 Crash Walkthrough)](#2-what-is-in-the-demo-october-2025-crash-walkthrough)
3. [The Multi-Agent Swarm (Specialist Roles)](#3-the-multi-agent-swarm-specialist-roles)
4. [System Architecture & Blackboard Bus](#4-system-architecture--blackboard-bus)

---

## 1. Overview & Problem Statement

In DeFi money markets (e.g., Aave, Compound), loans are collateralized by volatile cryptocurrencies without human loan officers. When market prices plummet:
1. Under-collateralized positions breach their **Liquidation Threshold** ($HF < 1.0$).
2. External automated bots (**MEV Liquidators**) race to seize discounted collateral and immediately dump it onto Decentralized Exchanges (DEXs like Uniswap V3).
3. The sudden selling pressure triggers severe price slippage, dragging previously safe loans into insolvency and causing an exponential **liquidation death spiral**.

Existing risk management platforms (such as DeFiLlama or Gauntlet) rely on batch simulations and slow governance votes taking several days to react. **CASCADE** solves this by acting like a real-time **flight simulator**—monitoring risk sub-second, simulating emergent liquidation feedback loops, and producing automated **Protocol Rescue Plans** within minutes.

---

## 2. What is in the Demo? (October 2025 Crash Walkthrough)

The demo showcases CASCADE backtested on the **historical October 2025 DeFi Liquidation Cascade Incident**, where a sudden macroeconomic shock caused a crypto market sell-off:

```
[00:00 - 00:20] ──► 1. Market Shock & Oracle Panic Detection
                    • Price drops -7.8% in 15 mins (Volume spikes 5.4x)
                    • Oracle calculates negative velocity (-0.00171%/min) and triggers `panic` alert.

[00:20 - 00:55] ──► 2. Loan Book Scan & Liquidation Wall Localization
                    • Undertaker queries dynamic `loan_risk` view (<20ms).
                    • Isolates 18 critical loans ($HF < 1.05) representing $34.8M debt exposure.
                    • Identifies major liquidation cluster around the $194.87 price level.

[00:55 - 01:40] ──► 3. MEV Bot Monte Carlo Simulation
                    • Vulture simulates 200 competing MEV liquidators racing via Flash Loans.
                    • Projects 76% ($26.4M) collateral dump onto Uniswap V3.
                    • Forecasts secondary -5.4% price decay (Cascade Risk Score: 88/100).

[01:40 - 02:00] ──► 4. Supervisory Case Closure & Protocol Rescue Plan
                    • General synthesizes evidence, confirms Protocol Health Score = 26/100 (Crisis).
                    • Issues `close_case` verdict bounding expected price floor ($151.80).
                    • Emits 3-Step Rescue Plan: Temporary 20-min liquidation pause, $6.2M reserve liquidity injection, and whale margin-call alerts.

[02:00+]        ──► 5. Interactive Human-in-the-Loop Operator Chat
                    • Live dialogue with swarm via WebSockets.
                    • Direct tagging (e.g. `@undertaker show me whale exposures < 1.05`).
```


---

## 3. The Multi-Agent Swarm (Specialist Roles)

| Agent　　　　　　 | Avatar / Role                  | Key Formulas & Core Tools                                                                                                                                                                                                                                                             | LLM ReAct Responsibility                                                                          |
| -------------------| --------------------------------| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------| ---------------------------------------------------------------------------------------------------|
| **Oracle** 🔮　　 | Market Intelligence Specialist | Rolling Linear Regression Velocity $v = \frac{\text{Slope}(P)}{\bar{P}}$, 7 Regimes (`panic`, `slow_bleed`, etc.), Bayesian Confidence.<br>`ingest`, `adopt_regime`, `simulate_impact`, `calculate_forecast`, `get_cascade_risk`, `publish_to_blackboard`                             | Synthesizes live market telemetry, classifies regime shifts, detects floor breaches.              |
| **Undertaker** 💀 | DeFi Loan Book Specialist      | Health Factor $HF = \frac{\sum (C_i \cdot P_i \cdot LT_i)}{\sum (D_j \cdot P_j)}$, Liquidation Price $P_{liq}$, Death Queue, Whale Masking ($\ge \$1\text{M}$).<br>`get_risk_summary`, `build_death_queue`, `detect_clusters`, `predict_liquidation_sequence`, `simulate_loan_rescue` | Evaluates borrower solvency, detects liquidation clusters/walls, monitors whale debt.             |
| **Vulture** 🦅　　| MEV Bot Simulator              | 200 Stochastic Bots ($\text{Capital} \sim \text{Lognormal}$, $\text{Aggression} \sim \mathcal{N}$), Cascade Risk Score ($CRS \in [0, 100]$), Gas Freeze.<br>`get_vulture_summary`, `simulate_liquidation_dump`, `fetch_gas_oracle`, `generate_traders`                                | Simulates competitive bot races, calculates DEX dump velocity (Immediate/Fast/Slow).              |
| **General** 🎖️　　| Chief Risk Supervisor          | Protocol Health Score ($0\text{--}100$), Market Absorption Simulation, Dynamic EMA Trust Scoring ($T \in [0, 1]$).<br>`weighted_consensus`, `run_cascade_simulation`, `calculate_health_score`, `generate_rescue_plan`                                                                | Arbitrates specialist consensus, issues definitive `close_case` verdicts, generates Rescue Plans. |

---

## 4. System Architecture & Blackboard Bus

```
                                    ┌────────────────────────────────────────────────────────┐
                                    │               GLASSMORPHISM WEB DASHBOARD              │
                                    │   • Protocol Health Score & Live Price Tickers         │
                                    │   • Agent Diagnostic Cards & Real-Time Thinking State  │
                                    │   • Interactive Full-Duplex WebSocket Chat (@agent)    │
                                    └──────────────────────────┬─────────────────────────────┘
                                                               │ ▲
                                                               │ │ (SSE / WebSockets)
                                                               ▼ │
┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                                   FASTAPI BACKEND                                                      │
│   • REST Routes: /api/v1/agents, /api/v1/blackboard, /api/v1/verdicts, /api/v1/swarm                                    │
│   • Streaming & WS: /api/stream/blackboard (SSE), /ws/chat (WebSocket), /ws/stream                                     │
└──────────────────────────────────────────────────────────────┬─────────────────────────────────────────────────────────┘
                                                               │ ▲
                                                               │ │ (Event Dispatch & Push)
                                                               ▼ │
┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                               SHARED IN-MEMORY BLACKBOARD                                              │
│   • Asynchronous Pub/Sub Event Bus with Thread-Level Coalescing & Deduplication                                        │
│   • 8 Formal Speech Acts: INFORM, ALERT, PROPOSE, CHALLENGE, SUPPORT, QUESTION, ACK, WITHDRAW                         │
│   • Anti-Looping State Machine: Floor Bounding (`close_case`), Monitored Silence, 3% Breach Reopening (`case_reopen`)   │
└───────────────────▲──────────────────────────▲──────────────────────────▲──────────────────────────▲──────────────────┘
                    │                          │                          │                          │
                    │                          │                          │                          │
                    ▼                          ▼                          ▼                          ▼
         ┌────────────────────┐     ┌────────────────────┐     ┌────────────────────┐     ┌────────────────────┐
         │    ORACLE AGENT    │     │  UNDERTAKER AGENT  │     │   VULTURE AGENT    │     │   GENERAL AGENT    │
         │ Market Intelligence│     │ Loan Book Solvency │     │ 200 MEV Bot Swarm  │     │  Swarm Supervisor  │
         │   & Shock Alerts   │     │ & Clusters / Walls │     │  & DEX Dump Races  │     │  & Case Resolution │
         └────────────────────┘     └────────────────────┘     └────────────────────┘     └────────────────────┘
```

### High-Performance Database Layer (PostgreSQL 16 + TimescaleDB)
* **`loans` Table:** Borrower positions with stored generated column `liquidation_price` and B-tree indexes.
* **`current_prices` Table:** Hot-read cache for sub-second unindexed price lookups.
* **`market_data` & `gas_oracle` Hypertables:** Partitioned time-series telemetry with 7-day retention.
* **`loan_risk` Analytical View:** In-database `LEFT JOIN` computing live $HF$ dynamically in $<0.02\text{s}$.

