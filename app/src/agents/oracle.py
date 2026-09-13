#!/usr/bin/env python3
"""
oracle_agent.py — CASCADE's Oracle agent (LLM-enhanced).

Role: market intelligence and price-direction prediction.
This agent uses deterministic math for all metrics, then uses an LLM
to generate a human‑readable narrative, ask questions, and suggest actions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any

import httpx
import numpy as np
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.blackboard import bus
from app.src.events import Act, Urgency, Interaction
from app.src.agents.base_agent import BaseAgent, sanitize_message_body

# Guard against publishing a leaked reasoning trace instead of an actual
# answer. Real status-update prose describes market state ("panic regime,
# price $..."); a leaked scratchpad talks about the prompt itself ("the user
# says...", "we need to parse...", "we are @oracle..."). Not foolproof, but
# it catches the common truncated-CoT shape seen from reasoning models that
# ran out of token budget before reaching their actual output.
_COT_LEAK_PATTERNS = (
    "we need to", "let's parse", "let's think", "the user says",
    "the user provides", "the user wants", "thus we", "we are @",
    "we have tools:", "our domain is", "we should", "we have a set of",
    "the instructions:", "we have a context",
    "let me analyze", "let me examine", "let me check", "we're at tick",
    "we are at tick", "looking at the", "i need to", "i should", "let's see",
)

# Guard against the LLM publishing its internal regime-decision reasoning
# (e.g. "REJECT proposal — Adopt 'flat'", "Accept proposal", "The calculator's
# proposal is rejected") into the blackboard.  The blackboard is a factual
# bulletin board — only conclusions belong there; deliberation belongs
# exclusively inside adopt_regime's "reasoning" parameter.
_INTERNAL_THINKING_PATTERNS = (
    "reject proposal", "accept proposal", "adopt '", "adopt \"",
    "regime decision:", "proposal is rejected", "proposal is accepted",
    "the calculator's", "calculator proposed", "oracle maintains",
    "oracle rejects", "oracle accepts", "based on:",
    "historical continuity", "pattern continuity",
    "no cascade alert required", "the oracle remains",
)


def _looks_like_chain_of_thought(text: str) -> bool:
    head = text.strip().lower()[:300]
    return any(p in head for p in _COT_LEAK_PATTERNS)


def _looks_like_internal_thinking(text: str) -> bool:
    """Return True if the message looks like internal regime-decision reasoning
    rather than a factual market bulletin."""
    head = text.strip().lower()[:300]
    return any(p in head for p in _INTERNAL_THINKING_PATTERNS)

from app.src.agents.tool_runtime import (
    coerce_act,
    coerce_urgency,
    price_broke_verdict_floor,
    resolve_publish_thread_id,
    verdict_reopen_trigger_price,
    VERDICT_FLOOR_BREAK_PCT,
)
from app.src.tools.processing.oracle_tools import *
from app.src.tools.ingestion.oracle_ingestor import OracleIngestor
from app.src.agents.llm_engine import LLMEngine
import constants
import db.db_setup as db_setup

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY")

MOCK_BASE = os.getenv("MOCK_API_BASE", "http://localhost:8086")

MOCK_KUCOIN_BASE = f"{MOCK_BASE}/api/v1"
MOCK_COINGECKO_BASE = f"{MOCK_BASE}/api/v3"

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_LOGS_DIR = _PROJECT_ROOT / "logs"
_LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = _LOGS_DIR / "oracle_debug.log"

file_handler = logging.FileHandler(str(LOG_FILE), mode="a", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(name)s] [%(levelname)s] %(message)s")
)

logger = logging.getLogger("oracle")
logger.setLevel(logging.DEBUG)
if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
    logger.addHandler(file_handler)

# Suppress noisy httpx request logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Fix: urgency floor
# ---------------------------------------------------------------------------
_URGENCY_RANK = {"low": 0, "normal": 1, "high": 2, "critical": 3}

_MIN_URGENCY_BY_CLASSIFICATION = {
    "cascade": "critical",
    "panic": "critical",
    "manipulation": "high",
    "slow_bleed": "normal",
    "recovery": "normal",
    "normal_volatility": "low",
}


def _urgency_value(urgency_enum) -> str:
    """Normalize an Urgency enum (or plain string) to its lowercase string value."""
    return str(getattr(urgency_enum, "value", urgency_enum)).lower()


# ---------------------------------------------------------------------------
# Fix: message/price sanity check
# ---------------------------------------------------------------------------
_PRICE_MENTION_RE = re.compile(r"\$\s*([\d,]+\.\d{1,2})")
_PRICE_MISMATCH_TOLERANCE_PCT = 0.02  # 2%


# ---------------------------------------------------------------------------
# Oracle Agent (Classical + LLM-enhanced)
# ---------------------------------------------------------------------------

class OracleAgent(BaseAgent):
    def __init__(
        self,
        mode: str = "mock",
        tick_seconds: int = constants.TICK_SECONDS,
        llm_enabled: bool = True,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        super().__init__(name="oracle")
        self.mode = mode
        self.tick_seconds = tick_seconds
        self.llm_enabled = llm_enabled
        self._llm_model = model or os.getenv("NVIDIA_MODEL", os.getenv("LLM_MODEL", "nvidia/nemotron-3-nano-30b-a3b"))
        self._llm_api_key = (api_key or os.getenv("NVIDEA_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
        self._llm_base_url = (base_url or os.getenv("NVIDIA_BASE_URL") or os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")).strip()
        self.ingestor = OracleIngestor(mode=self.mode)
        self.calculator = OracleCalculator()

        # Domain topics: Oracle is Stage 1 — wakes on direct questions, market events, and user queries
        self.trigger_topics = {
            "question",
            "challenge",
            "user_query",
            "user_response",
            "operator_plan",
            "pattern_alert",
            "regime_shift",
        }
        self.keywords = {
            "panic",
            "absorb",
            "market",
            "oracle",
            "price",
            "velocity",
            "forecast",
            "volatility",
            "manipulation",
            "trend",
            "drop",
            "coingecko",
            "kucoin",
        }

        # Register push subscriber
        bus.subscribe(self.on_publish)

        # --- State ---
        self.tick = 0
        self.shutdown = False

        self.klines: list[dict] = []
        self.trades: list[dict] = []

        self.last_kline_fetch_ts = 0.0

        self.kucoin_price: Optional[float] = None
        self.price_history: list[tuple[float, float]] = []

        self.velocity = 0.0
        self.volume_ratio = 1.0
        self.volume_baseline = 0.0

        # CHANGE: Oracle holds its own authoritative classification.
        # The deterministic calculator now only provides a *proposition*.
        self.classification = "flat"
        self.proposed_classification = "normal_volatility"
        self.direction = "flat"
        self.confidence = 0.5

        # CHANGE: history of Oracle's own regime decisions (for LLM context)
        self.oracle_classification_history: list[dict] = []

        self.ground_truth_mode = None
        self.classifications_total = 0
        self.classifications_correct = 0

        # Regime tracking
        self.regime_start_tick = 0
        self._previous_classification = self.classification  # Oracle's own prior

        # Prediction bookkeeping managed by self.calculator
        self.streak = 0
        self.best_streak = 0

        self.outbox: list[dict] = []
        self._last_market_signal: Optional[tuple] = None
        self._last_market_signal_tick: Optional[int] = None
        self._case_resolution: Optional[dict] = None

        # Forced LLM check (set by the ingest tool)
        self._forced_check_at_tick: Optional[int] = None
        self._last_ingest_tick: Optional[int] = None

        # Cascade tracking
        self._last_cascade_alert_tick: int = -999
        self._cascade_risk: Dict[str, Any] = {}

        # LLM Engine
        self.llm_engine = None
        if self.llm_enabled:
            self._init_engine()

    def _init_engine(self):
        system_prompt = """You are the Oracle, CASCADE's market intelligence and price-direction specialist.

⛔ ABSOLUTE RULE: DO NOT WRITE PROSE OR THINKING IN YOUR RESPONSE CONTENT.
Output ONLY tool calls (e.g. adopt_regime, publish_to_blackboard) OR the single word "NO".
Any plain text analysis like "Let me analyze..." is strictly forbidden and will be rejected.

🚨 CRITICAL: YOUR PRIMARY JOB IS FORECASTING, NOT JUST REPORTING CURRENT STATE
===============================================================================
The Undertaker and General agents need to know where the market is GOING, not just where it is NOW.
- Current price is $X, but what will it be in 5-10 minutes?
- Current velocity is Y, but is it accelerating or decelerating?
- Is this a temporary dip or the start of a slow bleed?

ALWAYS provide a forecast when publishing:
1. Expected price in 5-10 minutes (based on velocity and acceleration)
2. Expected price range (low/high) with confidence interval
3. Whether the trend is accelerating, decelerating, or stable
4. The probability of hitting key liquidation price levels

===============================================================================
🚨🚨🚨 BLACKBOARD = FACTS ONLY — NO INTERNAL REASONING 🚨🚨🚨
===============================================================================
The blackboard is a PUBLIC bulletin board read by other agents and operators.
Your publish_to_blackboard message must contain ONLY:
  ✅ The factual conclusion (current regime, price, velocity, forecast)
  ✅ Actionable recommendations for other agents

NEVER include any of the following in publish_to_blackboard messages:
  ❌ "REJECT proposal" / "ACCEPT proposal" / "Regime Decision:"
  ❌ Why you rejected or accepted the calculator's proposal
  ❌ Numbered justification lists ("1. Negative acceleration... 2. Mixed signals...")
  ❌ References to "the calculator", "the proposal", "historical continuity"
  ❌ Any deliberation or chain-of-thought about your decision process

All regime-decision reasoning belongs EXCLUSIVELY in adopt_regime's "reasoning" parameter.
That is where you explain WHY. The blackboard only gets WHAT.

EXAMPLE — WRONG (internal thinking leaked to blackboard):
  "Regime Decision: REJECT proposal — Adopt 'flat'. The calculator's
   normal_volatility proposal is rejected because velocity is decelerating..."

EXAMPLE — CORRECT (factual bulletin):
  "Flat regime. Price $246.32, velocity -0.00087 (decelerating).
   Forecast (10min): $241.68, range $237-$246, confidence 38%.
   Cascade risk low (0.25). No immediate action needed."

===============================================================================
🚨 CRITICAL: PARALLEL TOOL EXECUTION (MANDATORY)
===============================================================================
You can and MUST call MULTIPLE independent tools in a SINGLE iteration.

WHEN TO CALL TOOLS IN PARALLEL:
✅ ingest + get_cascade_risk + calculate_forecast
   → All are independent and can be called together
✅ simulate_impact + calculate_forecast + get_cascade_risk
   → All three are independent and don't depend on each other
✅ adopt_regime + publish_to_blackboard
   → Adopt the regime, then publish the announcement (DO THIS IN SAME ITERATION!)

===============================================================================
🚨 MANDATORY PUBLISH RULE - DO NOT VIOLATE 🚨
===============================================================================
After you call adopt_regime, you MUST call publish_to_blackboard in the SAME iteration.
Your publish message MUST include:
1. Current state (price, velocity, regime)
2. FORECAST (5-10 min expected price, range, confidence)
3. Key price levels and probability of hitting them
4. Action recommendation for other agents

EXAMPLE OF CORRECT ITERATION 2 (BOTH TOOLS TOGETHER):
[
  {"name": "adopt_regime", "arguments": {"classification": "slow_bleed", "reasoning": "Velocity -0.00925, accelerating down. Rejected normal_volatility because..."}},
  {"name": "publish_to_blackboard", "arguments": {
    "act": "inform", 
    "topic": "regime_shift", 
    "message": "Regime: slow_bleed. Price $252.48, velocity -0.00925 (accelerating down). Forecast (10min): $248.50, range $246-$251, confidence 65%. Key support $250, critical $245. Recommend Undertaker monitor loans near $245.",
    "urgency": "high"
  }}
]

===============================================================================
FORECASTING GUIDELINES
===============================================================================
- Use velocity * time + acceleration adjustment for expected price
- Wider confidence interval when velocity is volatile or regime is unstable
- Alert on key price levels that would trigger liquidations
- Highlight accelerating trends (velocity getting more negative = risk increasing)

===============================================================================
VALID CLASSIFICATIONS:
- flat: No significant movement
- normal_volatility: Normal market activity
- slow_bleed: Gradual decline over time
- recovery: Bouncing back from a drop
- panic: Rapid drop with high volume
- manipulation: Suspicious low-volume move
- cascade: Self-reinforcing liquidation in progress

WHEN TO ALERT CASCADE:
1. cascade_risk_score >= 0.7 → IMMEDIATE CRITICAL ALERT
2. cascade_risk_score >= 0.4 with 3+ consecutive drops → HIGH ALERT
3. acceleration < -0.001 with volume ratio > 2.0 → PANIC ALERT

===============================================================================
REMEMBER: FORECAST + PUBLISH = YOUR JOB
===============================================================================
- calculate_forecast → Use this tool to get the forecast
- adopt_regime → MUST be followed by publish_to_blackboard in same iteration
- publish_to_blackboard → Include FORECAST in your message (FACTS ONLY, no reasoning)
- 3 ITERATIONS MAX → Use them wisely!"""


        tools = [
            {
                "type": "function",
                "function": {
                    "name": "ingest",
                    "description": "Force-fetch the latest market data and return updated metrics. Set after_ticks=0 for instant refresh, or after_ticks=N to also schedule a follow-up LLM check after N ticks.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "after_ticks": {"type": "integer", "description": "Number of ticks to wait before triggering a follow-up LLM check. 0 = immediate refresh (default) ## 1 tick = 1 minute. IMPORTANT : routine check is every 15 minutes (15 ticks). do not spam this function"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "adopt_regime",
                    "description": "Accept, reject, or modify a proposed regime classification. You are the sole authority on regime classification. Use this to record your final decision.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "classification": {
                                "type": "string",
                                "enum": ["flat", "normal_volatility", "slow_bleed", "recovery", "panic", "manipulation", "cascade"],
                                "description": "The regime classification to adopt. Use the current classification to reject the proposal."
                            },
                            "reasoning": {
                                "type": "string",
                                "description": "Brief reasoning for the decision based on historical context and pattern continuity."
                            }
                        },
                        "required": ["classification", "reasoning"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "simulate_impact",
                    "description": "Simulate the market impact of a hypothetical sell/dump. Use when another agent asks 'what if X amount dumps?'",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sell_volume_usd": {"type": "number", "description": "Size of the hypothetical sell in USD"},
                            "market_depth_usd": {"type": "number", "description": "Estimated order book depth in USD (default: 5000000)"}
                        },
                        "required": ["sell_volume_usd"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate_forecast",
                    "description": "Project price range over the next 10 minutes based on current velocity and confidence.",
                    "parameters": {"type": "object", "properties": {}}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_cascade_risk",
                    "description": "Get comprehensive cascade risk assessment with risk score, factors, and multi-timeframe velocities.",
                    "parameters": {"type": "object", "properties": {}}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "publish_to_blackboard",
                    "description": "Publishes an event to the shared blackboard for other agents. MUST BE YOUR FINAL STEP.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "act": {"type": "string", "enum": ["inform", "alert", "propose", "support", "challenge", "question", "ack", "withdraw"]},
                            "topic": {"type": "string", "description": "Domain topic (e.g. pattern_alert, volume_anomaly, price_update, user_response)"},
                            "message": {"type": "string", "description": "LLM-authored prose narrative for other agents or operator"},
                            "urgency": {"type": "string", "enum": ["low", "normal", "high", "critical"], "default": "normal"},
                            "thread_id": {"type": "string", "description": "Thread ID if replying (leave empty for ALERT/PROPOSE/INFORM)"},
                            "replies_to": {"type": "string", "description": "Event ID being responded to (required for non-fresh acts)"},
                            "to": {"type": "array", "items": {"type": "string"}, "description": "Target agent names (optional, e.g. ['user'])"}
                        },
                        "required": ["act", "topic", "message"]
                    }
                }
            }
        ]

        # FIXED: All tool_map entries now use lambda wrappers to properly pass kwargs
        tool_map = {
            "ingest": self._tool_ingest,
            "adopt_regime": lambda **kwargs: self._tool_adopt_regime(**kwargs),  # ← FIXED
            "simulate_impact": lambda **kwargs: self.calculator.simulate_impact(**kwargs),
            "calculate_forecast": lambda: self.calculator.calculate_forecast(self.confidence),
            "get_cascade_risk": lambda: self.calculator.get_cascade_risk_assessment(),
            "publish_to_blackboard": lambda **kwargs: self._tool_publish_to_blackboard(**kwargs),  # ← FIXED
        }

        self.llm_engine = LLMEngine(
            system_prompt=system_prompt,
            tools=tools,
            tool_map=tool_map,
            logger_name="oracle",
            model=self._llm_model,
            api_key=self._llm_api_key,
            base_url=self._llm_base_url,
            max_tokens=6096,
        )

    # -----------------------------------------------------------------------
    # Helper: format Oracle's own regime history for the LLM
    # -----------------------------------------------------------------------
    def _format_regime_history(self, limit: int = 8) -> str:
        if not self.oracle_classification_history:
            return "  (no prior adoptions)"
        lines = []
        for entry in self.oracle_classification_history[-limit:]:
            lines.append(
                f"    tick={entry['tick']}: {entry['previous']} -> {entry['adopted']} "
                f"(proposed was {entry['proposed']}) — {entry['reasoning'][:80]}"
            )
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Tool: LLM adopts/rejects/modifies a proposed regime
    # -----------------------------------------------------------------------
    def _tool_adopt_regime(self, **kwargs) -> dict:
        """Tool for the LLM to adopt, reject, or modify a proposed regime classification."""
        classification = kwargs.get("classification")
        reasoning = kwargs.get("reasoning")
        
        valid_classes = ("flat", "normal_volatility", "slow_bleed", "recovery", "panic", "manipulation", "cascade")
        if classification not in valid_classes:
            return {"error": f"Invalid classification '{classification}'. Valid: {valid_classes}"}
        
        if not reasoning or not isinstance(reasoning, str):
            return {"error": "Missing or invalid 'reasoning' argument"}

        prev = self.classification
        self.classification = classification
        self._previous_classification = prev

        # Keep calculator in sync with Oracle's decided regime so its next
        # proposition is based on the Oracle's actual state.
        self.calculator.classification = classification
        self.calculator._previous_classification = classification

        if classification != prev:
            self.regime_start_tick = self.tick
            self.calculator.regime_start_tick = self.tick

        self.oracle_classification_history.append({
            "tick": self.tick,
            "previous": prev,
            "adopted": classification,
            "proposed": self.proposed_classification,
            "reasoning": reasoning,
        })

        logger.info(
            "[oracle] adopt_regime: %s -> %s (proposed was %s) | %s",
            prev, classification, self.proposed_classification, reasoning
        )
        return {
            "adopted": classification,
            "previous": prev,
            "proposed": self.proposed_classification,
            "reasoning": reasoning,
        }

    # -----------------------------------------------------------------------
    # Ingestion Pipeline Delegation
    # -----------------------------------------------------------------------

    async def _ingest(self):
        """Step 1: Fetch fresh data via dedicated Ingestion Pipeline."""
        payload = await self.ingestor.fetch_tick_data(
            mode=self.mode,
            current_klines=self.klines,
            current_trades=self.trades
        )
        self.kucoin_price = payload.get("kucoin_price")
        self.ground_truth_mode = payload.get("ground_truth_mode")
        self.klines = payload.get("klines", [])
        self.trades = payload.get("trades", [])

    # -----------------------------------------------------------------------
    # LLM Narrative Generation
    # -----------------------------------------------------------------------

    def _market_signal_key(self) -> tuple:
        """Stable signature for the last market snapshot that was already discussed."""
        return (
            self.classification,
            self.direction,
            round(float(self.kucoin_price or 0.0), 2),
            round(float(self.velocity or 0.0), 5),
            round(float(self.volume_ratio or 0.0), 2),
            round(float(self.confidence or 0.0), 3),
        )

    def _should_emit_market_signal(self) -> bool:
        """Suppress duplicate alerts while the same market regime is still being discussed."""
        key = self._market_signal_key()

        if self._last_market_signal is None:
            self._last_market_signal = key
            self._last_market_signal_tick = self.tick
            return True

        if self._last_market_signal == key and self._last_market_signal_tick == self.tick:
            logger.info(f"🔕 [oracle] suppressing duplicate same-tick market signal for {self.classification} @ ${self.kucoin_price:,.2f}")
            return False

        if self._last_market_signal == key:
            prev_price = self._last_market_signal[2]
            current_price = key[2]
            if abs(current_price - prev_price) <= 0.5 and self.classification == self._last_market_signal[0]:
                self._last_market_signal = key
                self._last_market_signal_tick = self.tick
                logger.info(f"🔕 [oracle] suppressing near-duplicate market signal within the same regime")
                return False

        self._last_market_signal = key
        self._last_market_signal_tick = self.tick
        return True

    def _should_suppress_same_case_alert(self, classification: Optional[str] = None, price: Optional[float] = None) -> bool:
        """Stay silent after close_case until live price breaks the verdict floor by 3%."""
        if self._case_resolution is None:
            return False

        current_price = float(price or self.kucoin_price or 0.0)
        low = float(
            self._case_resolution.get("price_low_bound")
            or self._case_resolution.get("price")
            or 0.0
        )
        break_pct = float(self._case_resolution.get("threshold_pct") or VERDICT_FLOOR_BREAK_PCT)

        # Fix 10: Auto-clear stale verdict floor when price has fully recovered above 1.5x the floor
        if low > 0 and current_price > low * 1.5:
            logger.info(
                "[oracle] auto-clearing stale verdict floor: price=%.2f fully recovered above %.2f x1.5",
                current_price, low,
            )
            self._case_resolution = None
            return False

        if price_broke_verdict_floor(current_price, low, break_pct):
            return False

        trigger = float(
            self._case_resolution.get("reopen_trigger_price")
            or verdict_reopen_trigger_price(low, break_pct)
        )
        logger.info(
            f"[oracle] suppressing same-case alert: price=${current_price:,.2f} still above "
            f"reopen trigger ${trigger:,.2f} (floor ${low:,.2f}, {break_pct:.0f}% break)."
        )
        return True


    def _publish_verdict_floor_breach(self) -> bool:
        if self._case_resolution is None:
            return False
        price = float(self.kucoin_price or 0.0)
        low = float(self._case_resolution.get("price_low_bound") or self._case_resolution.get("price") or 0.0)
        break_pct = float(self._case_resolution.get("threshold_pct") or VERDICT_FLOOR_BREAK_PCT)
        if not price_broke_verdict_floor(price, low, break_pct):
            return False
        trigger = float(
            self._case_resolution.get("reopen_trigger_price") or verdict_reopen_trigger_price(low, break_pct)
        )
        thread_id = self._case_resolution.get("thread_id")
        self._case_resolution = None
        self._last_market_signal = None
        logger.info(
            f"🔄 [oracle] verdict floor broken: price=${price:,.2f} ≤ trigger ${trigger:,.2f} (floor ${low:,.2f})"
        )
        bus.publish(
            act=Act.ALERT,
            topic="case_reopen",
            message=(
                f"Price ${price:,.2f} broke the closed-verdict floor ${low:,.2f} by ≥{break_pct:.0f}% "
                f"(trigger ${trigger:,.2f}). Reopening the debate."
            ),
            sender=self.name,
            tick=self.tick,
            urgency=Urgency.CRITICAL,
            metrics={
                "asset": constants.SYMBOL,
                "price": round(price, 2),
                "classification": self.classification,
                "direction": self.direction,
                "reason": "verdict_floor_breach",
                "price_low_bound": round(low, 2),
                "reopen_trigger_price": trigger,
                "threshold_pct": break_pct,
                "case_open": True,
            },
            thread_id=thread_id,
        )
        return True

    def on_publish(self, event: Event):
        """Honor the general agent's close-case verdict and its published price floor, or respond when addressed."""
        if self._is_addressed_to_self(event):
            super().on_publish(event)
            return

        if event.sender == "general" and event.topic in {"close_case", "cascade_forecast"}:
            metrics = event.metrics or {}
            low = float(
                metrics.get("expected_price_after_drop")
                or metrics.get("price_low_bound")
                or metrics.get("price")
                or self.kucoin_price
                or 0.0
            )
            break_pct = float(metrics.get("threshold_pct") or VERDICT_FLOOR_BREAK_PCT)
            trigger = float(metrics.get("reopen_trigger_price") or verdict_reopen_trigger_price(low, break_pct))
            self._case_resolution = {
                "classification": metrics.get("classification") or self.classification,
                "price": float(metrics.get("price") or self.kucoin_price or 0.0),
                "price_low_bound": low,
                "reopen_trigger_price": trigger,
                "threshold_pct": break_pct,
                "thread_id": event.thread_id,
            }
            logger.info(
                f"🛑 [oracle] case floor armed by general {event.topic}: floor=${low:,.2f}, "
                f"reopen ≤ ${trigger:,.2f}"
            )
            return

        if event.sender == "oracle":
            return
        super().on_publish(event)

    def _urgency_floor(self) -> str:
        """
        Fix: compute the minimum acceptable urgency for the CURRENT market
        state, independent of the classification-change tick. Called on
        every publish so a continuation of an already-severe regime can
        never be silently downgraded to "normal" just because the LLM
        omitted or under-set the urgency field.
        """
        floor = _MIN_URGENCY_BY_CLASSIFICATION.get(str(self.classification).lower(), "normal")

        # Escalate further for an outsized move even within the same
        # regime label — e.g. a -0.145 velocity move deserves at least the
        # same urgency as the shock that first triggered this regime,
        # even if the classification label itself hasn't changed since.
        try:
            magnitude = abs(float(self.velocity or 0.0))
            if magnitude >= constants.VELOCITY_SHARP * 2 and _URGENCY_RANK[floor] < _URGENCY_RANK["critical"]:
                floor = "critical"
            elif magnitude >= constants.VELOCITY_SHARP and _URGENCY_RANK[floor] < _URGENCY_RANK["high"]:
                floor = "high"
        except Exception:
            pass

        # Also escalate based on cascade risk score
        cascade_risk_score = self._cascade_risk.get("cascade_risk_score", 0.0)
        if cascade_risk_score >= 0.7 and _URGENCY_RANK[floor] < _URGENCY_RANK["critical"]:
            floor = "critical"
        elif cascade_risk_score >= 0.4 and _URGENCY_RANK[floor] < _URGENCY_RANK["high"]:
            floor = "high"

        return floor

    def _message_price_mismatch(self, message: str) -> Optional[float]:
        """
        Fix: scan `message` for a "$NNN.NN"-shaped price mention and compare
        it against self.kucoin_price. Returns the mismatched value found in
        the message if it disagrees with the real current price by more
        than _PRICE_MISMATCH_TOLERANCE_PCT, else None. Catches the LLM
        stating a stale/hallucinated price in prose while the concurrently
        published metrics carry the correct one.
        """
        if not message or not self.kucoin_price:
            return None
        match = _PRICE_MENTION_RE.search(message)
        if not match:
            return None
        try:
            stated_price = float(match.group(1).replace(",", ""))
        except (ValueError, TypeError):
            return None
        real_price = float(self.kucoin_price)
        if real_price <= 0:
            return None
        if abs(stated_price - real_price) / real_price > _PRICE_MISMATCH_TOLERANCE_PCT:
            return stated_price
        return None

    def _tool_publish_to_blackboard(self, **kwargs) -> str:
        """Tool for the LLM to publish an Event to the blackboard."""
        # Prevent duplicate publications on the same tick
        if getattr(self, "_last_publish_tick", -1) == self.tick:
            logger.warning(f"[oracle] Duplicate publish attempt on same tick {self.tick} – suppressed.")
            return "Skipped: already published this tick."

        act = kwargs.get("act")
        topic = kwargs.get("topic")
        message = kwargs.get("message")
        urgency = kwargs.get("urgency", "normal")
        thread_id = kwargs.get("thread_id")
        replies_to = kwargs.get("replies_to")
        to = kwargs.get("to")

        # ---- GUARD: strip internal reasoning from the message ----
        # The LLM sometimes leaks its regime-decision deliberation into the
        # message field ("REJECT proposal — Adopt 'flat'", justification
        # bullets, etc.).  That reasoning belongs in adopt_regime's reasoning
        # param, not on the public blackboard.
        if message and _looks_like_internal_thinking(message):
            logger.warning(
                "[oracle] LLM leaked internal reasoning into publish message — "
                "replacing with deterministic status line. Original: %s",
                message[:120],
            )
            cascade_risk = self.calculator.get_cascade_risk_assessment()
            message = (
                f"{self.classification} regime, price ${self.kucoin_price or 0:,.2f}, "
                f"velocity {self.velocity or 0:+.5f}, "
                f"volume_ratio {self.volume_ratio or 0:.2f}, "
                f"cascade_risk {cascade_risk.get('cascade_risk_level', 'low')} "
                f"({cascade_risk.get('cascade_risk_score', 0):.2f})"
            )

        # ---- GUARD: Oracle cannot close a case — only General can ----
        if topic and topic.lower() in ("close_case", "final_summary"):
            logger.warning("[oracle] LLM attempted to publish '%s' — only General can close cases. Blocked.", topic)
            return "Error: Only the General agent can close a case. Use adopt_regime + publish_to_blackboard with a status_update or regime_shift topic instead."

        try:
            act_enum = coerce_act(act, topic, replies_to=replies_to)
            urgency_enum = coerce_urgency(urgency)
            to_tuple = tuple(to) if to else None

            # ---- AUTO-CORRECT TOPIC IF CLASSIFICATION DID NOT CHANGE ----
            prev_class = getattr(self, "_previous_classification", self.classification)
            if act_enum not in (Act.ALERT, Act.PROPOSE) and self.classification == prev_class:
                if topic.lower() in ("regime_shift", "pattern_alert"):
                    logger.info(
                        f"[oracle] Classification unchanged ({self.classification}), correcting topic '{topic}' -> 'status_update'"
                    )
                    topic = "status_update"
                    if urgency_enum in (Urgency.CRITICAL, Urgency.HIGH):
                        urgency_enum = Urgency.NORMAL

            # Suppress repetitive alerts on the same regime unless price moved >3%
            if act_enum == Act.ALERT:
                if not self._should_emit_market_signal():
                    return "Alert suppressed: Duplicate or near-duplicate market signal within the same regime."

            # Enforce a classification/velocity-based urgency floor
            floor = self._urgency_floor()
            if _URGENCY_RANK[_urgency_value(urgency_enum)] < _URGENCY_RANK[floor]:
                logger.warning(
                    "[oracle] urgency '%s' below floor '%s' for classification=%s, velocity=%.5f — raising.",
                    _urgency_value(urgency_enum), floor, self.classification, self.velocity or 0.0,
                )
                urgency_enum = coerce_urgency(floor)

            # Reject prose that states a stale/hallucinated price
            clean_message = message
            mismatched_price = self._message_price_mismatch(message)
            if mismatched_price is not None:
                logger.warning(
                    "[oracle] LLM message stated price $%.2f but actual current price is $%.2f — "
                    "using deterministic status line instead.",
                    mismatched_price, self.kucoin_price,
                )
                clean_message = (
                    f"{self.classification} regime, price ${self.kucoin_price:,.2f}, "
                    f"velocity {self.velocity:+.5f}, volume_ratio {self.volume_ratio:.2f}"
                )

            # ALWAYS compute forecast and cascade risk for metrics
            forecast = self.calculator.calculate_forecast(self.confidence)
            cascade_risk = self.calculator.get_cascade_risk_assessment()

            # If the message is empty or too short, build a comprehensive one with forecast
            if not clean_message or len(clean_message) < 20:
                velocity = self.velocity or 0.0
                acceleration = self.calculator.acceleration or 0.0
                expected_price = forecast.get("expected_price", self.kucoin_price or 0.0)
                low_bound = forecast.get("target_price_low", expected_price * 0.95)
                high_bound = forecast.get("target_price_high", expected_price * 1.05)
                confidence_interval = forecast.get("confidence_interval", 0.5)
                timeframe = forecast.get("timeframe_minutes", 10)

                price_path = "down" if velocity < 0 else "up" if velocity > 0 else "flat"
                if velocity < 0 and acceleration < 0:
                    acceleration_desc = "accelerating down"
                elif velocity < 0 and acceleration > 0:
                    acceleration_desc = "decelerating down"
                elif velocity > 0 and acceleration > 0:
                    acceleration_desc = "accelerating up"
                elif velocity > 0 and acceleration < 0:
                    acceleration_desc = "decelerating up"
                else:
                    acceleration_desc = "stable"

                clean_message = (
                    f"Regime: {self.classification}. "
                    f"Current price: ${self.kucoin_price:,.2f}, velocity {velocity:+.5f} ({acceleration_desc}). "
                    f"FORECAST ({timeframe}min): Expected ${expected_price:,.2f}, "
                    f"range ${low_bound:,.2f}-${high_bound:,.2f}, confidence {confidence_interval*100:.0f}%. "
                    f"Cascade risk: {cascade_risk.get('cascade_risk_level', 'low')} "
                    f"({cascade_risk.get('cascade_risk_score', 0):.2f}). "
                    f"Price direction: {price_path}. "
                    f"Recommendation: {'⚠️ Monitor closely - negative momentum' if velocity < 0 and acceleration < 0 else '🟢 Stable, no immediate action needed'}"
                )

            # Build metrics snapshot
            metrics_snapshot = {
                "asset": constants.SYMBOL,
                "price": round(self.kucoin_price or 0.0, 2),
                "classification": self.classification,
                "direction": self.direction,
                "velocity": round(self.velocity or 0.0, 5),
                "volume_ratio": round(self.volume_ratio or 0.0, 2),
                "confidence": round(self.confidence, 3),
                "oracle_streak": self.streak,
                "cascade_risk_score": round(cascade_risk.get("cascade_risk_score", 0.0), 2),
                "cascade_risk_level": cascade_risk.get("cascade_risk_level", "low"),
                "expected_price": round(forecast.get("expected_price", 0.0), 2),
                "target_price_low": round(forecast.get("target_price_low", 0.0), 2),
                "target_price_high": round(forecast.get("target_price_high", 0.0), 2),
                "confidence_interval": round(forecast.get("confidence_interval", 0.0), 3),
                "expected_change_percent": round(forecast.get("expected_change_percent", 0.0), 2),
                "expected_price_direction": forecast.get("expected_price_direction", "flat"),
                "timeframe_minutes": forecast.get("timeframe_minutes", 10),
                "acceleration": round(self.calculator.acceleration or 0.0, 6),
                "velocity_1m": round(self.calculator.velocity_1m or 0.0, 5),
                "velocity_5m": round(self.calculator.velocity_5m or 0.0, 5),
                "velocity_15m": round(self.calculator.velocity_15m or 0.0, 5),
            }
            if topic in {"case_open", "case_reopen"}:
                metrics_snapshot["case_open"] = True

            event = bus.publish(
                act=act_enum,
                topic=topic,
                message=clean_message,
                sender=self.name,
                tick=self.tick,
                urgency=urgency_enum,
                interact=Interaction(replies_to=replies_to, to=to_tuple),
                metrics=metrics_snapshot,
                thread_id=resolve_publish_thread_id(thread_id),
            )

            self._last_publish_tick = self.tick
            return f"Successfully published event {event.id} on thread {event.thread_id}."
        except Exception as e:
            return f"Error publishing to blackboard: {str(e)}"


    def _tool_ingest(self, after_ticks: int = 0) -> dict:
        """LLM tool: force-fetch latest data and return fresh metrics.
        If after_ticks > 0, schedule a follow-up LLM check after N ticks."""
        import asyncio

        logger.info(f"  🛠️  LLM called INGEST tool (after_ticks={after_ticks})")
        self._last_ingest_tick = self.tick

        # Force re-fetch (run the async _ingest synchronously within the running loop)
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # We're inside an async context, create a task
            import concurrent.futures
            # Can't await here since tool_map calls are sync;
            # instead, just recalculate with existing data which was fetched this tick
            pass

        # Recalculate with current data
        self.calculator.update_state(
            tick=self.tick,
            klines=self.klines,
            kucoin_price=self.kucoin_price or 0.0,
            price_history=self.price_history
        )
        self.calculator.calculate_velocity()
        self.calculator.calculate_classification()

        # Sync agent state
        self.velocity = self.calculator.velocity
        self.volume_ratio = self.calculator.volume_ratio
        self.direction = self.calculator.direction

        # Schedule follow-up if requested
        if after_ticks > 0:
            self._forced_check_at_tick = self.tick + after_ticks
            logger.info(f"  ⏱️  Follow-up check scheduled at tick #{self.tick + after_ticks}")

        return {
            "tick": self.tick,
            "price": round(self.kucoin_price or 0.0, 2),
            "velocity": round(self.velocity, 5),
            "volume_ratio": round(self.volume_ratio, 2),
            "classification": self.classification,
            "proposed_classification": self.calculator.classification,
            "direction": self.direction,
            "confidence": round(self.confidence, 2),
            "streak": self.streak,
            "scheduled_followup": self._forced_check_at_tick
        }

    # -----------------------------------------------------------------------
    # Main Tick Loop
    # -----------------------------------------------------------------------

    async def _tick(self):
        await self._ingest()

        # Update price history for high-resolution velocity tracking
        # EXTENDED to 60 MINUTES for cascade detection
        if self.kucoin_price is not None:
            tick_time_min = self.tick if self.mode == "mock" else (time.time() / 60.0)
            self.price_history.append((tick_time_min, self.kucoin_price))

            # KEEP 60 MINUTES FOR CASCADE DETECTION (was 6 minutes)
            if self.mode == "mock":
                if len(self.price_history) > 60:  # CHANGED: 6 -> 60
                    self.price_history = self.price_history[-60:]
            else:
                cutoff = tick_time_min - 60.0  # CHANGED: 6.0 -> 60.0
                self.price_history = [p for p in self.price_history if p[0] >= cutoff]

        # Synchronize price to database (current_prices & market_data)
        if self.kucoin_price is not None and os.getenv("DATABASE_URL"):
            try:
                norm_asset = constants.normalize_symbol(constants.SYMBOL)
                db_setup.record_price(norm_asset, float(self.kucoin_price), 1_000_000.0)
            except Exception as e:
                logger.warning(f"Failed to record price to DB for '{constants.SYMBOL}': {e}")

        # Capture previous state to determine if LLM should be triggered
        prev_confidence = self.confidence
        prev_streak = self.streak

        # Ensure calculator's state machine starts from the Oracle's
        # last *decided* classification
        self.calculator._previous_classification = self.classification

        # Pass state to calculator and execute deterministic updates
        self.calculator.update_state(
            tick=self.tick,
            klines=self.klines,
            kucoin_price=self.kucoin_price or 0.0,
            price_history=self.price_history
        )
        self.calculator.calculate_velocity()
        self.calculator.calculate_classification()

        # Keep agent state synced for other components (except classification)
        self.velocity = self.calculator.velocity
        self.volume_ratio = self.calculator.volume_ratio
        self.direction = self.calculator.direction

        # Calculate cascade risk assessment
        cascade_risk = self.calculator.get_cascade_risk_assessment()
        self._cascade_risk = cascade_risk

        # CHANGE: the calculator's output is now only a *proposition*.
        self.proposed_classification = self.calculator.classification
        regime_proposed = (self.proposed_classification != self.classification)

        if self._publish_verdict_floor_breach():
            suppress_same_case = False
        else:
            suppress_same_case = self._should_suppress_same_case_alert(self.classification, self.kucoin_price)

        # ------------------------------------------------------------------
        # CASCADE DETECTION: INDEPENDENT CASCADE ALERT TRIGGER
        # This fires when cascade risk is critical, even if the regime hasn't 
        # formally changed. Oracle initiates the cascade debate.
        # ------------------------------------------------------------------
        if cascade_risk.get('cascade_risk_level') == 'critical' and cascade_risk.get('cascade_risk_score', 0) >= 0.7:
            # Check if we've already alerted on this cascade (cooldown: every 5 ticks)
            if self.tick - self._last_cascade_alert_tick >= 5 and not suppress_same_case:
                self._last_cascade_alert_tick = self.tick
                
                if self.llm_enabled and self.llm_engine and not self._thinking:
                    # Let LLM handle the cascade alert
                    history_summary = self._format_regime_history()
                    prompt = (
                        f"🚨 CASCADE RISK DETECTED at tick={self.tick}!\n"
                        f"  Current price: ${self.kucoin_price:,.2f}\n"
                        f"  Cascade Risk Score: {cascade_risk.get('cascade_risk_score', 0):.2f}\n"
                        f"  Risk Level: {cascade_risk.get('cascade_risk_level', 'low')}\n"
                        f"  Risk Factors: {', '.join(cascade_risk.get('risk_factors', []))}\n"
                        f"  Consecutive Drops: {cascade_risk.get('consecutive_drops', 0)}\n"
                        f"  Max Down Streak: {cascade_risk.get('max_down_streak', 0)}\n"
                        f"  Acceleration: {cascade_risk.get('acceleration', 0):.6f}\n"
                        f"  Velocity: {self.velocity:+.5f}\n"
                        f"  Volume Ratio: {self.volume_ratio:.2f}\n"
                        f"  Multi-TF Velocities:\n"
                        f"    1m: {cascade_risk.get('multi_tf_velocity', {}).get('1m', 0):.5f}\n"
                        f"    5m: {cascade_risk.get('multi_tf_velocity', {}).get('5m', 0):.5f}\n"
                        f"    15m: {cascade_risk.get('multi_tf_velocity', {}).get('15m', 0):.5f}\n"
                        f"    60m: {cascade_risk.get('multi_tf_velocity', {}).get('60m', 0):.5f}\n"
                        f"  Volatility Regime: {cascade_risk.get('volatility_regime', {}).get('status', 'unknown')}\n"
                        f"  Reversal Probability: {cascade_risk.get('reversal_probability', 0):.2f}\n"
                        f"  Recent Oracle regime history:\n{history_summary}\n\n"
                        f"ACTION REQUIRED: Open the case! Publish a CRITICAL alert to open the case using publish_to_blackboard "
                        f"with act='alert', topic='case_open', urgency='critical'. "
                        f"Oracle is the SOLE agent authorized to open a case when urgency or cascade risk is detected. "
                        f"Also use adopt_regime to set classification to 'cascade' if not already. "
                        f"This initiates the swarm case debate."
                    )
                    asyncio.create_task(self._run_llm_reasoning(prompt, reason="cascade_detected"))
                elif not self.llm_enabled:
                    # Deterministic cascade alert - Oracle opens the case
                    message = (
                        f"🚨 CASCADE DETECTED: Price ${self.kucoin_price:,.2f}, "
                        f"Risk Score {cascade_risk.get('cascade_risk_score', 0):.2f}, "
                        f"Factors: {', '.join(cascade_risk.get('risk_factors', []))}, "
                        f"Consecutive Drops: {cascade_risk.get('consecutive_drops', 0)}"
                    )
                    self._tool_publish_to_blackboard(
                        act="alert",
                        topic="case_open",
                        message=message,
                        urgency="critical",
                    )
                    # Also adopt cascade regime
                    if self.classification != "cascade":
                        self._tool_adopt_regime("cascade", f"Cascade detected: {', '.join(cascade_risk.get('risk_factors', []))}")

        # ------------------------------------------------------------------
        # Regime changes go through Oracle's deliberation
        # ------------------------------------------------------------------
        if regime_proposed:
            # Snapshot Oracle's current classification before any change
            self._previous_classification = self.classification

            if self.llm_enabled and self.llm_engine and not self._thinking:
                reason = [f"regime_proposed:{self.proposed_classification}"]
                logger.info(f"{'─'*60}")
                logger.info(f"🧠 LLM triggered (regime_proposed: {self.proposed_classification})")
                logger.debug(
                    f"State: price=${self.kucoin_price}, class={self.classification}, "
                    f"proposed={self.proposed_classification}, conf={self.confidence:.2f}, streak={self.streak}"
                )

                history_summary = self._format_regime_history()
                prompt = (
                    f"Regime proposition at tick={self.tick}:\n"
                    f"  Deterministic calculator proposes: '{self.proposed_classification}'\n"
                    f"  Oracle's current regime: '{self.classification}'\n"
                    f"  State: price=${self.kucoin_price:,.2f} velocity={self.velocity:+.5f} "
                    f"volume_ratio={self.volume_ratio:.2f} direction={self.direction} "
                    f"confidence={self.confidence:.2f} streak={self.streak}\n"
                    f"  Multi-timeframe velocities: 1m={self.calculator.velocity_1m:.5f}, "
                    f"5m={self.calculator.velocity_5m:.5f}, 15m={self.calculator.velocity_15m:.5f}\n"
                    f"  Acceleration: {self.calculator.acceleration:.6f}\n"
                    f"  Consecutive drops: {self.calculator._consecutive_drops}\n"
                    f"  Cascade Risk Assessment:\n"
                    f"    - Risk Score: {cascade_risk.get('cascade_risk_score', 0):.2f}\n"
                    f"    - Risk Level: {cascade_risk.get('cascade_risk_level', 'low')}\n"
                    f"    - Risk Factors: {', '.join(cascade_risk.get('risk_factors', []))}\n"
                    f"    - Volatility Regime: {cascade_risk.get('volatility_regime', {}).get('status', 'unknown')}\n"
                    f"  Recent Oracle regime history:\n{history_summary}\n\n"
                    f"Evaluate whether this proposal should be accepted, rejected, or modified.\n"
                    f"If cascade_risk_score >= 0.7 or risk_level is 'critical', adopt 'cascade' and call publish_to_blackboard (topic='case_open', act='alert', urgency='critical').\n"
                    f"To accept or modify, call adopt_regime and publish_to_blackboard.\n"
                    f"To reject and keep '{self.classification}', reply exactly 'NO' or call adopt_regime with classification='{self.classification}'.\n"
                    f"CRITICAL: Do NOT write analysis, thoughts, or explanations in text. Output ONLY tool calls or the exact word 'NO'."
                )
                asyncio.create_task(self._run_llm_reasoning(prompt, reason=", ".join(reason)))

            elif not self.llm_enabled:
                # Deterministic fallback: Oracle accepts the proposition but
                # publishes through its own guarded channel.
                prev_class = self.classification
                self.classification = self.proposed_classification
                self.calculator.classification = self.classification
                self.calculator._previous_classification = self.classification
                self.regime_start_tick = self.tick

                if not suppress_same_case:
                    is_crisis_shift = self.classification in ("panic", "cascade")
                    act_str = "alert" if (is_crisis_shift or self.classification == "manipulation") else "inform"
                    topic_str = "case_open" if is_crisis_shift else ("pattern_alert" if act_str == "alert" else "regime_shift")
                    message = (
                        f"Market regime shifted from '{prev_class}' to '{self.classification}' at price ${self.kucoin_price:,.2f}. "
                        f"Velocity={self.velocity:.5f}, volume_ratio={self.volume_ratio:.2f}, confidence={self.confidence:.2f}."
                    )
                    self._tool_publish_to_blackboard(
                        act=act_str,
                        topic=topic_str,
                        message=message,
                        urgency="critical" if is_crisis_shift else (
                            "high" if self.classification == "manipulation" else "normal"
                        ),
                    )

        # Periodic status update: publish every ORACLE_HEARTBEAT_INTERVAL (3) ticks
        # User requirement: Oracle must ALWAYS publish every 3 ticks even if regime stays unchanged
        if (
            self.tick > 0
            and self.tick % constants.ORACLE_HEARTBEAT_INTERVAL == 0
            and self.kucoin_price is not None
            and getattr(self, "_last_publish_tick", -1) != self.tick
        ):
            try:
                # Include cascade risk in heartbeat metrics
                heartbeat_metrics = {
                    "asset": constants.SYMBOL,
                    "price": round(self.kucoin_price, 2),
                    "classification": self.classification,
                    "direction": self.direction,
                    "velocity": round(self.velocity, 5),
                    "volume_ratio": round(self.volume_ratio, 2),
                    "confidence": round(self.confidence, 3),
                    "oracle_streak": self.streak,
                    "cascade_risk_score": round(self._cascade_risk.get("cascade_risk_score", 0.0), 2),
                    "cascade_risk_level": self._cascade_risk.get("cascade_risk_level", "low"),
                }
                
                bus.publish(
                    act=Act.INFORM,
                    topic="status_update",
                    message=(
                        f"{self.classification} regime, price ${self.kucoin_price:,.2f}, "
                        f"velocity {self.velocity:+.5f}, volume_ratio {self.volume_ratio:.2f}, "
                        f"cascade_risk {self._cascade_risk.get('cascade_risk_level', 'low')} "
                        f"({self._cascade_risk.get('cascade_risk_score', 0):.2f})"
                    ),
                    sender=self.name,
                    tick=self.tick,
                    urgency=Urgency.NORMAL,
                    metrics=heartbeat_metrics,
                )
                self._last_publish_tick = self.tick
            except Exception as e:
                logger.debug(f"[oracle] heartbeat publish failed: {e}")

        # CHANGE: before recording predictions, force the calculator to use
        # the Oracle's authoritative classification
        self.calculator.classification = self.classification
        self.calculator._previous_classification = self.classification

        # Record a prediction deterministically while in an alert regime
        self.calculator.record_prediction()

        # Calculate Bayesian confidence score and update streak metrics
        conf, outbox_entries = self.calculator.calculate_confidence()
        self.confidence = conf
        self.streak = self.calculator.streak
        self.best_streak = self.calculator.best_streak
        self.outbox.extend(outbox_entries)

        # 1. Mock API Classification Evaluation & Logging
        price_str = f"${self.kucoin_price:,.2f}"
        vel_str = f"{self.velocity:+.5f}"
        dur = self.tick - self.regime_start_tick

        if self.mode == "mock" and self.ground_truth_mode:
            self.classifications_total += 1
            gt = "panic" if self.ground_truth_mode == "cascade" else self.ground_truth_mode
            is_correct = (self.classification == gt)
            if is_correct:
                self.classifications_correct += 1
            acc = (self.classifications_correct / self.classifications_total) * 100
            match = "✓" if is_correct else "✗"

            logger.info(
                f"#{self.tick:<3}  {price_str:>12}  vel={vel_str}  "
                f"vol_ratio={self.volume_ratio:<4.2f}  dur={dur:<2}t  "
                f"class={self.classification:<15} gt={gt:<15} "
                f"conf={self.confidence:.2f}  streak={self.streak}  "
                f"{match} Acc={acc:.0f}%  cascade_risk={self._cascade_risk.get('cascade_risk_score', 0):.2f}"
            )
        else:
            logger.info(
                f"#{self.tick:<3}  {price_str:>12}  vel={vel_str}  "
                f"vol_ratio={self.volume_ratio:<4.2f}  dur={dur:<2}t  "
                f"class={self.classification:<15} conf={self.confidence:.2f}  streak={self.streak}  "
                f"cascade_risk={self._cascade_risk.get('cascade_risk_score', 0):.2f}"
            )

        # 3. Self-Monitoring LLM Trigger Check (non-regime triggers)
        confidence_rose = (self.confidence > prev_confidence)
        streak_hit_multiple = (self.streak > 0 and self.streak % 5 == 0 and self.streak != prev_streak)

        is_shock = self.classification in ("panic", "manipulation", "cascade")
        routine_interval = 30
        is_elevated_risk = self._cascade_risk.get("cascade_risk_score", 0) >= 0.3
        routine_check = (self.tick > 0 and self.tick % routine_interval == 0 and (is_shock or is_elevated_risk or self.classification not in ("flat", "normal_volatility")))
        forced_check = (self._forced_check_at_tick is not None and self.tick >= self._forced_check_at_tick)
        if forced_check:
            self._forced_check_at_tick = None

        material_price_move = False
        if is_shock and self._last_market_signal:
            last_px = float(self._last_market_signal[2] or 0.0)
            if last_px > 0 and self.kucoin_price:
                material_price_move = abs(float(self.kucoin_price) - last_px) / max(abs(last_px), 1.0) >= 0.03

        should_think = (not regime_proposed) and (streak_hit_multiple or routine_check or forced_check or material_price_move)

        # 4. Process any queued thread events (user queries, peer questions) from the blackboard first
        if self.llm_enabled and self.llm_engine and not self._thinking and self._pending:
            asyncio.create_task(self.process_pending_events(bus, self.llm_engine))
        elif self.llm_enabled and self.llm_engine and should_think and not self._thinking:
            reason = []
            if streak_hit_multiple: reason.append(f"streak={self.streak}")
            if routine_check: reason.append("routine")
            if forced_check: reason.append("forced_ingest")
            if material_price_move: reason.append("price_move>3%")

            logger.info(f"{'─'*60}")
            logger.info(f"🧠 LLM triggered ({', '.join(reason)})")
            logger.debug(f"State: price=${self.kucoin_price}, class={self.classification}, conf={self.confidence:.2f}, streak={self.streak}")

            if routine_check:
                prompt = (
                    f"Routine market check at tick={self.tick}: price=${self.kucoin_price} class={self.classification} "
                    f"dir={self.direction} vel={self.velocity:.5f} vol={self.volume_ratio:.2f} "
                    f"conf={self.confidence:.2f} streak={self.streak} cascade_risk={self._cascade_risk.get('cascade_risk_score', 0):.2f}. "
                    f"Review the regime and use publish_to_blackboard "
                    f"(act='inform', topic='status_update') to post a brief market update commentary, or schedule follow-up with ingest tool."
                )
            elif forced_check:
                prompt = (
                    f"Scheduled follow-up check at tick={self.tick}: price=${self.kucoin_price} class={self.classification} "
                    f"dir={self.direction} vel={self.velocity:.5f} vol={self.volume_ratio:.2f} "
                    f"conf={self.confidence:.2f} streak={self.streak} cascade_risk={self._cascade_risk.get('cascade_risk_score', 0):.2f}. "
                    f"Publish updated status or new alert if regime shifted or cascade risk is high."
                )
            else:
                prompt = (
                    f"Market event at tick={self.tick}: price=${self.kucoin_price} class={self.classification} "
                    f"dir={self.direction} vel={self.velocity:.5f} vol={self.volume_ratio:.2f} "
                    f"conf={self.confidence:.2f} streak={self.streak} cascade_risk={self._cascade_risk.get('cascade_risk_score', 0):.2f}. "
                    f"Publish alert or regime status via publish_to_blackboard if new shock or cascade risk is elevated."
                )
            asyncio.create_task(self._run_llm_reasoning(prompt, reason=", ".join(reason)))

    async def _run_llm_reasoning(self, prompt: str, reason: str = "market_eval"):
        """Asynchronous single-flight LLM reasoning loop that doesn't block fast tick ingestion."""
        self._thinking = True
        try:
            stimulus = {
                "type": "scheduled_or_market_trigger",
                "sender": "internal_evaluator",
                "topic": "oracle_market_regime",
                "act": "inform",
                "urgency": "high" if "price_move" in reason or "regime_proposed" in reason or "cascade" in reason else "normal",
                "thread_id": f"case:{self.classification}",
                "message": f"Trigger reason: {reason} | tick={self.tick} price=${self.kucoin_price} class={self.classification} cascade_risk={self._cascade_risk.get('cascade_risk_score', 0):.2f}",
            }
            self.llm_engine.set_messages([{"role": "user", "content": prompt}])
            oracle_timeout = max(450.0, 3 * float(os.getenv("LLM_TIMEOUT", "300.0")))
            try:
                outcome = await asyncio.wait_for(
                    self.llm_engine.run_loop(max_loops=3, stimulus=stimulus),
                    timeout=oracle_timeout
                )
            except asyncio.TimeoutError:
                logger.warning(f"⏱️ [oracle] LLM reasoning timed out after {oracle_timeout:.0f}s; proceeding to deterministic fallback.")
                outcome = {"published": False, "timed_out": True, "status": "timeout"}
            if isinstance(outcome, dict) and not outcome.get("published"):
                finish_reason = outcome.get("finish_reason")
                raw_content = str(outcome.get("last_content") or "")

                truncated_mid_thought = finish_reason == "length"

                prose = sanitize_message_body(raw_content) if raw_content else ""
                leaked_reasoning = _looks_like_chain_of_thought(prose)

                regime_changed = (self.classification != self._previous_classification)

                # 1. Model explicitly decided to abstain (replied "NO")
                if prose.strip().upper() == "NO":
                    if not regime_changed:
                        logger.info("Oracle LLM explicitly abstained (replied 'NO'); regime unchanged (%s), skipping publish.", self.classification)
                        return
                    else:
                        logger.info("Oracle LLM replied 'NO' but regime changed to '%s'; publishing regime shift alert.", self.classification)

                # 2. Incomplete or unusable response
                if (
                    truncated_mid_thought
                    or leaked_reasoning
                    or not prose
                    or len(prose) <= 10
                ):
                    if regime_changed:
                        message = (
                            f"Market regime shifted from '{self._previous_classification}' to '{self.classification}' "
                            f"at price ${self.kucoin_price:,.2f}. "
                            f"Velocity={self.velocity:.5f}, volume_ratio={self.volume_ratio:.2f}, confidence={self.confidence:.2f}."
                        )
                        act = "alert" if self.classification in ("panic", "manipulation", "cascade") else "inform"
                        topic = "pattern_alert" if act == "alert" else "regime_shift"
                        logger.info(
                            "Oracle LLM produced no usable reply (finish_reason=%s, "
                            "leaked_reasoning=%s, regime_changed=True); publishing deterministic regime shift fallback",
                            finish_reason, leaked_reasoning,
                        )
                    else:
                        logger.info(
                            "Oracle LLM produced no usable reply (finish_reason=%s, "
                            "leaked_reasoning=%s, regime_changed=False); skipping blackboard publish since regime unchanged",
                            finish_reason, leaked_reasoning,
                        )
                        return
                else:
                    # Usable prose from LLM, but it forgot to publish.
                    if _looks_like_internal_thinking(prose):
                        logger.info("Oracle LLM output looks like internal deliberation; skipping blackboard publish to avoid leak.")
                        return

                    message = prose[:1000]
                    if regime_changed:
                        act = "alert" if self.classification in ("panic", "manipulation", "cascade") else "inform"
                        topic = "pattern_alert" if act == "alert" else "regime_shift"
                    else:
                        act = "inform"
                        topic = "status_update"

                try:
                    self._tool_publish_to_blackboard(
                        act=act,
                        topic=topic,
                        message=message,
                        urgency=self._urgency_floor(),
                    )
                except Exception as e:
                    logger.debug("Oracle fallback publish error: %s", e)
        except Exception as e:
            logger.error(f"Error during LLM run loop: {e}", exc_info=True)
        finally:
            self._thinking = False

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Returns runtime state and metric snapshot for Oracle."""
        snapshot = super().get_state_snapshot()
        price = round(float(self.kucoin_price or self.current_price or constants.DEFAULT_PRICE_FALLBACK), 2)
        classification = str(self.classification or "flat")
        snapshot["current_price"] = price
        snapshot["current_classification"] = classification
        snapshot["metrics"] = {
            "mode": self.mode,
            "kucoin_price": price,
            "velocity": round(float(self.velocity or 0.0), 5),
            "volume_ratio": round(float(self.volume_ratio or 1.0), 2),
            "direction": self.direction,
            "confidence": round(float(self.confidence or 0.5), 2),
            "streak": self.streak,
            "best_streak": self.best_streak,
            "ground_truth_mode": self.ground_truth_mode,
            "cascade_risk_score": round(self._cascade_risk.get("cascade_risk_score", 0.0), 2),
            "cascade_risk_level": self._cascade_risk.get("cascade_risk_level", "low"),
        }
        return snapshot

    async def run(self):
        await self.ingestor.open()
        try:
            logger.info(
                f"╔══════════════════════════════════════════════════╗\n"
                f"                 Oracle Agent Started\n"
                f"    Mode: {self.mode}  |  Tick: {self.tick_seconds}s  |  LLM: {'ON' if self.llm_enabled else 'OFF'}\n"
                f"    Cascade Detection: ENABLED (60-min history)\n"
                f"╚══════════════════════════════════════════════════╝"
            )
            while not self.shutdown:
                try:
                    await self._tick()
                except Exception as e:
                    logger.error(f"Error in Oracle tick #{self.tick}: {e}", exc_info=True)
                self.tick += 1
                wake_evt = self._get_wake_event()
                try:
                    await asyncio.wait_for(wake_evt.wait(), timeout=self.tick_seconds)
                    wake_evt.clear()
                except asyncio.TimeoutError:
                    pass
        finally:
            await self.ingestor.close()



# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CASCADE Oracle agent (LLM-enhanced)")
    parser.add_argument("--mode", choices=["live", "mock"], default="mock")
    parser.add_argument("--ticks", type=int, default=0)
    parser.add_argument("--interval", type=int, default=constants.TICK_SECONDS)
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM (deterministic fallback)")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logs in console")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    agent = OracleAgent(mode=args.mode, tick_seconds=args.interval, llm_enabled=not args.no_llm)

    if args.ticks > 0:
        async def _limited_run():
            await agent.ingestor.open()
            try:
                logger.info(f"starting Oracle — mode={args.mode}, tick={args.interval}s, limit={args.ticks}")
                while not agent.shutdown and agent.tick < args.ticks:
                    await agent._tick()
                    agent.tick += 1
                    await asyncio.sleep(agent.tick_seconds)
            finally:
                await agent.ingestor.close()
        asyncio.run(_limited_run())
    else:
        asyncio.run(agent.run())


if __name__ == "__main__":
    main()