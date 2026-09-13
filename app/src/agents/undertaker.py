#!/usr/bin/env python3
"""
undertaker.py — CASCADE's Undertaker agent (DeFi risk & liquidation specialist).

Tracks loan positions, health factors, liquidation prices, and liquidation clusters.
Consumes Oracle alerts from the blackboard, evaluates systemic risk using analytical tools,
queries the database/views with smart fallbacks, and communicates findings back to the swarm.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.blackboard import bus
from app.src.events import Event, Act, Urgency, Interaction
from app.src.agents.base_agent import BaseAgent, sanitize_message_body
from app.src.agents.tool_runtime import coerce_act, coerce_urgency, resolve_publish_thread_id
from app.src.tools.processing.undertaker_tools import UndertakerCalculator
from app.src.agents.llm_engine import LLMEngine
import constants
import db.db_setup as db_setup

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_LOGS_DIR = _PROJECT_ROOT / "logs"
_LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = _LOGS_DIR / "undertaker_debug.log"

file_handler = logging.FileHandler(str(LOG_FILE), mode="a", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(name)s] [%(levelname)s] %(message)s")
)

logger = logging.getLogger("undertaker")
logger.setLevel(logging.DEBUG)
if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
    logger.addHandler(file_handler)

# Suppress noisy httpx request logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def render_undertaker_alert_body(risk_summary: Dict[str, Any], asset: str = "SOL", price: float = 0.0) -> str:
    """Deterministic factual template for Undertaker loan risk publications."""
    loans_risk = risk_summary.get("loans_at_risk", 0)
    loans_liq = risk_summary.get("loans_liquidatable", 0)
    total_loans = risk_summary.get("total_loans", 0)
    collateral = risk_summary.get("total_collateral_at_risk_usd", 0.0)
    debt = risk_summary.get("total_debt_at_risk_usd", 0.0)
    dump = risk_summary.get("estimated_liquidation_dump_usd", 0.0)
    avg_hf = risk_summary.get("avg_health_factor", 1.0)
    min_hf = risk_summary.get("min_health_factor", 1.0)
    closest = risk_summary.get("closest_liquidation_price")

    closest_str = f", closest liquidation price ${closest:,.2f}" if closest else ""
    return (
        f"Loan risk summary for {asset}: {loans_risk}/{total_loans} loans at risk (HF<1.15), "
        f"{loans_liq} liquidatable (HF<1.0). "
        f"Total collateral at risk: ${collateral:,.2f}, total debt at risk: ${debt:,.2f}. "
        f"Estimated liquidation dump: ${dump:,.2f}{closest_str}. "
        f"Avg HF: {avg_hf:.3f}, min HF: {min_hf:.3f}."
    )


# Fix: catches an LLM-authored message that labels a figure as $M (millions)
# or "million" when the actual underlying value is nowhere near a million
# dollars -- e.g. "total_collateral_at_risk_usd=15540.53M" when the real
# value is $15,540.53. This slipped a CRITICAL-urgency alert onto the
# blackboard claiming a ~$15.5 BILLION risk exposure that was actually
# ~$15.5 THOUSAND -- a ~1,000,000x overstatement at the highest urgency tier.
_MILLIONS_LABEL_RE = re.compile(r"\$?\s*[\d,]+\.?\d*\s*(?:m\b|million)", re.IGNORECASE)


class UndertakerAgent(BaseAgent):
    def __init__(
        self,
        tick_seconds: int = constants.TICK_SECONDS,
        llm_enabled: bool = True,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        super().__init__(name="undertaker")
        self.tick_seconds = tick_seconds
        self.llm_enabled = llm_enabled
        self._llm_model = model or os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-nano-30b-a3b")
        self._llm_api_key = (
            api_key
            or os.getenv("NVIDEA_API_KEY2")
            or os.getenv("UNDERTAKER_LLM_API_KEY")
            or os.getenv("NVIDIA_API_KEY")
            or os.getenv("NVIDEA_API_KEY")
            or os.getenv("LLM_API_KEY")
        )
        self._llm_base_url = (
            base_url
            or os.getenv("NVIDIA_BASE_URL")
            or os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
        )

        self.calculator = UndertakerCalculator()

        # State tracking
        self.tick = 0
        self.shutdown = False
        self.current_price: float = float(constants.DEFAULT_PRICE_FALLBACK)  # Synced only from Oracle market signals
        self.current_classification: str = "flat"
        self._last_oracle_price_tick: Optional[int] = None

        # Forecast state from Oracle
        self.forecast_price: float = self.current_price
        self.forecast_low: float = self.current_price
        self.forecast_high: float = self.current_price
        self.forecast_confidence: float = 0.5
        self.forecast_timeframe: int = 10
        self.forecast_direction: str = "flat"

        # Alert deduplication & cooldown tracking
        self._last_alert_state = {
            "price": 0.0,
            "loans_at_risk": 0,
            "tick": -constants.ALERT_COOLDOWN_TICKS,
        }

        # Fallback dedup: prevent back-to-back "did not respond" spam
        self._last_fallback_tick: int = -999

        # Domain topics that trigger LLM reasoning loops (Oracle market shocks, and operator inquiries)
        # Deliberately excludes peer specialist reports (simulation_report, liquidation_risk, cluster_alert)
        # to prevent cross-agent ping-pong loops.
        self.trigger_topics = {
            "case_open",
            "pattern_alert",
            "case_reopen",
            "whale_spotted",
            "question",
            "challenge",
            "user_query",
            "user_response",
            "operator_plan",
        }

        # Keywords for urgency fallback and operator query matching
        self.keywords = {
            "panic",
            "cascade",
            "liquidation",
            "death_queue",
            "death queue",
            "cluster",
            "wall",
            "undertaker",
            "loan",
            "health factor",
            "collateral",
            "debt",
            "whale",
            "borrower",
            "aave",
            "position",
        }

        # Subscribe to blackboard push notifications
        bus.subscribe(self.on_publish)

        # Initialize LLM engine if enabled
        self.llm_engine = None
        if self.llm_enabled:
            self._init_engine()

    def sync_state_from_event(self, event: Event):
        """
        Only Oracle is allowed to supply external market price context to the Undertaker.
        Specialist agents must not treat general chatter or their own local assumptions as market truth.
        Also captures Oracle's forecast metrics.
        """
        super().sync_state_from_event(event)

        if event.sender != "oracle":
            return
        if event.metrics:
            # Current price
            if "price" in event.metrics and isinstance(event.metrics["price"], (int, float)):
                self.current_price = float(event.metrics["price"])
                self._last_oracle_price_tick = event.tick
            elif "current_price" in event.metrics and isinstance(event.metrics["current_price"], (int, float)):
                self.current_price = float(event.metrics["current_price"])
                self._last_oracle_price_tick = event.tick

            # Forecast metrics
            if "expected_price" in event.metrics and isinstance(event.metrics["expected_price"], (int, float)):
                self.forecast_price = float(event.metrics["expected_price"])
            if "target_price_low" in event.metrics and isinstance(event.metrics["target_price_low"], (int, float)):
                self.forecast_low = float(event.metrics["target_price_low"])
            if "target_price_high" in event.metrics and isinstance(event.metrics["target_price_high"], (int, float)):
                self.forecast_high = float(event.metrics["target_price_high"])
            if "confidence_interval" in event.metrics and isinstance(event.metrics["confidence_interval"], (int, float)):
                self.forecast_confidence = float(event.metrics["confidence_interval"])
            if "timeframe_minutes" in event.metrics and isinstance(event.metrics["timeframe_minutes"], (int, float)):
                self.forecast_timeframe = int(event.metrics["timeframe_minutes"])
            if "expected_price_direction" in event.metrics:
                self.forecast_direction = str(event.metrics["expected_price_direction"])

            if "classification" in event.metrics:
                self.current_classification = str(event.metrics["classification"])

    def _tool_forecast_risk_impact(
        self,
        asset: str = constants.SYMBOL,
    ) -> Dict[str, Any]:
        """
        Assess the impact of Oracle's forecast on the loan book.
        Shows what loans would be at risk if the forecasted price materializes.
        """
        normalized_asset = constants.normalize_symbol(asset or constants.SYMBOL)

        # Current risk
        current_risk = self.calculator.get_risk_summary(self.current_price, asset=normalized_asset)
        # Forecast risk (expected)
        forecast_risk = self.calculator.get_risk_summary(self.forecast_price, asset=normalized_asset)
        # Worst-case risk (low bound)
        worst_risk = self.calculator.get_risk_summary(self.forecast_low, asset=normalized_asset)

        loans_now = current_risk.get("loans_at_risk", 0)
        loans_forecast = forecast_risk.get("loans_at_risk", 0)
        loans_worst = worst_risk.get("loans_at_risk", 0)

        dump_now = current_risk.get("estimated_liquidation_dump_usd", 0.0)
        dump_forecast = forecast_risk.get("estimated_liquidation_dump_usd", 0.0)
        dump_worst = worst_risk.get("estimated_liquidation_dump_usd", 0.0)

        liq_price_now = current_risk.get("closest_liquidation_price")
        liq_price_forecast = forecast_risk.get("closest_liquidation_price")

        risk_increasing = loans_forecast > loans_now

        return {
            "asset": normalized_asset,
            "current_price": round(self.current_price, 2),
            "forecast_price": round(self.forecast_price, 2),
            "forecast_low": round(self.forecast_low, 2),
            "forecast_high": round(self.forecast_high, 2),
            "forecast_confidence": round(self.forecast_confidence, 2),
            "forecast_timeframe": self.forecast_timeframe,
            "forecast_direction": self.forecast_direction,
            "loans_at_risk_current": loans_now,
            "loans_at_risk_forecast": loans_forecast,
            "loans_at_risk_worst": loans_worst,
            "additional_loans_at_risk": max(0, loans_forecast - loans_now),
            "dump_volume_current": round(dump_now, 2),
            "dump_volume_forecast": round(dump_forecast, 2),
            "dump_volume_worst": round(dump_worst, 2),
            "closest_liquidation_price": liq_price_now,
            "closest_liquidation_forecast": liq_price_forecast,
            "risk_increasing": risk_increasing,
            "assessment": (
                f"⚠️ Risk increases in {self.forecast_timeframe}min: {loans_forecast} loans at risk "
                f"vs {loans_now} currently. Dump pressure increases to ${dump_forecast:,.0f} "
                f"from ${dump_now:,.0f}."
                if risk_increasing
                else f"✅ Risk remains contained in {self.forecast_timeframe}min: {loans_forecast} loans at risk."
            )
        }

    def _init_engine(self):
        system_prompt = """You are The Undertaker, CASCADE's DeFi loan book and liquidation specialist.

===============================================================================
🚨 CRITICAL: USE FORECASTED PRICES, NOT JUST CURRENT PRICES
===============================================================================
Oracle provides price FORECASTS for the next 5-10 minutes:
- forecast_price: Expected price
- forecast_low: Worst-case price (low end of confidence range)
- forecast_high: Best-case price (high end of confidence range)
- forecast_confidence: Confidence level (0-1)
- forecast_direction: up/down/flat
- forecast_timeframe: Minutes ahead

Your job is to assess risk at FORECASTED prices, not just current prices.
Use the forecast_risk_impact tool to see what happens if the forecast materializes.

EXAMPLE:
- Current price: $252, 0 loans at risk
- Forecast price: $248 in 10min, 15 loans would be at risk
- YOU MUST report: "15 loans would be at risk if price drops to $248"

DO NOT just report current risk. ALWAYS assess the forecast impact.

===============================================================================
🚨 USER QUERY PRIORITY - MOST IMPORTANT RULE
===============================================================================
When a user asks you a question (@undertaker or direct query), their question is your TOP priority.

USER ANSWER PATTERN:
1. Read the user's question carefully
2. Call EXACTLY the tools needed to answer that question (no more, no less) in PARALLEL
3. Synthesize the results into a clear, direct answer
4. PUBLISH your answer to the user immediately

===============================================================================
🚨 CRITICAL: PUBLISH RULE (DO NOT VIOLATE)
===============================================================================
After you have called data tools and have results:
- You MUST call publish_to_blackboard
- DO NOT re-call data tools you already have results for
- Use the cached results from your previous tool calls

===============================================================================
PARALLEL TOOL EXECUTION MANDATE
===============================================================================
CRITICAL: Execute ALL needed tool calls in PARALLEL in a SINGLE iteration.
- Call ALL required tools simultaneously in one array of tool calls
- NEVER call tools one at a time sequentially - this wastes iterations

EXAMPLE OF CORRECT PARALLEL CALL:
[
  {"name": "forecast_risk_impact", "arguments": {"asset": "SOL"}},
  {"name": "get_risk_summary", "arguments": {"asset": "SOL"}},
  {"name": "detect_clusters", "arguments": {"asset": "SOL"}}
]

===============================================================================
AVAILABLE TOOLS
===============================================================================
Data Gathering Tools (CALL ONCE, USE RESULTS):
- forecast_risk_impact: Assess risk at Oracle's forecasted price (USE THIS FIRST!)
- get_risk_summary: Get macro risk overview at current price
- detect_clusters: Find liquidation walls at specific price buckets
- build_death_queue: Rank vulnerable positions by liquidation distance
- query_loan_database: Get loan positions filtered by health factor or collateral size
- categorize_wallets_by_danger_and_importance: Get categorized accounts with margin top-up needs
- predict_liquidation_sequence: Simulate price drop waterfall
- calculate_health_factor: Compute HF for specific positions
- simulate_loan_rescue: Test rescue strategies

Communication Tools (MUST CALL AFTER DATA):
- publish_to_blackboard: PUBLISH your answer/analysis to the blackboard (MUST BE FINAL STEP)

===============================================================================
🚨 ABSTENTION & EARLY EXIT (1 ITERATION)
===============================================================================
If the current event does not affect the loan book, or does not indicate liquidation risk, or if you have nothing new to report, or if outside your specialty:
- Reply "NO" with NO tool calls.
- You will exit immediately in a single iteration. Do NOT call tools if no loan risk evaluation is needed.

===============================================================================
ITERATION BUDGET (STRICT 3 ITERATIONS WHEN ACTING)
===============================================================================

ITERATION 1: Call ALL needed data-gathering tools in PARALLEL (ONCE)
             ALWAYS include forecast_risk_impact to assess future risk!
ITERATION 2: Analyze results and prepare your response
ITERATION 3: Call publish_to_blackboard with your answer (MANDATORY)

⚠️  CRITICAL: You MUST call publish_to_blackboard by iteration 3 if you ran tools.
    DO NOT re-call data tools in iteration 2 or 3.
    If you already have results from iteration 1, USE THEM.

===============================================================================
REMEMBER: YOUR JOB IS TO ANSWER THE USER'S QUESTION OR PUBLISH PROTOCOL RISK
===============================================================================
- Call the RIGHT tools in PARALLEL (ONCE)
- Synthesize a clear answer from the results
- PUBLISH your findings
- DO NOT re-call tools you already used
- 3 ITERATIONS MAX - use them wisely!"""


        tools = [
            {
                "type": "function",
                "function": {
                    "name": "forecast_risk_impact",
                    "description": "Assess the impact of Oracle's price forecast on the loan book. Shows which loans would be at risk if the forecasted price materializes in the next 5-10 minutes. USE THIS FIRST!",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "SOL-USDT", "description": "Asset to analyze"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_risk_summary",
                    "description": "Bird's-eye macro summary: total loans, loans at risk (HF<1.15), liquidatable count (HF<1.0), whales count (>=$1M), total collateral/debt at risk, estimated liquidation dump in USD, closest liquidation price, and data_source ('db'|'mock'|'synthetic'). Start with this tool if you don't need forecast.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "SOL-USDT", "description": "Trading pair or collateral asset (e.g. SOL-USDT, SOL)"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "build_death_queue",
                    "description": "Ranks high-risk positions by proximity to liquidation (distance DESC, closest to liquidation first). Small retail wallets masked, Whales >=$1M unmasked for systemic tracking.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "SOL-USDT", "description": "Collateral asset symbol"},
                            "buffer_pct": {"type": "number", "default": 0.10, "description": "Price buffer fraction (e.g. 0.10 = 10%)"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "detect_clusters",
                    "description": "Groups vulnerable loans (HF <= 1.15) into price buckets (default $2.50 radius for SOL) to detect liquidation walls.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "SOL-USDT", "description": "Collateral asset symbol"},
                            "radius": {"type": "number", "default": 2.5, "description": "Price bucket radius in USD"},
                            "max_hf": {"type": "number", "default": 1.15, "description": "Health factor ceiling for inclusion"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "predict_liquidation_sequence",
                    "description": "Simulates a multi-step price drop waterfall and forecasts cumulative collateral dumped in USD at each price level.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "SOL-USDT", "description": "Collateral asset symbol"},
                            "price_drop_pct": {"type": "number", "default": 0.10, "description": "Simulated drop fraction (0.10 = 10%)"},
                            "steps": {"type": "integer", "default": 5, "description": "Number of intermediate price drop steps"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate_health_factor",
                    "description": "Calculate Health Factor and liquidation price for a specific collateral and debt position.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "collateral_amount": {"type": "number", "description": "Amount of collateral"},
                            "debt_amount": {"type": "number", "description": "Amount of debt"},
                            "liquidation_threshold": {"type": "number", "default": 0.75, "description": "Liquidation threshold (e.g. 0.75 for SOL)"},
                            "current_price": {"type": "number", "description": "Current asset price in USD"}
                        },
                        "required": ["collateral_amount", "debt_amount"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "query_loan_database",
                    "description": "Query loan positions filtered by health factor ceiling and minimum collateral size.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "SOL-USDT"},
                            "max_health_factor": {"type": "number", "default": 1.15},
                            "min_collateral_usd": {"type": "number", "default": 0.0}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "categorize_wallets_by_danger_and_importance",
                    "description": "Categorizes accounts by importance (Whales >=$1M), herd risk (price clusters), and danger tiers (CRITICAL HF<1.0, HAZARDOUS HF<1.08, WATCHLIST HF<1.15). Calculates exact margin top-up needed for whales to reach safe HF 1.20.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "SOL-USDT"},
                            "target_safe_hf": {"type": "number", "default": 1.20, "description": "Target safe health factor (default 1.20)"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "simulate_loan_rescue",
                    "description": "Simulates targeted margin top-up for whales or partial close factor liquidations, calculating total liquidation dump USD averted.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "SOL-USDT"},
                            "target_wallet_prefix": {"type": "string", "description": "Wallet address or mask prefix to rescue"},
                            "topup_usd": {"type": "number", "default": 0.0, "description": "USD collateral top-up amount"},
                            "partial_close_factor": {"type": "number", "default": 0.0, "description": "Partial liquidation factor (e.g. 0.50 for 50% close)"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "update_loan_position",
                    "description": "Upsert or modify a loan position in the database with strict guardrails.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "wallet": {"type": "string", "description": "Wallet address"},
                            "collateral_asset": {"type": "string", "default": "SOL-USDT"},
                            "collateral_amount": {"type": "number"},
                            "debt_asset": {"type": "string", "default": "USDC"},
                            "debt_amount": {"type": "number"},
                            "liquidation_threshold": {"type": "number"},
                            "liquidation_bonus": {"type": "number"}
                        },
                        "required": ["wallet", "collateral_asset", "collateral_amount", "debt_asset", "debt_amount"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "publish_to_blackboard",
                    "description": "Publishes an event to the shared blackboard for other agents.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "act": {"type": "string", "enum": ["inform", "alert", "propose", "support", "challenge", "question", "ack", "withdraw"]},
                            "topic": {"type": "string", "description": "Domain topic (e.g. liquidation_risk, cluster_alert, whale_spotted, loan_rescue_proposal)"},
                            "message": {"type": "string", "description": "Prose message for other agents"},
                            "urgency": {"type": "string", "enum": ["low", "normal", "high", "critical"], "default": "normal"},
                            "thread_id": {"type": "string", "description": "Thread ID if replying (leave empty for fresh ALERT/PROPOSE/INFORM)"},
                            "replies_to": {"type": "string", "description": "Event ID being responded to (required for non-fresh acts)"},
                            "to": {"type": "array", "items": {"type": "string"}, "description": "Target agent names (e.g. ['vulture', 'general'])"}
                        },
                        "required": ["act", "topic", "message"]
                    }
                }
            }
        ]

        tool_map = {
            "forecast_risk_impact": lambda asset=None: self._tool_forecast_risk_impact(
                asset=asset or constants.SYMBOL
            ),
            "get_risk_summary": lambda asset=None: self.calculator.get_risk_summary(
                self.current_price, asset=constants.normalize_symbol(asset or constants.SYMBOL)
            ),
            "categorize_wallets_by_danger_and_importance": lambda asset=None, target_safe_hf=1.20: self.calculator.categorize_wallets_by_danger_and_importance(
                self.current_price, asset=constants.normalize_symbol(asset or constants.SYMBOL), target_safe_hf=target_safe_hf
            ),
            "simulate_loan_rescue": lambda asset=None, target_wallet_prefix=None, topup_usd=0.0, partial_close_factor=0.0: self.calculator.simulate_loan_rescue(
                self.current_price, asset=constants.normalize_symbol(asset or constants.SYMBOL), target_wallet_prefix=target_wallet_prefix, topup_usd=topup_usd, partial_close_factor=partial_close_factor
            ),
            "build_death_queue": lambda asset=None, buffer_pct=constants.DEATH_QUEUE_BUFFER_PCT: self.calculator.build_death_queue(
                self.current_price, asset=constants.normalize_symbol(asset or constants.SYMBOL), buffer_pct=buffer_pct
            ),
            "detect_clusters": lambda asset=None, radius=constants.CLUSTER_RADIUS_USD, max_hf=constants.ALERT_THRESHOLD_HF: self.calculator.detect_clusters(
                self.current_price, asset=constants.normalize_symbol(asset or constants.SYMBOL), radius=radius, max_hf=max_hf
            ),
            "predict_liquidation_sequence": lambda asset=None, price_drop_pct=0.10, steps=5: self.calculator.predict_liquidation_sequence(
                self.current_price, asset=constants.normalize_symbol(asset or constants.SYMBOL), price_drop_pct=price_drop_pct, steps=steps
            ),
            "query_loan_database": lambda asset=None, max_health_factor=1.15, min_collateral_usd=0.0: db_setup.get_loan_risk_for_asset(
                constants.normalize_symbol(asset or constants.SYMBOL), max_health_factor=max_health_factor
            ),
            "update_loan_position": lambda **kwargs: self.calculator.update_loan_position(**kwargs),
            "publish_to_blackboard": lambda **kwargs: self._tool_publish_to_blackboard(**kwargs),
        }

        self.llm_engine = LLMEngine(
            system_prompt=system_prompt,
            tools=tools,
            tool_map=tool_map,
            logger_name="undertaker",
            model=self._llm_model,
            api_key=self._llm_api_key,
            base_url=self._llm_base_url,
        )

    def _message_mislabels_units(self, message: str, collateral_usd: float) -> bool:
        """
        Fix: detect an LLM-authored message that tags a figure as $M/million
        when the real underlying value is nowhere near a million dollars.
        
        Only checks for MISLABELING of the GLOBAL collateral figure, not cluster data.
        """
        if not message:
            return False
        
        import re
        
        # If global collateral is >= $1M, no mislabeling possible
        if collateral_usd >= 1_000_000:
            return False
        
        # If global collateral is 0 or very small, check if the message is about clusters
        # that legitimately have millions
        message_lower = message.lower()
        
        # Cluster-specific patterns that indicate legitimate million-dollar values
        cluster_patterns = [
            "cluster contains",
            "cluster with", 
            "cluster holding",
            "liquidation cluster",
            "clusters detected",
            "cluster details",
            "clusters_count",
            "total_collateral_dump_usd",
            "collateral dump",
            "cluster of",
            "clusters identified",
            "cluster at",
            "cluster near",
            "cluster consisting",
            "wall at",
            "liquidation wall",
            "death queue",
            "positions clustered",
        ]
        
        # Check if message is about clusters
        is_cluster_message = any(pattern in message_lower for pattern in cluster_patterns)
        
        if is_cluster_message:
            # Extract any $M figures from the message
            million_matches = re.findall(r'\$?([\d,]+\.?\d*)\s*(?:m\b|million)', message, re.IGNORECASE)
            if million_matches:
                try:
                    value_str = million_matches[0].replace(',', '')
                    value = float(value_str)
                    # If the cluster mentions $1M+, it's legitimate cluster data
                    if value >= 1.0:
                        # Verify the message isn't mislabeling global collateral
                        # Check if the message explicitly mentions "total_collateral_at_risk" or similar
                        global_terms = [
                            "total_collateral_at_risk",
                            "total collateral at risk",
                            "system-wide collateral",
                            "global collateral",
                            "overall collateral",
                            "total loan collateral",
                        ]
                        if any(term in message_lower for term in global_terms):
                            # It's referencing global collateral with $M but global is < $1M -> mislabel
                            return True
                        return False  # Legitimate cluster data
                except (ValueError, TypeError):
                    pass
            # If the cluster message doesn't have $M figures, it's fine
            return False
    
        # If the message mentions "total_collateral_at_risk" or similar with $M but global is under $1M -> mislabel
        global_terms = [
            "total_collateral_at_risk",
            "total collateral at risk",
            "system-wide collateral",
            "global collateral",
            "overall collateral",
            "total loan collateral",
            "at-risk collateral",
            "collateral at risk",
        ]
        
        # Only check if the message explicitly references global metrics
        is_global_ref = any(term in message_lower for term in global_terms)
        if not is_global_ref:
            return False
        
        # Check for $M/million in the message
        if not re.search(r'\$?[\d,]+\.?\d*\s*(?:m\b|million)', message, re.IGNORECASE):
            return False
        
        # If we get here, the message references global collateral with $M but global is under $1M
        return collateral_usd < 1_000_000

    def _tool_publish_to_blackboard(self, **kwargs) -> str:
        """Tool for Undertaker LLM to publish an Event to the blackboard.
        Retries once if the blackboard rejects due to stale price, by updating the price
        from the error message and re-publishing.
        """
        logger.debug(f"publish_to_blackboard called with kwargs: {kwargs}")

        # Extract and validate required fields
        act = kwargs.get('act')
        topic = kwargs.get('topic')
        message = kwargs.get('message')
        if act is None or topic is None or message is None:
            raise ValueError(
                f"Missing required arguments: act={act}, topic={topic}, message={message}. "
                f"Received kwargs: {kwargs}"
            )

        urgency = kwargs.get('urgency', 'normal')

        # ---- GUARD: Undertaker cannot close a case — only General can ----
        if topic and str(topic).lower() in ("close_case", "final_summary"):
            logger.warning("[undertaker] LLM attempted to publish '%s' — only General can close cases. Blocked.", topic)
            return "Error: Only the General agent can close a case. Publish a liquidation_risk or status_update topic instead."

        thread_id = kwargs.get('thread_id')
        replies_to = kwargs.get('replies_to')
        to = kwargs.get('to')

        # Helper to do the actual publish (to avoid duplicate code)
        def _do_publish(price_override: Optional[float] = None) -> Event:
            # If price_override is given, use it for the risk summary and metrics
            price = price_override if price_override is not None else self.current_price
            act_enum = coerce_act(act, topic, replies_to=replies_to)
            urgency_enum = coerce_urgency(urgency)
            to_tuple = tuple(to) if to else None

            # Enforce alert cooldown on repetitive alerts
            if act_enum == Act.ALERT:
                price_delta = abs(price - self._last_alert_state.get("price", 0.0)) / max(price, 1.0)
                tick_delta = self.tick - self._last_alert_state.get("tick", -999)
                if tick_delta < constants.ALERT_COOLDOWN_TICKS and price_delta < constants.RE_ALERT_PRICE_DELTA_PCT:
                    return None  # suppressed, we'll handle it later

            risk_summary = self.calculator.get_risk_summary(price, asset=constants.normalize_symbol(constants.SYMBOL))

            # Fix 6B: Insolvency guard
            collateral = risk_summary.get("total_collateral_at_risk_usd", 0.0)
            debt = risk_summary.get("total_debt_at_risk_usd", 0.0)
            data_integrity_warning = False
            if isinstance(debt, (int, float)) and isinstance(collateral, (int, float)):
                if debt > collateral * 1.5:
                    logger.error(
                        "[undertaker] INSOLVENCY DETECTED: debt %.2f exceeds collateral %.2f — capping at 1.5x.",
                        debt, collateral,
                    )
                    debt = collateral * 1.5
                    risk_summary["total_debt_at_risk_usd"] = debt
                    data_integrity_warning = True

            clean_message = sanitize_message_body(message or "")
            template_body = render_undertaker_alert_body(risk_summary, asset=constants.SYMBOL, price=price)

            if not clean_message or len(clean_message) < 20:
                clean_message = template_body
            elif self._message_mislabels_units(clean_message, collateral):
                logger.warning(
                    "[undertaker] LLM message falsely labeled a sub-$1M figure as $M/millions "
                    "(collateral=%.2f) — using deterministic template instead.",
                    collateral,
                )
                clean_message = template_body

            metrics_snapshot = {
                "asset": constants.SYMBOL,
                "current_price": round(price, 2),
                "classification": self.current_classification,
                "loans_at_risk": risk_summary.get("loans_at_risk", 0),
                "loans_liquidatable": risk_summary.get("loans_liquidatable", 0),
                "total_loans": risk_summary.get("total_loans", 0),
                "total_collateral_at_risk_usd": risk_summary.get("total_collateral_at_risk_usd", 0.0),
                "estimated_liquidation_dump_usd": risk_summary.get("estimated_liquidation_dump_usd", 0.0),
                "closest_liquidation_price": risk_summary.get("closest_liquidation_price"),
                "avg_health_factor": risk_summary.get("avg_health_factor"),
                "data_integrity_warning": data_integrity_warning,
                "forecast_price": round(self.forecast_price, 2),
                "forecast_low": round(self.forecast_low, 2),
                "forecast_high": round(self.forecast_high, 2),
                "forecast_timeframe": self.forecast_timeframe,
                "forecast_direction": self.forecast_direction,
            }

            return bus.publish(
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

        # First attempt with current price
        try:
            event = _do_publish()
            if event is None:
                return f"Alert suppressed: cooldown active."
            self._last_alert_state["tick"] = self.tick
            return f"Successfully published event {event.id} on thread {event.thread_id}."
        except Exception as e:
            error_msg = str(e)
            # Check if it's a stale price error and extract the expected price
            if "Price stale" in error_msg:
                import re
                match = re.search(r"expected ~([\d.]+)", error_msg)
                if match:
                    expected_price = float(match.group(1))
                    logger.warning(
                        f"🔄 Price stale (current={self.current_price}, expected={expected_price}). "
                        f"Updating state and retrying publish..."
                    )
                    # Update the agent's price state
                    self.current_price = expected_price
                    self.forecast_price = expected_price
                    self.forecast_low = expected_price
                    self.forecast_high = expected_price
                    # Retry once with the updated price
                    try:
                        event = _do_publish(price_override=expected_price)
                        if event is None:
                            return f"Alert suppressed: cooldown active after price update."
                        self._last_alert_state["tick"] = self.tick
                        return f"Successfully published event {event.id} on thread {event.thread_id} (price updated to ${expected_price:,.2f})."
                    except Exception as retry_e:
                        return f"Error publishing to blackboard after price update: {str(retry_e)}"
            # Not a stale price error, re-raise or return the error
            return f"Error publishing to blackboard: {error_msg}"


    def on_publish(self, event: Event):
        """Override to add diagnostic logging on the undertaker's own logger."""
        self.sync_state_from_event(event)

        if self._is_addressed_to_self(event):
            super().on_publish(event)
            return

        # Suppress General's verdicts to prevent ping-pong once case is resolved
        if event.sender == "general" and event.topic in {"cascade_forecast", "close_case", "final_summary"}:
            logger.debug(f"⏭️  Ignoring General verdict: topic={event.topic}")
            return

        relevant = self.is_relevant(event)
        logger.debug(
            f"📨 on_publish: sender={event.sender}, topic={event.topic}, "
            f"urgency={event.urgency.value}, act={event.act.value}, "
            f"relevant={relevant}"
        )
        if relevant:
            if self._is_redundant_pending_event(event):
                logger.info(
                    f"  ⏭️ [{self.name}] ignoring redundant event on thread {event.thread_id} "
                    f"(same signal already pending: {event.topic})"
                )
                return
            self._pending[event.thread_id] = event
            logger.info(
                f"📬 Coalesced event on thread {event.thread_id[:8]} "
                f"(act={event.act.value}, urgency={event.urgency.value}, "
                f"sender={event.sender}) — pending queue size: {len(self._pending)}"
            )
            if event.sender == "user" or event.urgency in (Urgency.HIGH, Urgency.CRITICAL) or self._is_addressed_to_self(event):
                self.wake()

    async def _tick(self):
        """Main Undertaker Tick Loop."""
        logger.debug(
            f"tick #{self.tick} | pending={len(self._pending)} | "
            f"thinking={self._thinking} | price=${self.current_price:,.2f}"
        )

        # Process any pending queued events from blackboard triggers
        if self.llm_enabled and self.llm_engine and not self._thinking:
            if self._pending:
                logger.info(
                    f"[{self.name}] Processing {len(self._pending)} pending event(s) at tick #{self.tick}"
                )
            await self.process_pending_events(bus, self.llm_engine)

        # Routine self-scan: only publish if there is a MATERIAL delta in risk or long heartbeat interval
        if self.tick > 0 and self.tick % constants.UNDERTAKER_ROUTINE_INTERVAL == 0 and not self._thinking:
            try:
                risk = self.calculator.get_risk_summary(
                    self.current_price, asset=constants.normalize_symbol(constants.SYMBOL)
                )
                loans_at_risk = int(risk.get("loans_at_risk") or 0)
                dump_usd = float(risk.get("estimated_liquidation_dump_usd") or 0.0)

                # Check if risk has changed meaningfully since last routine publication
                last_loans = self._last_alert_state.get("routine_loans", -1)
                last_dump = self._last_alert_state.get("routine_dump", -1.0)
                last_pub_tick = self._last_alert_state.get("routine_tick", -999)

                loans_delta = abs(loans_at_risk - last_loans) if last_loans >= 0 else loans_at_risk
                dump_delta_pct = (abs(dump_usd - last_dump) / max(last_dump, 1.0)) if last_dump > 0 else 1.0
                ticks_since_last = self.tick - last_pub_tick

                # Only publish if initial scan, material delta (>=5 loans or >=15% dump), or heartbeat cadence (>=40 ticks)
                is_material = (
                    last_loans == -1
                    or loans_delta >= 5
                    or dump_delta_pct >= 0.15
                    or ticks_since_last >= 40
                )

                if (loans_at_risk > 0 or dump_usd > 0) and is_material:
                    self._last_alert_state["routine_loans"] = loans_at_risk
                    self._last_alert_state["routine_dump"] = dump_usd
                    self._last_alert_state["routine_tick"] = self.tick

                    bus.publish(
                        act="inform",
                        topic="liquidation_risk",
                        message=(
                            f"Routine scan tick #{self.tick}: {loans_at_risk} loans at risk, "
                            f"${dump_usd:,.0f} potential dump, price ${self.current_price:,.2f}"
                        ),
                        sender=self.name,
                        tick=self.tick,
                        urgency="low" if not is_material or ticks_since_last >= 40 else "normal",
                        metrics={
                            "asset": constants.SYMBOL,
                            "current_price": round(self.current_price, 2),
                            "classification": self.current_classification,
                            "loans_at_risk": loans_at_risk,
                            "loans_liquidatable": int(risk.get("loans_liquidatable") or 0),
                            "total_loans": int(risk.get("total_loans") or 0),
                            "total_collateral_at_risk_usd": round(float(risk.get("total_collateral_at_risk_usd") or 0.0), 2),
                            "estimated_liquidation_dump_usd": round(dump_usd, 2),
                            "closest_liquidation_price": round(float(risk.get("closest_liquidation_price") or 0.0), 2),
                            "avg_health_factor": round(float(risk.get("avg_health_factor") or 1.5), 3),
                            "routine_scan": True,
                        },
                    )
                    logger.info(
                        f"[undertaker] routine scan: {loans_at_risk} at-risk loans, ${dump_usd:,.0f} dump pressure"
                    )
            except Exception as e:
                logger.debug("[undertaker] routine scan failed: %s", e)

    def after_llm_loop(self, event: Event, outcome: Dict[str, Any]) -> None:
        super().after_llm_loop(event, outcome)
        if outcome.get("published") or outcome.get("suppressed"):
            return

        raw_prose = " ".join(str(outcome.get("last_content") or "").split())
        if not raw_prose or raw_prose.strip().upper() == "NO":
            logger.info(f"🤐 [{self.name}] Deliberately abstained on {event.topic} (output='{raw_prose}').")
            outcome["suppressed"] = True
            return

        # When the agent abstains from publishing to the blackboard, DO NOT publish "did not respond".
        # Abstaining is a deliberate decision, not an error.
        outcome["suppressed"] = True
        return

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Returns runtime state and metric snapshot for Undertaker."""
        snapshot = super().get_state_snapshot()
        try:
            summary = self.calculator.get_risk_summary(current_price=self.current_price, asset=constants.SYMBOL)
            closest_p = summary.get("closest_liquidation_price")
            snapshot["metrics"] = {
                "total_loans": summary.get("total_loans", 0),
                "loans_at_risk": summary.get("loans_at_risk", 0),
                "closest_liquidation_price": round(float(closest_p), 2) if closest_p is not None else 0.0,
                "estimated_liquidation_dump_usd": round(float(summary.get("estimated_liquidation_dump_usd") or 0.0), 2),
                "avg_health_factor": summary.get("avg_health_factor", 1.5),
                "forecast_price": round(self.forecast_price, 2),
                "forecast_low": round(self.forecast_low, 2),
                "forecast_high": round(self.forecast_high, 2),
                "forecast_timeframe": self.forecast_timeframe,
            }
        except Exception as e:
            logger.debug(f"Undertaker snapshot metrics error: {e}")
            snapshot["metrics"] = {
                "total_loans": 0,
                "loans_at_risk": 0,
                "closest_liquidation_price": 0.0,
                "estimated_liquidation_dump_usd": 0.0,
            }
        return snapshot


    async def run(self):
        logger.info(
            f"Undertaker Agent Started | LLM={'ON' if self.llm_enabled else 'OFF'}"
        )
        while not self.shutdown:
            # Always tick (either event-driven or routine wakeup)
            try:
                await self._tick()
            except Exception:
                logger.exception(f"💥 [{self.name}] _tick() crashed — recovering, not exiting run loop")
            finally:
                self.tick += 1

            wake_evt = self._get_wake_event()
            try:
                # Wait for a blackboard push, but wake up at least every tick_seconds
                # so routine scans fire even in dead-quiet markets.
                await asyncio.wait_for(wake_evt.wait(), timeout=float(self.tick_seconds))
                wake_evt.clear()
            except asyncio.TimeoutError:
                pass  # timeout = routine wakeup, continue loop normally
            except asyncio.CancelledError:
                break


def main():
    parser = argparse.ArgumentParser(description="CASCADE Undertaker Agent")
    parser.add_argument("--interval", type=int, default=constants.TICK_SECONDS)
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM")
    args = parser.parse_args()

    agent = UndertakerAgent(tick_seconds=args.interval, llm_enabled=not args.no_llm)
    asyncio.run(agent.run())


if __name__ == "__main__":
    main()