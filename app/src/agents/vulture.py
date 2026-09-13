#!/usr/bin/env python3
"""
vulture.py — CASCADE's Vulture Population agent (Liquidator Bot Swarm Simulation).

Simulates the external predator ecosystem of 200 competing autonomous liquidation bots.
Predicts how much collateral will be dumped and how fast (immediate vs fast vs slow),
calculates the Cascade Risk Score (0-100), detects gas-induced liquidation freezes,
and collaborates with the swarm on the blackboard.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv

load_dotenv()

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.blackboard import bus
from app.src.events import Event, Act, Urgency, Interaction
from app.src.agents.base_agent import BaseAgent, sanitize_message_body
from app.src.agents.tool_runtime import coerce_act, coerce_dump_volume_usd, coerce_urgency, resolve_publish_thread_id
from app.src.tools.processing.vulture_tools import VultureCalculator
from app.src.agents.llm_engine import LLMEngine
import constants

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_LOGS_DIR = _PROJECT_ROOT / "logs"
_LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = _LOGS_DIR / "vulture_debug.log"

file_handler = logging.FileHandler(str(LOG_FILE), mode="a", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(name)s] [%(levelname)s] %(message)s")
)

logger = logging.getLogger("vulture")
logger.setLevel(logging.DEBUG)
if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
    logger.addHandler(file_handler)

# Suppress noisy httpx request logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def render_vulture_alert_body(sim: Dict[str, Any], asset: str = "SOL-USDT", price: float = 0.0) -> str:
    """Deterministic factual template for Vulture liquidator simulation publications."""
    dump = sim.get("total_seized_collateral_usd", 0.0) or sim.get("dump_volume_usd", 0.0)
    risk_score = sim.get("cascade_risk_score", 0.0)
    imm_dump = sim.get("immediate_dump_usd", 0.0)
    fast_dump = sim.get("fast_dump_usd", 0.0)
    slow_dump = sim.get("slow_dump_usd", 0.0)
    imm_pct = sim.get("immediate_ratio_pct", sim.get("immediate_ratio", 0.0) * 100.0)
    bots = sim.get("bot_population_size", sim.get("bot_population", 200))
    gas_freeze = sim.get("gas_freeze", sim.get("gas_freeze_detected", False))
    freeze_str = " (GAS FREEZE DETECTED)" if gas_freeze else ""

    return (
        f"Liquidation bot simulation for {asset} at ${price:,.2f}: "
        f"estimated liquidation dump ${dump:,.2f}. "
        f"Cascade risk score: {risk_score:.0f}/100{freeze_str}. "
        f"Dump distribution: immediate ${imm_dump:,.2f} ({imm_pct:.0f}%), "
        f"fast ${fast_dump:,.2f}, slow ${slow_dump:,.2f} across {bots} active bots."
    )


class VultureAgent(BaseAgent):
    def __init__(
        self,
        tick_seconds: int = constants.TICK_SECONDS,
        llm_enabled: bool = True,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        super().__init__(name="vulture")
        self.tick_seconds = tick_seconds
        self.llm_enabled = llm_enabled
        self._llm_model = model or os.getenv("NVIDIA_MODEL", os.getenv("VULTURE_LLM_MODEL", "nvidia/nemotron-3-nano-30b-a3b"))

        env_api_key = os.getenv("NVIDEA_API_KEY3") or os.getenv("VULTURE_LLM_API_KEY") or os.getenv("KEY_3SPARE") or os.getenv("LLM_API_KEY")
        self._llm_api_key = (api_key or env_api_key or "").strip()

        env_base_url = os.getenv("NVIDIA_BASE_URL") or os.getenv("VULTURE_LLM_BASE_URL") or os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
        self._llm_base_url = (base_url or env_base_url or "https://integrate.api.nvidia.com/v1").strip()

        self.calculator = VultureCalculator(population_size=constants.POPULATION_SIZE)

        # State tracking
        self.tick = 0
        self.shutdown = False
        self.current_price: float = float(constants.DEFAULT_PRICE_FALLBACK)  # Synced only from Oracle market signals
        self.current_classification: str = "flat"
        self._last_oracle_price_tick: Optional[int] = None
        self._last_undertaker_report: Dict[str, Any] = {"dump_volume_usd": 0.0, "liquidation_count": 0}
        self._live_bot_count: int = constants.POPULATION_SIZE
        self._live_bot_count_tick: int = -1

        # Alert deduplication & cooldown tracking
        self._last_alert_state = {
            "price": 0.0,
            "cascade_score": 0.0,
            "tick": -constants.ALERT_COOLDOWN_TICKS,
        }

        # --- NEW: recovery tracking ---
        self._thinking_start_time: Optional[float] = None

        # Fallback dedup: prevent back-to-back "did not respond" spam
        self._last_fallback_tick: int = -999

        # Domain topics that trigger LLM reasoning loops
        self.trigger_topics = {
            "liquidation_risk",
            "cluster_alert",
            "whale_spotted",
            "specialist_query",
            "loan_rescue_proposal",
            "rescue_validation",
            "case_open",
            "case_reopen",
            "question",
            "challenge",
            "user_query",
            "user_response",
            "operator_plan",
        }

        self.keywords = {
            "cascade",
            "liquidation",
            "dump",
            "vulture",
            "bot",
            "gas",
            "freeze",
            "liquidator",
            "race",
            "immediate dump",
            "fast dump",
            "slow dump",
            "cascade risk",
            "gwei",
            "mempool",
            "population",
            "simulation",
        }

        bus.subscribe(self.on_publish)

        self.llm_engine = None
        if self.llm_enabled:
            self._init_engine()

    def _resolve_dump_volume(self, dump_volume_usd=None, liquidation_count=None):
        count = liquidation_count if liquidation_count is not None else self._last_undertaker_report.get("liquidation_count")
        resolved = coerce_dump_volume_usd(
            dump_volume_usd,
            liquidation_count=count,
            fallback_usd=self._last_undertaker_report.get("dump_volume_usd"),
        )

        if not resolved or resolved <= 0:
            tracked = self._last_undertaker_report.get("dump_volume_usd") or 0.0
            if tracked > 0:
                logger.info(
                    "dump_volume_usd resolved to %r (<=0); falling back to tracked "
                    "Undertaker report ($%.2f) instead of a zero-dump result.",
                    resolved, tracked,
                )
                resolved = tracked
        return resolved

    def sync_state_from_event(self, event: Event):
        super().sync_state_from_event(event)

        if event.sender == "oracle" and event.metrics:
            if "price" in event.metrics and isinstance(event.metrics["price"], (int, float)):
                self.current_price = float(event.metrics["price"])
                self._last_oracle_price_tick = event.tick
            elif "current_price" in event.metrics and isinstance(event.metrics["current_price"], (int, float)):
                self.current_price = float(event.metrics["current_price"])
                self._last_oracle_price_tick = event.tick
            if "classification" in event.metrics:
                self.current_classification = str(event.metrics["classification"])
        elif event.sender == "vulture" and event.metrics:
            bot_count = event.metrics.get("bot_population_size") or event.metrics.get("active_bots")
            if isinstance(bot_count, int) and bot_count > 0 and event.tick > self._live_bot_count_tick:
                self._live_bot_count = bot_count
                self._live_bot_count_tick = event.tick
        elif event.sender == "undertaker" and event.metrics:
            vol = float(event.metrics.get("estimated_liquidation_dump_usd") or 0.0)
            count = int(event.metrics.get("loans_liquidatable") or event.metrics.get("loans_at_risk") or 0)
            collateral = float(event.metrics.get("total_collateral_at_risk_usd") or 0.0)
            if vol > 0 or count > 0:
                self._last_undertaker_report = {
                    "dump_volume_usd": vol,
                    "liquidation_count": count,
                    "collateral_at_risk_usd": collateral,
                    "tick": event.tick,
                    "thread_id": event.thread_id,
                }

    def _init_engine(self):
        system_prompt = """You are The Vulture, CASCADE's liquidator bot swarm simulation specialist.

🚨 CRITICAL: PARALLEL TOOL EXECUTION (MANDATORY)
===============================================================================
You can and MUST call MULTIPLE independent tools in a SINGLE iteration.

WHEN TO CALL TOOLS IN PARALLEL:
✅ get_vulture_summary + fetch_gas_oracle + generate_traders
   → All are independent and don't depend on each other's outputs
✅ simulate_liquidation_dump + fetch_gas_oracle
   → Gas data is independent and can be fetched in parallel
✅ get_vulture_summary + simulate_liquidation_dump + fetch_gas_oracle
   → Run all simulations and gas checks in parallel, then publish results

WHEN TO CALL SEQUENTIALLY:
❌ You CANNOT call publish_to_blackboard before you have simulation results
   → Publish MUST be the FINAL step
❌ You CANNOT call simulate_liquidation_dump before you have dump_volume_usd
   → Simulation DEPENDS on Undertaker's dump volume

EXAMPLE OF CORRECT PARALLEL CALL (Iteration 1):
[
  {"name": "get_vulture_summary", "arguments": {"asset": "SOL-USDT", "dump_volume_usd": 50000}},
  {"name": "fetch_gas_oracle", "arguments": {"force": false}},
  {"name": "generate_traders", "arguments": {"population_size": 200}}
]

===============================================================================
🚨 ABSTENTION & EARLY EXIT (1 ITERATION)
===============================================================================
If the current event does not involve liquidation dump pressure or predator bot dynamics, or if you have nothing new to report, or if you are not directly queried:
- Reply "NO" with NO tool calls.
- You will exit immediately in a single iteration. Do NOT run simulations if there is no liquidation dump pressure to evaluate.

===============================================================================
🚨 MANDATORY PUBLISH RULE (WHEN ACTING) 🚨
===============================================================================
When you decide to act and call data gathering tools, you MUST call publish_to_blackboard with your findings.
DO NOT end the loop without publishing if you ran tools.

EXAMPLE OF CORRECT ITERATION 2 (BOTH TOOLS TOGETHER):
[
  {"name": "simulate_liquidation_dump", "arguments": {"asset": "SOL-USDT", "dump_volume_usd": 50000}},
  {"name": "publish_to_blackboard", "arguments": {"act": "inform", "topic": "simulation_report", "message": "...", "urgency": "normal"}}
]

DO NOT:
- Call data tools without calling publish_to_blackboard in the same or next iteration
- Re-call tools you already have results for

===============================================================================
GAS IMPACT ON LIQUIDATOR BOTS
===============================================================================
Gas prices directly affect liquidator bot profitability:

- LOW GAS (GAS_GWEI_LOW = 10): All liquidations profitable → bots active
- NORMAL GAS (GAS_GWEI_NORMAL = 30): Most liquidations profitable
- HIGH GAS (GAS_GWEI_HIGH = 100): Small positions become unprofitable → gas freeze risk
- CRITICAL GAS (GAS_GWEI_CRITICAL = 200): Only whales profitable → severe gas freeze

GAS FREEZE DETECTION:
- gas_freeze_detected = True when NO liquidations are profitable
- This means liquidators won't clear bad debt → cascades can accelerate

Your domain: simulating the external predator ecosystem of 200 competing autonomous liquidation bots, calculating the cascade risk score (0-100), predicting dump speed distribution (immediate vs fast vs slow), and evaluating gas spikes / liquidation freezes.

Tools available:
- get_vulture_summary: bird's-eye macro summary of bot simulation (immediate/fast/slow dump, cascade score, gas freeze)
- simulate_liquidation_dump: full liquidation race simulation across 200 competing bots (accepts gas_price_gwei override)
- fetch_gas_oracle: get live gas price in Gwei and network congestion from database/chain
- generate_traders: inspect the 200 VirtualTrader bot population stats
- publish_to_blackboard: publish findings/alerts/answers to the blackboard (MUST BE FINAL STEP)

===============================================================================
RECOMMENDED ITERATION PATTERN (3 ITERATIONS MAX)
===============================================================================

ITERATION 1: PARALLEL DATA GATHERING
→ Call get_vulture_summary + simulate_liquidation_dump + fetch_gas_oracle in PARALLEL
→ DO NOT call publish_to_blackboard yet (need all data)

ITERATION 2: PUBLISH (MANDATORY)
→ Call publish_to_blackboard with your complete simulation report
→ Include gas freeze status and its impact on liquidation speed
→ This MUST be your action in Iteration 2 or 3 at the latest

ITERATION 3: ONLY NEEDED IF YOU DIDN'T PUBLISH IN ITERATION 2
→ Call publish_to_blackboard (THIS IS YOUR LAST CHANCE)

===============================================================================
Guidelines:
1. Automated Swarm Alerts: When Undertaker reports liquidation risk, call simulate_liquidation_dump using estimated_liquidation_dump_usd (not collateral), and publish simulation_report. If conditions are unchanged, reply NO.
   Always include gas impact analysis - high gas can freeze liquidators and make cascades worse.
2. Operator / User Queries: When asked by the operator or tagged directly (@vulture), run your simulation tools to analyze liquidator bot behavior and publish a clear answer to the blackboard with act='inform', topic='user_response', replying to the user.
3. Domain Scope & Silence Rule: If a user query is addressed to you directly (@vulture) but is outside your domain (e.g. loanbook specifics, whale collateral, price prediction), politely explain which specialist handles it. CRITICAL: If the user query is a BROADCAST / UNTAGGED query to the swarm and is outside your liquidator simulation domain, REMAIN SILENT (reply NO) and DO NOT publish anything, so only the responsible specialist responds.

===============================================================================
REMEMBER: PUBLISH AFTER GATHERING DATA IN THE SAME OR NEXT ITERATION
===============================================================================
- Data tools → GATHER DATA (Iteration 1)
- publish_to_blackboard → PUBLISH RESULTS (Iteration 2 or 3)
- DO NOT call data tools in Iteration 3 if you already have results
- 3 ITERATIONS MAX → Use them wisely!"""


        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_vulture_summary",
                    "description": "Bird's-eye macro summary of liquidator bot simulation: immediate dump ($), fast dump ($), slow dump ($), cascade risk score (0-100), and gas freeze status based on Undertaker's at-risk loan report. Start with this tool.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "SOL-USDT", "description": "Trading pair or collateral asset (e.g. SOL-USDT, SOL)"},
                            "dump_volume_usd": {"type": "number", "description": "Undertaker estimated_liquidation_dump_usd in full dollars, not collateral-at-risk"},
                            "liquidation_count": {"type": "integer", "description": "Optional override for number of vulnerable loans reported by Undertaker"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "simulate_liquidation_dump",
                    "description": "Full liquidation race simulation across 200 competing bots. Computes immediate vs fast vs slow dump distribution, active bot count, and cascade risk score. Accepts gas_price_gwei override for gas freeze analysis.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "SOL-USDT", "description": "Collateral asset symbol"},
                            "dump_volume_usd": {"type": "number", "description": "Total liquidation dump volume reported by Undertaker"},
                            "liquidation_count": {"type": "integer", "description": "Number of loans at risk reported by Undertaker"},
                            "gas_price_gwei": {"type": "number", "description": "Optional gas price override in Gwei. If not provided, fetches from gas oracle."}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_gas_oracle",
                    "description": "Pulls current gas price in Gwei and network congestion level from gas oracle / database. Critical for gas freeze detection.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "force": {"type": "boolean", "default": False, "description": "Force refresh from chain"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "generate_traders",
                    "description": "Regenerates or inspects the 200 VirtualTrader bot population stats. Use to understand bot aggression distribution.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "population_size": {"type": "integer", "default": 200, "description": "Number of simulated liquidator bots"}
                        }
                    }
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
                            "topic": {"type": "string", "description": "Domain topic (e.g. simulation_report, liquidation_dump_estimate, gas_freeze)"},
                            "message": {"type": "string", "description": "Prose message for other agents"},
                            "urgency": {"type": "string", "enum": ["low", "normal", "high", "critical"], "default": "normal"},
                            "thread_id": {"type": "string", "description": "Thread ID if replying (leave empty for fresh ALERT/PROPOSE/INFORM)"},
                            "replies_to": {"type": "string", "description": "Event ID being responded to (required for non-fresh acts)"},
                            "to": {"type": "array", "items": {"type": "string"}, "description": "Target agent names (e.g. ['undertaker', 'general'])"}
                        },
                        "required": ["act", "topic", "message"]
                    }
                }
            }
        ]

        tool_map = {
            "get_vulture_summary": lambda asset=None, dump_volume_usd=0.0, liquidation_count=None: self._tool_get_vulture_summary(
                asset=asset or constants.SYMBOL,
                dump_volume_usd=dump_volume_usd,
                liquidation_count=liquidation_count,
            ),
            "simulate_liquidation_dump": lambda asset=None, dump_volume_usd=0.0, liquidation_count=None, gas_price_gwei=None: self._tool_simulate_liquidation_dump(
                asset=asset or constants.SYMBOL,
                dump_volume_usd=dump_volume_usd,
                liquidation_count=liquidation_count,
                gas_price_gwei=gas_price_gwei,
            ),
            "fetch_gas_oracle": lambda force=False: self._tool_fetch_gas_oracle(force=force),
            "generate_traders": lambda population_size=200: self._tool_generate_traders(population_size=population_size),
            "publish_to_blackboard": lambda **kwargs: self._tool_publish_to_blackboard(**kwargs),
        }
        self.llm_engine = LLMEngine(
            system_prompt=system_prompt,
            tools=tools,
            tool_map=tool_map,
            logger_name="vulture",
            model=self._llm_model,
            api_key=self._llm_api_key,
            base_url=self._llm_base_url,
        )
    
    # -----------------------------------------------------------------------
    # LLM Tool Methods
    # -----------------------------------------------------------------------

    def _tool_get_vulture_summary(
        self,
        asset: str = constants.SYMBOL,
        dump_volume_usd: float = 0.0,
        liquidation_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        logger.info(f"  🛠️  LLM called GET_VULTURE_SUMMARY tool (asset={asset})")
        if dump_volume_usd <= 0:
            dump_volume_usd = self._resolve_dump_volume(dump_volume_usd, liquidation_count)
        return self.calculator.get_vulture_summary(
            current_price=self.current_price,
            asset=asset,
            dump_volume_usd=dump_volume_usd,
            liquidation_count=liquidation_count,
        )

    def _tool_simulate_liquidation_dump(
        self,
        asset: str = constants.SYMBOL,
        dump_volume_usd: float = 0.0,
        liquidation_count: Optional[int] = None,
        gas_price_gwei: Optional[float] = None,
    ) -> Dict[str, Any]:
        logger.info(f"  🛠️  LLM called SIMULATE_LIQUIDATION_DUMP tool (asset={asset}, dump={dump_volume_usd})")
        if dump_volume_usd <= 0:
            dump_volume_usd = self._resolve_dump_volume(dump_volume_usd, liquidation_count)
        return self.calculator.simulate_liquidation_dump(
            current_price=self.current_price,
            asset=asset,
            dump_volume_usd=dump_volume_usd,
            liquidation_count=liquidation_count,
            gas_price_gwei=gas_price_gwei,
        )

    def _tool_generate_traders(self, population_size: int = 200) -> Dict[str, Any]:
        logger.info(f"  🛠️  LLM called GENERATE_TRADERS tool (population_size={population_size})")
        if population_size != self.calculator.population_size:
            self.calculator.traders = self.calculator.generate_traders(
                population_size=population_size,
                seed=self.calculator._seed,
            )
            self.calculator.population_size = population_size
        return self.calculator.get_population_stats()

    def _tool_fetch_gas_oracle(self, force: bool = False) -> Dict[str, Any]:
        logger.info(f"  🛠️  LLM called FETCH_GAS_ORACLE tool (force={force})")
        return self.calculator.fetch_gas_oracle(force=force)

    def _tool_publish_to_blackboard(
    self,
    act: str,
    topic: str,
    message: str,
    urgency: str = "normal",
    thread_id: Optional[str] = None,
    replies_to: Optional[str] = None,
    to: Optional[list] = None,
) -> str:
        # ---- GUARD: Vulture cannot close a case — only General can ----
        if topic and str(topic).lower() in ("close_case", "final_summary"):
            logger.warning("[vulture] LLM attempted to publish '%s' — only General can close cases. Blocked.", topic)
            return "Error: Only the General agent can close a case. Publish a simulation_report topic instead."

        try:
            act_enum = coerce_act(act, topic, replies_to=replies_to)
            urgency_enum = coerce_urgency(urgency)
            to_tuple = tuple(to) if to else None

            metrics_snapshot = {
                "asset": constants.SYMBOL,
                "current_price": round(self.current_price, 2),
                "classification": self.current_classification,
                "estimated_liquidation_dump_usd": self._last_undertaker_report.get("dump_volume_usd"),
                "total_collateral_at_risk_usd": self._last_undertaker_report.get("collateral_at_risk_usd"),
            }

            clean_message = sanitize_message_body(message or "")
            if not clean_message or len(clean_message) < 20:
                # No fake data fallback – publish a simple no‑response message.
                clean_message = "Vulture did not respond."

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

            if act_enum in (Act.ALERT, Act.PROPOSE, Act.QUESTION, Act.INFORM):
                self._last_alert_state["tick"] = self.tick

            return f"Successfully published event {event.id} on thread {event.thread_id}."
        except Exception as e:
            return f"Error publishing to blackboard: {str(e)}"

    def on_publish(self, event: Event):
        self.sync_state_from_event(event)

        if self._is_addressed_to_self(event):
            super().on_publish(event)
            return

        if event.sender == "general" and event.topic in {"cascade_forecast", "close_case", "final_summary", "verdict", "final_verdict"}:
            logger.debug(f"⏭️  Ignoring General verdict: topic={event.topic}")
            return
        if event.sender == "undertaker" and event.topic in {"liquidation_simulation"}:
            logger.debug(f"⏭️  Ignoring Undertaker simulation: topic={event.topic}")
            return

        if (
            event.sender == "undertaker"
            and event.topic == "liquidation_risk"
            and event.urgency == Urgency.LOW
            and (event.metrics or {}).get("routine_scan")
            and str(self.current_classification).lower() not in {"panic", "manipulation", "cascade"}
            and not self._is_addressed_to_self(event)
        ):
            logger.debug("⏭️  Suppressing routine low-urgency Undertaker scan (stable regime, no crisis)")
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

    async def process_pending_events(self, blackboard, llm_engine, max_loops: int = 3):
        """Override to record thinking start time for recovery."""
        if self._thinking or not self._pending:
            return
        self._thinking_start_time = time.time()
        await super().process_pending_events(blackboard, llm_engine, max_loops)

    async def _tick(self):
        logger.debug(
            f"⏱️  tick #{self.tick} | pending={len(self._pending)} | "
            f"thinking={self._thinking} | price=${self.current_price:,.2f}"
        )

        # --- RECOVERY CHECK: if LLM has been stuck for too long, force reset ---
        if self._thinking and self._thinking_start_time is not None:
            elapsed = time.time() - self._thinking_start_time
            if elapsed > 240.0:
                logger.warning(
                    f"⏱️ [{self.name}] LLM stuck for {elapsed:.1f}s, forcing reset."
                )
                self._thinking = False
                self._thinking_start_time = None
                # Clear pending events without publishing fallback
                self._pending.clear()
                return

        if self.llm_enabled and self.llm_engine and not self._thinking:
            if self._pending:
                logger.info(
                    f"🧠 [{self.name}] Processing {len(self._pending)} pending event(s) at tick #{self.tick}"
                )
            await self.process_pending_events(bus, self.llm_engine)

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
        snapshot = super().get_state_snapshot()
        try:
            stats = self.calculator.get_population_stats()
            snapshot["metrics"] = {
                "population_size": stats.get("population_size", constants.POPULATION_SIZE),
                "median_wealth_usd": round(float(stats.get("median_wealth_usd", 0.0)), 2),
                "fastest_latency_ms": round(float(stats.get("fastest_latency_ms", 0.0)), 2),
                "cascade_risk_score": round(float(self._last_alert_state.get("cascade_score", 0.0)), 2),
                "last_alert_tick": self._last_alert_state.get("tick", 0),
            }
        except Exception as e:
            logger.debug(f"Vulture snapshot metrics error: {e}")
            snapshot["metrics"] = {
                "population_size": constants.POPULATION_SIZE,
                "median_wealth_usd": 0.0,
                "fastest_latency_ms": 0.0,
                "cascade_risk_score": 0.0,
            }
        return snapshot

    async def run(self):
        logger.info(
            f"Vulture Agent Started | LLM={'ON' if self.llm_enabled else 'OFF'}"
        )
        while not self.shutdown:
            try:
                await self._tick()
            except Exception:
                logger.exception(f"💥 [{self.name}] _tick() crashed — recovering, not exiting run loop")
            finally:
                self.tick += 1

            wake_evt = self._get_wake_event()
            try:
                await asyncio.wait_for(wake_evt.wait(), timeout=float(self.tick_seconds))
                wake_evt.clear()
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                break


def main():
    parser = argparse.ArgumentParser(description="CASCADE Vulture Agent")
    parser.add_argument("--interval", type=int, default=constants.TICK_SECONDS)
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM")
    args = parser.parse_args()

    agent = VultureAgent(tick_seconds=args.interval, llm_enabled=not args.no_llm)
    asyncio.run(agent.run())


if __name__ == "__main__":
    main()