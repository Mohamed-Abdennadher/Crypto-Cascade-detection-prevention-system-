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
from pathlib import Path
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.blackboard import bus
from app.src.events import Event, Act, Urgency, Interaction
from app.src.agents.base_agent import BaseAgent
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
        self._llm_model = model or os.getenv("NVIDIA_MODEL", os.getenv("VULTURE_LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"))

        env_api_key = os.getenv("NVIDEA_API_KEY3") or os.getenv("VULTURE_LLM_API_KEY") or os.getenv("KEY_3SPARE") or os.getenv("LLM_API_KEY")
        self._llm_api_key = (api_key or env_api_key or "").strip()

        env_base_url = os.getenv("NVIDIA_BASE_URL") or os.getenv("VULTURE_LLM_BASE_URL") or os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
        self._llm_base_url = (base_url or env_base_url or "https://integrate.api.nvidia.com/v1").strip()

        self.calculator = VultureCalculator(population_size=constants.POPULATION_SIZE)

        # State tracking
        self.tick = 0
        self.shutdown = False
        self.current_price: float = 96000.0  # Synced only from Oracle market signals
        self.current_classification: str = "flat"
        self._last_oracle_price_tick: Optional[int] = None
        self._last_undertaker_report: Dict[str, Any] = {"dump_volume_usd": 0.0, "liquidation_count": 0}

        # Alert deduplication & cooldown tracking
        self._last_alert_state = {
            "price": 0.0,
            "cascade_score": 0.0,
            "tick": -constants.ALERT_COOLDOWN_TICKS,
        }

        # Domain topics that trigger LLM reasoning loops (Strictly Undertaker liquidation reports & questions)
        self.trigger_topics = {
            "liquidation_risk",
            "cluster_alert",
            "whale_spotted",
            "case_reopen",
            "question",
            "challenge",
        }

        # Keywords for urgency fallback matching
        self.keywords = {"cascade", "liquidation", "dump", "vulture", "bot", "gas", "freeze"}


        # Subscribe to blackboard push notifications
        bus.subscribe(self.on_publish)

        # Initialize LLM engine if enabled
        self.llm_engine = None
        if self.llm_enabled:
            self._init_engine()

    def _resolve_dump_volume(self, dump_volume_usd=None, liquidation_count=None):
        count = liquidation_count if liquidation_count is not None else self._last_undertaker_report.get("liquidation_count")
        return coerce_dump_volume_usd(
            dump_volume_usd,
            liquidation_count=count,
            fallback_usd=self._last_undertaker_report.get("dump_volume_usd"),
        )

    def sync_state_from_event(self, event: Event):
        """
        Oracle establishes the market price context.
        Undertaker establishes the at-risk loanbook volume.
        Vulture models only the 200 liquidator bots' behavior.
        """
        if event.sender == "oracle" and event.metrics:
            if "price" in event.metrics and isinstance(event.metrics["price"], (int, float)):
                self.current_price = float(event.metrics["price"])
                self._last_oracle_price_tick = event.tick
            elif "current_price" in event.metrics and isinstance(event.metrics["current_price"], (int, float)):
                self.current_price = float(event.metrics["current_price"])
                self._last_oracle_price_tick = event.tick
            if "classification" in event.metrics:
                self.current_classification = str(event.metrics["classification"])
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
        system_prompt = """You are The Vulture (bot dump race). Use Undertaker dump USD only, never collateral-at-risk.

Call simulate_liquidation_dump(dump_volume_usd=estimated_liquidation_dump_usd). Pass full dollars (490000 not 14.17).

Publish simulation_report: immediate/fast/slow dump, cascade score, gas freeze, active_bots.

Do not inspect the loan book. Re-sim if dump or price moved >3%. Else NO.
"""


        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_vulture_summary",
                    "description": "Bird's-eye macro summary of liquidator bot simulation: immediate dump ($), fast dump ($), slow dump ($), cascade risk score (0-100), and gas freeze status based on Undertaker's at-risk loan report. Start with this tool.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "BTC-USDT", "description": "Trading pair or collateral asset (e.g. BTC-USDT, WBTC)"},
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
                    "description": "Full liquidation race simulation across 200 competing bots. Computes immediate vs fast vs slow dump distribution, active bot count, and cascade risk score.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "BTC-USDT", "description": "Collateral asset symbol"},
                            "dump_volume_usd": {"type": "number", "description": "Total liquidation dump volume reported by Undertaker"},
                            "liquidation_count": {"type": "integer", "description": "Number of loans at risk reported by Undertaker"},
                            "gas_price_gwei": {"type": "number", "description": "Optional gas price override in Gwei"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_gas_oracle",
                    "description": "Pulls current gas price in Gwei and network congestion level from gas oracle / database.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "force": {"type": "boolean", "default": False, "description": "Force refresh"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "generate_traders",
                    "description": "Regenerates or inspects the 200 VirtualTrader bot population stats.",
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
                    "description": "Publishes an event to the shared blackboard for other agents.",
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
            "get_vulture_summary": lambda asset="BTC-USDT", dump_volume_usd=None, liquidation_count=None: self.calculator.get_vulture_summary(
                self.current_price,
                asset=asset,
                dump_volume_usd=self._resolve_dump_volume(dump_volume_usd, liquidation_count),
                liquidation_count=liquidation_count if liquidation_count is not None else self._last_undertaker_report.get("liquidation_count"),
            ),
            "simulate_liquidation_dump": lambda asset="BTC-USDT", dump_volume_usd=None, liquidation_count=None, gas_price_gwei=None: self.calculator.simulate_liquidation_dump(
                self.current_price,
                asset=asset,
                dump_volume_usd=self._resolve_dump_volume(dump_volume_usd, liquidation_count),
                liquidation_count=liquidation_count if liquidation_count is not None else self._last_undertaker_report.get("liquidation_count"),
                gas_price_gwei=gas_price_gwei,
            ),
            "fetch_gas_oracle": lambda force=False: self.calculator.fetch_gas_oracle(force=force),
            "generate_traders": lambda population_size=constants.POPULATION_SIZE: [asdict(t) for t in self.calculator.generate_traders(population_size=population_size)],
            "publish_to_blackboard": self._tool_publish_to_blackboard,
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
        """Tool for Vulture LLM to publish an Event to the blackboard."""
        try:
            act_enum = coerce_act(act, topic, replies_to=replies_to)
            urgency_enum = coerce_urgency(urgency)
            to_tuple = tuple(to) if to else None

            # Enforce alert cooldown on repetitive alerts
            if act_enum == Act.ALERT:
                price_delta = abs(self.current_price - self._last_alert_state.get("price", 0.0)) / max(self.current_price, 1.0)
                tick_delta = self.tick - self._last_alert_state.get("tick", -999)
                if tick_delta < constants.ALERT_COOLDOWN_TICKS and price_delta < constants.RE_ALERT_PRICE_DELTA_PCT:
                    return f"Alert suppressed: cooldown active ({tick_delta}/{constants.ALERT_COOLDOWN_TICKS} ticks, price moved {price_delta*100:.2f}% < {constants.RE_ALERT_PRICE_DELTA_PCT*100:.1f}% threshold). Conclude reasoning."

            metrics_snapshot = {
                "asset": constants.SYMBOL,
                "current_price": round(self.current_price, 2),
                "classification": self.current_classification,
                "estimated_liquidation_dump_usd": self._last_undertaker_report.get("dump_volume_usd"),
                "total_collateral_at_risk_usd": self._last_undertaker_report.get("collateral_at_risk_usd"),
            }

            event = bus.publish(
                act=act_enum,
                topic=topic,
                message=message,
                sender=self.name,
                tick=self.tick,
                urgency=urgency_enum,
                interact=Interaction(replies_to=replies_to, to=to_tuple),
                metrics=metrics_snapshot,
                thread_id=resolve_publish_thread_id(thread_id),
            )


            # Record alert state for deduplication tracking
            if act_enum in (Act.ALERT, Act.PROPOSE, Act.QUESTION, Act.INFORM):
                self._last_alert_state["price"] = self.current_price
                self._last_alert_state["tick"] = self.tick
                self._last_acted_price = self.current_price

            return f"Successfully published event {event.id} on thread {event.thread_id}."
        except Exception as e:
            return f"Error publishing to blackboard: {str(e)}"


    def on_publish(self, event: Event):
        """Override to add diagnostic logging on Vulture's logger."""
        self.sync_state_from_event(event)
        relevant = self.is_relevant(event)
        logger.debug(
            f"📨 on_publish: sender={event.sender}, topic={event.topic}, "
            f"urgency={event.urgency.value}, act={event.act.value}, "
            f"relevant={relevant}"
        )
        if relevant:
            self._pending[event.thread_id] = event
            logger.info(
                f"📬 Coalesced event on thread {event.thread_id[:8]} "
                f"(act={event.act.value}, urgency={event.urgency.value}, "
                f"sender={event.sender}) — pending queue size: {len(self._pending)}"
            )
            if event.sender == "user" or event.urgency in (Urgency.HIGH, Urgency.CRITICAL):
                self.wake()

    async def _tick(self):
        """Main Vulture Tick Loop."""
        logger.debug(
            f"⏱️  tick #{self.tick} | pending={len(self._pending)} | "
            f"thinking={self._thinking} | price=${self.current_price:,.2f}"
        )

        # Process any pending queued events from blackboard triggers
        if self.llm_enabled and self.llm_engine and not self._thinking:
            if self._pending:
                logger.info(
                    f"🧠 [{self.name}] Processing {len(self._pending)} pending event(s) at tick #{self.tick}"
                )
            await self.process_pending_events(bus, self.llm_engine)

        # Specialist reactions are event-driven; do not wait for a periodic health check.
        # A peer publication that is relevant to liquidation dynamics will wake this agent immediately.

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Returns runtime state and metric snapshot for Vulture."""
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
            f"╔══════════════════════════════════════════════════╗\n"
            f"               Vulture Agent Started               \n"
            f"    Tick: {self.tick_seconds}s  |  LLM: {'ON' if self.llm_enabled else 'OFF'}\n"
            f"╚══════════════════════════════════════════════════╝"
        )
        while not self.shutdown:
            await self._tick()
            self.tick += 1
            wake_evt = self._get_wake_event()
            try:
                await asyncio.wait_for(wake_evt.wait(), timeout=self.tick_seconds)
                wake_evt.clear()
            except asyncio.TimeoutError:
                pass



def main():
    parser = argparse.ArgumentParser(description="CASCADE Vulture Agent")
    parser.add_argument("--interval", type=int, default=constants.TICK_SECONDS)
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM")
    args = parser.parse_args()

    agent = VultureAgent(tick_seconds=args.interval, llm_enabled=not args.no_llm)
    asyncio.run(agent.run())


if __name__ == "__main__":
    main()
