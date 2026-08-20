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
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.blackboard import bus
from app.src.events import Event, Act, Urgency, Interaction
from app.src.agents.base_agent import BaseAgent
from app.src.agents.tool_runtime import coerce_act, coerce_urgency, resolve_publish_thread_id
from app.src.tools.processing.undertaker_tools import UndertakerCalculator
from app.src.agents.llm_engine import LLMEngine
import constants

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
        self._llm_model = model or os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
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
        self.current_price: float = 96000.0  # Synced only from Oracle market signals
        self.current_classification: str = "flat"
        self._last_oracle_price_tick: Optional[int] = None

        # Alert deduplication & cooldown tracking
        self._last_alert_state = {
            "price": 0.0,
            "loans_at_risk": 0,
            "tick": -constants.ALERT_COOLDOWN_TICKS,
        }

        # Domain topics that trigger LLM reasoning loops (Only Oracle market shocks and direct inquiries)
        self.trigger_topics = {
            "pattern_alert",
            "case_reopen",
            "whale_spotted",
            "question",
            "challenge",
        }

        # Keywords for urgency fallback matching
        self.keywords = {"panic", "cascade", "liquidation", "death_queue", "cluster"}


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
        """
        if event.sender != "oracle":
            return
        if event.metrics:
            if "price" in event.metrics and isinstance(event.metrics["price"], (int, float)):
                self.current_price = float(event.metrics["price"])
                self._last_oracle_price_tick = event.tick
            elif "current_price" in event.metrics and isinstance(event.metrics["current_price"], (int, float)):
                self.current_price = float(event.metrics["current_price"])
                self._last_oracle_price_tick = event.tick
            if "classification" in event.metrics:
                self.current_classification = str(event.metrics["classification"])

    def _init_engine(self):
        system_prompt = """You are The Undertaker (loan book). Call get_risk_summary then publish liquidation_risk.

Keep dump vs collateral distinct:
- total_collateral_at_risk_usd = full at-risk collateral
- estimated_liquidation_dump_usd = expected seized sell (close factor)
Never label dump as collateral. Walls ≠ live Oracle price.

Re-run and publish if Oracle price moved >3%. If unchanged at this price, reply NO.
"""


        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_risk_summary",
                    "description": "Bird's-eye macro summary: total loans, loans at risk (HF<1.15), liquidatable count (HF<1.0), whales count (>=$1M), total collateral/debt at risk, estimated liquidation dump in USD, closest liquidation price, and data_source ('db'|'mock'|'synthetic'). Start with this tool.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "BTC-USDT", "description": "Trading pair or collateral asset (e.g. BTC-USDT, WBTC)"}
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
                            "asset": {"type": "string", "default": "BTC-USDT", "description": "Collateral asset symbol"},
                            "buffer_pct": {"type": "number", "default": 0.10, "description": "Price buffer fraction (e.g. 0.10 = 10%)"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "detect_clusters",
                    "description": "Groups vulnerable loans (HF <= 1.15) into price buckets (default $500 radius) to detect liquidation walls.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "BTC-USDT", "description": "Collateral asset symbol"},
                            "radius": {"type": "number", "default": 500.0, "description": "Price bucket radius in USD"},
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
                            "asset": {"type": "string", "default": "BTC-USDT", "description": "Collateral asset symbol"},
                            "price_drop_pct": {"type": "number", "default": 0.10, "description": "Simulated drop fraction (0.10 = 10%)"},
                            "steps": {"type": "integer", "default": 5, "description": "Number of intermediate price drop steps"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_gas_impact",
                    "description": "Evaluates whether gas price spikes create a 'gas freeze' where liquidators lose economic incentive to clear bad debt.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string", "default": "BTC-USDT", "description": "Collateral asset symbol"},
                            "gas_price_gwei": {"type": "number", "description": "Optional gas price in Gwei"}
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
                            "liquidation_threshold": {"type": "number", "default": 0.75, "description": "Liquidation threshold (e.g. 0.75 for WBTC)"},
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
                            "asset": {"type": "string", "default": "BTC-USDT"},
                            "max_health_factor": {"type": "number", "default": 1.15},
                            "min_collateral_usd": {"type": "number", "default": 0.0}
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
                            "collateral_asset": {"type": "string", "default": "BTC-USDT"},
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
                            "topic": {"type": "string", "description": "Domain topic (e.g. liquidation_risk, cluster_alert, whale_spotted)"},
                            "message": {"type": "string", "description": "Prose message for other agents"},
                            "urgency": {"type": "string", "enum": ["low", "normal", "high", "critical"], "default": "normal"},
                            "thread_id": {"type": "string", "description": "Thread ID if replying (leave empty for fresh ALERT/PROPOSE/INFORM)"},
                            "replies_to": {"type": "string", "description": "Event ID being responded to (required for non-fresh acts)"},
                            "to": {"type": "array", "items": {"type": "string"}, "description": "Target agent names (e.g. ['oracle'])"}
                        },
                        "required": ["act", "topic", "message"]
                    }
                }
            }
        ]

        tool_map = {
            "get_risk_summary": lambda asset="BTC-USDT": self.calculator.get_risk_summary(self.current_price, asset=asset),
            "build_death_queue": lambda asset="BTC-USDT", buffer_pct=constants.DEATH_QUEUE_BUFFER_PCT: self.calculator.build_death_queue(self.current_price, asset=asset, buffer_pct=buffer_pct),
            "detect_clusters": lambda asset="BTC-USDT", radius=constants.CLUSTER_RADIUS_USD, max_hf=constants.ALERT_THRESHOLD_HF: self.calculator.detect_clusters(self.current_price, asset=asset, radius=radius, max_hf=max_hf),
            "predict_liquidation_sequence": lambda asset="BTC-USDT", price_drop_pct=0.10, steps=5: self.calculator.predict_liquidation_sequence(self.current_price, asset=asset, price_drop_pct=price_drop_pct, steps=steps),
            "get_gas_impact": lambda asset="BTC-USDT", gas_price_gwei=None: self.calculator.get_gas_impact(self.current_price, asset=asset, gas_price_gwei=gas_price_gwei),
            "calculate_health_factor": lambda collateral_amount, debt_amount, liquidation_threshold=0.75, current_price=None: self.calculator.calculate_health_factor(collateral_amount, debt_amount, liquidation_threshold, current_price or self.current_price),
            "query_loan_database": lambda asset="BTC-USDT", max_health_factor=constants.ALERT_THRESHOLD_HF, min_collateral_usd=0.0: self.calculator.query_loan_database(self.current_price, asset=asset, max_health_factor=max_health_factor, min_collateral_usd=min_collateral_usd),
            "update_loan_position": lambda **kwargs: self.calculator.update_loan_position(**kwargs),
            "publish_to_blackboard": self._tool_publish_to_blackboard,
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
        """Tool for Undertaker LLM to publish an Event to the blackboard."""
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

            risk_summary = self.calculator.get_risk_summary(self.current_price, asset=constants.SYMBOL)
            metrics_snapshot = {
                "asset": constants.SYMBOL,
                "current_price": round(self.current_price, 2),
                "classification": self.current_classification,
                "loans_at_risk": risk_summary.get("loans_at_risk", 0),
                "loans_liquidatable": risk_summary.get("loans_liquidatable", 0),
                "total_loans": risk_summary.get("total_loans", 0),
                "total_collateral_at_risk_usd": risk_summary.get("total_collateral_at_risk_usd", 0.0),
                "estimated_liquidation_dump_usd": risk_summary.get("estimated_liquidation_dump_usd", 0.0),
                "closest_liquidation_price": risk_summary.get("closest_liquidation_price"),
                "avg_health_factor": risk_summary.get("avg_health_factor"),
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
        """Override to add diagnostic logging on the undertaker's own logger."""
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
        """Main Undertaker Tick Loop."""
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

        # Specialist reactions are event-driven; do not wait for a routine scan cadence.
        # New risk context is processed as soon as a relevant peer publishes to the blackboard.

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
            f"╔══════════════════════════════════════════════════╗\n"
            f"               Undertaker Agent Started            \n"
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
    parser = argparse.ArgumentParser(description="CASCADE Undertaker Agent")
    parser.add_argument("--interval", type=int, default=constants.TICK_SECONDS)
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM")
    args = parser.parse_args()

    agent = UndertakerAgent(tick_seconds=args.interval, llm_enabled=not args.no_llm)
    asyncio.run(agent.run())


if __name__ == "__main__":
    main()
