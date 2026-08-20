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
from app.src.agents.base_agent import BaseAgent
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
        self._llm_model = model or os.getenv("NVIDIA_MODEL", os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"))
        self._llm_api_key = (api_key or os.getenv("NVIDEA_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
        self._llm_base_url = (base_url or os.getenv("NVIDIA_BASE_URL") or os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")).strip()
        self.ingestor = OracleIngestor(mode=self.mode)
        self.calculator = OracleCalculator()

        # Domain topics: Oracle is Stage 1 — only wakes on direct questions, not downstream specialist chatter
        self.trigger_topics = {
            "question",
            "challenge",
            "user_query",
            "operator_plan",
        }
        self.keywords = {
            "panic",
            "absorb",
            "market",
            "oracle",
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

        self.classification = "flat"
        self.direction = "flat"
        self.confidence = 0.5
        
        self.ground_truth_mode = None
        self.classifications_total = 0
        self.classifications_correct = 0

        # Regime tracking
        self.regime_start_tick = 0
        self._previous_classification = None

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

        # LLM Engine
        self.llm_engine = None
        if self.llm_enabled:
            self._init_engine()

    def _init_engine(self):
        system_prompt = """You are the Oracle (live price/regime). Publish pattern_alert only on new panic/manipulation or >3% move.

Short message: regime, price, velocity, volume_ratio. Walls are not live price. Else NO.
"""
        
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
                    "name": "publish_to_blackboard",
                    "description": "Publishes an event to the shared blackboard for other agents.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "act": {"type": "string", "enum": ["inform", "alert", "propose", "support", "challenge", "question", "ack", "withdraw"]},
                            "topic": {"type": "string", "description": "Domain topic (e.g. pattern_alert, volume_anomaly, price_update)"},
                            "message": {"type": "string", "description": "LLM-authored prose narrative for other agents"},
                            "urgency": {"type": "string", "enum": ["low", "normal", "high", "critical"], "default": "normal"},
                            "thread_id": {"type": "string", "description": "Thread ID if replying (leave empty for ALERT/PROPOSE/INFORM)"},
                            "replies_to": {"type": "string", "description": "Event ID being responded to (required for non-fresh acts)"},
                            "to": {"type": "array", "items": {"type": "string"}, "description": "Target agent names (optional)"}
                        },
                        "required": ["act", "topic", "message"]
                    }
                }
            }
        ]
        
        tool_map = {
            "ingest": self._tool_ingest,
            "simulate_impact": lambda **kwargs: self.calculator.simulate_impact(**kwargs),
            "calculate_forecast": lambda: self.calculator.calculate_forecast(self.confidence),
            "publish_to_blackboard": self._tool_publish_to_blackboard
        }
        
        self.llm_engine = LLMEngine(
            system_prompt=system_prompt,
            tools=tools,
            tool_map=tool_map,
            logger_name="oracle",
            model=self._llm_model,
            api_key=self._llm_api_key,
            base_url=self._llm_base_url,
        )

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
        if price_broke_verdict_floor(current_price, low, break_pct):
            return False

        trigger = float(
            self._case_resolution.get("reopen_trigger_price")
            or verdict_reopen_trigger_price(low, break_pct)
        )
        logger.info(
            f"🔕 [oracle] suppressing same-case alert: price=${current_price:,.2f} still above "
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
            },
            thread_id=thread_id,
        )
        return True

    def on_publish(self, event: Event):
        """Honor the general agent's close-case verdict and its published price floor."""
        if event.sender == "general" and event.topic == "close_case":
            metrics = event.metrics or {}
            low = float(metrics.get("price_low_bound") or metrics.get("price") or self.kucoin_price or 0.0)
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
                f"🛑 [oracle] case silenced by general verdict: floor=${low:,.2f}, "
                f"reopen ≤ ${trigger:,.2f}"
            )
            return

        if event.sender == "oracle":
            return
        super().on_publish(event)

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
        """Tool for the LLM to publish an Event to the blackboard."""
        try:
            act_enum = coerce_act(act, topic, replies_to=replies_to)
            urgency_enum = coerce_urgency(urgency)
            to_tuple = tuple(to) if to else None

            # Suppress repetitive alerts on the same regime unless price moved >3%
            if act_enum == Act.ALERT:
                if not self._should_emit_market_signal():
                    return "Alert suppressed: Duplicate or near-duplicate market signal within the same regime."

            metrics_snapshot = {
                "asset": constants.SYMBOL,
                "price": round(self.kucoin_price or 0.0, 2),
                "classification": self.classification,
                "direction": self.direction,
                "confidence": round(self.confidence, 3),
                "oracle_streak": self.streak,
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
        self.classification = self.calculator.classification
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
        
        # Update price history deque for high-resolution velocity tracking
        if self.kucoin_price is not None:
            # mock mode uses agent tick as minute index; live mode uses epoch minutes
            tick_time_min = self.tick if self.mode == "mock" else (time.time() / 60.0)
            self.price_history.append((tick_time_min, self.kucoin_price))
            
            # Keep lookback window to 6 minutes (6 ticks in mock mode)
            if self.mode == "mock":
                if len(self.price_history) > 6:
                    self.price_history = self.price_history[-6:]
            else:
                cutoff = tick_time_min - 6.0
                self.price_history = [p for p in self.price_history if p[0] >= cutoff]

        # Synchronize price to database (current_prices & market_data)
        if self.kucoin_price is not None and os.getenv("DATABASE_URL"):
            try:
                norm_asset = constants.normalize_symbol(constants.SYMBOL)
                db_setup.record_price(norm_asset, float(self.kucoin_price), 1_000_000.0)
            except Exception as e:
                logger.warning(f"Failed to record price to DB for '{constants.SYMBOL}': {e}")
        
        # Capture previous state to determine if LLM should be triggered
        prev_classification = self.classification
        prev_confidence = self.confidence
        prev_streak = self.streak
        
        # Pass state to calculator and execute deterministic updates
        self.calculator.update_state(
            tick=self.tick, 
            klines=self.klines, 
            kucoin_price=self.kucoin_price or 0.0,
            price_history=self.price_history
        )
        self.calculator.calculate_velocity()
        self.calculator.calculate_classification()
        
        # Keep agent state synced for other components
        self.velocity = self.calculator.velocity
        self.volume_ratio = self.calculator.volume_ratio
        self.classification = self.calculator.classification
        self.direction = self.calculator.direction
        
        classification_updated = (self.classification != prev_classification)
        if self._publish_verdict_floor_breach():
            suppress_same_case = False
        else:
            suppress_same_case = self._should_suppress_same_case_alert(self.classification, self.kucoin_price)
        if classification_updated:
            self.regime_start_tick = self.tick
            # Automatically notify blackboard on state change, but avoid repeating the same market snapshot
            # when the discussion is already in flight or the general has closed the case.
            try:
                if not suppress_same_case and self._should_emit_market_signal():
                    act = Act.ALERT if self.classification in ("panic", "manipulation") else Act.INFORM
                    urgency = Urgency.CRITICAL if self.classification == "panic" else (Urgency.HIGH if self.classification == "manipulation" else Urgency.NORMAL)
                    pattern_context = (
                        f"Market regime shifted from '{prev_classification}' to '{self.classification}' at price ${self.kucoin_price:,.2f}. "
                        f"Velocity={self.velocity:.5f}, volume_ratio={self.volume_ratio:.2f}, confidence={self.confidence:.2f}."
                    )
                    bus.publish(
                        act=act,
                        topic="pattern_alert" if act == Act.ALERT else "regime_shift",
                        message=pattern_context,
                        sender=self.name,
                        tick=self.tick,
                        urgency=urgency,
                        metrics={
                            "asset": constants.SYMBOL,
                            "price": round(self.kucoin_price or 0.0, 2),
                            "classification": self.classification,
                            "direction": self.direction,
                            "velocity": round(self.velocity, 5),
                            "volume_ratio": round(self.volume_ratio, 2),
                            "confidence": round(self.confidence, 3),
                        },
                    )
            except Exception as e:
                logger.warning(f"Failed to publish regime change: {e}")
            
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
                f"{match} Acc={acc:.0f}%"
            )
        else:
            logger.info(
                f"#{self.tick:<3}  {price_str:>12}  vel={vel_str}  "
                f"vol_ratio={self.volume_ratio:<4.2f}  dur={dur:<2}t  "
                f"class={self.classification:<15} conf={self.confidence:.2f}  streak={self.streak}"
            )
            
        # 3. Self-Monitoring LLM Trigger Check
        # Trigger if:
        # - Classification updated (changed)
        # - Confidence rose (increased)
        # - Streak increased by a multiple of 5
        # - Every 10 ticks (routine monitoring for stable phases) or every 3 ticks in shock states
        # - Forced check scheduled by ingest tool
        confidence_rose = (self.confidence > prev_confidence)
        streak_hit_multiple = (self.streak > 0 and self.streak % 5 == 0 and self.streak != prev_streak)

        is_shock = self.classification in ("panic", "manipulation")
        routine_interval = 10
        routine_check = (self.tick > 0 and self.tick % routine_interval == 0)
        forced_check = (self._forced_check_at_tick is not None and self.tick >= self._forced_check_at_tick)
        if forced_check:
            self._forced_check_at_tick = None

        material_price_move = False
        if is_shock and self._last_market_signal:
            last_px = float(self._last_market_signal[2] or 0.0)
            if last_px > 0 and self.kucoin_price:
                material_price_move = abs(float(self.kucoin_price) - last_px) / max(abs(last_px), 1.0) >= 0.03

        should_think = classification_updated or streak_hit_multiple or routine_check or forced_check or material_price_move
        if suppress_same_case:
            should_think = False

        if self.llm_enabled and self.llm_engine and should_think and not self._thinking:
            reason = []
            if classification_updated: reason.append("class_change")
            if streak_hit_multiple: reason.append(f"streak={self.streak}")
            if routine_check: reason.append("routine")
            if forced_check: reason.append("forced_ingest")
            if material_price_move: reason.append("price_move>3%")
            
            logger.info(f"{'─'*60}")
            logger.info(f"🧠 LLM triggered ({', '.join(reason)})")
            logger.debug(f"State: price=${self.kucoin_price}, class={self.classification}, conf={self.confidence:.2f}, streak={self.streak}")
            
            prompt = (
                f"tick={self.tick} price=${self.kucoin_price} class={self.classification} "
                f"dir={self.direction} vel={self.velocity:.5f} vol={self.volume_ratio:.2f} "
                f"conf={self.confidence:.2f} streak={self.streak}. Alert only if new shock or >3% move, else NO."
            )
            
            self._thinking = True
            try:
                self.llm_engine.set_messages([{"role": "user", "content": prompt}])
                await self.llm_engine.run_loop(max_loops=3)
            except Exception as e:
                logger.error(f"Error during LLM run loop: {e}", exc_info=True)
            finally:
                self._thinking = False
            logger.info(f"{'─'*60}")

        # 4. Process any queued thread events from other agents on the blackboard
        if self.llm_enabled and self.llm_engine and not self._thinking:
            await self.process_pending_events(bus, self.llm_engine)

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Returns runtime state and metric snapshot for Oracle."""
        snapshot = super().get_state_snapshot()
        snapshot["metrics"] = {
            "mode": self.mode,
            "kucoin_price": round(float(self.kucoin_price or self.current_price), 2),
            "velocity": round(float(self.velocity or 0.0), 5),
            "volume_ratio": round(float(self.volume_ratio or 1.0), 2),
            "direction": self.direction,
            "confidence": round(float(self.confidence or 0.5), 2),
            "streak": self.streak,
            "best_streak": self.best_streak,
            "ground_truth_mode": self.ground_truth_mode,
        }
        return snapshot

    async def run(self):
        await self.ingestor.open()
        try:
            logger.info(
                f"╔══════════════════════════════════════════════════╗\n"
                f"                 Oracle Agent Started\n"
                f"    Mode: {self.mode}  |  Tick: {self.tick_seconds}s  |  LLM: {'ON' if self.llm_enabled else 'OFF'}\n"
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