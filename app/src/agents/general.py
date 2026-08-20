#!/usr/bin/env python3
"""
general.py — CASCADE General / Boss agent.

The General is the supervisory coordinator for the swarm. It does not own
market data or loan data directly; instead it watches the shared blackboard,
assigns trust to peer agents, resolves contradictions, issues commands, and
summarizes the case for the operator.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.agents.base_agent import BaseAgent
from app.src.agents.llm_engine import LLMEngine
from app.src.agents.tool_runtime import (
    coerce_act,
    coerce_dump_volume_usd,
    coerce_urgency,
    normalize_optional_thread_id,
    price_broke_verdict_floor,
    resolve_publish_thread_id,
    verdict_reopen_trigger_price,
    VERDICT_FLOOR_BREAK_PCT,
)
from app.src.blackboard import bus
from app.src.events import Act, Event, Interaction, Urgency
import constants

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_LOGS_DIR = _PROJECT_ROOT / "logs"
_LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = _LOGS_DIR / "general_debug.log"


file_handler = logging.FileHandler(str(LOG_FILE), mode="a", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter("%(asctime)s [%(name)s] [%(levelname)s] %(message)s"))

logger = logging.getLogger("general")
logger.setLevel(logging.DEBUG)
if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
    logger.addHandler(file_handler)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


class GeneralAgent(BaseAgent):
    def __init__(
        self,
        tick_seconds: int = 10,
        llm_enabled: bool = True,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        super().__init__(name="general")
        self.tick_seconds = tick_seconds
        self.llm_enabled = llm_enabled

        self._llm_base_url = (
            base_url
            or os.getenv("NVIDIA_BASE_URL")
            or os.getenv("GENERAL_LLM_BASE_URL")
            or os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
        ).strip()
        self._llm_api_key = (
            api_key
            or os.getenv("NVIDEA_API_KEY4")
            or os.getenv("GENERAL_LLM_API_KEY")
            or os.getenv("LLM_API_KEY")
            or ""
        ).strip()

        is_nvidia = "integrate.api.nvidia.com" in self._llm_base_url.lower()
        default_model = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b") if is_nvidia else os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self._llm_model = (model or os.getenv("GENERAL_MODEL") or default_model).strip()


        self.tick = 0
        self.shutdown = False
        self.current_price: float = 96000.0
        self.current_classification: str = "flat"
        self.active_thread_id: Optional[str] = None
        self.last_summary: str = ""
        self._closed_cases: Dict[str, Dict[str, Any]] = {}
        self._same_incident_tolerance_pct = VERDICT_FLOOR_BREAK_PCT
        self._last_close_event_id: Optional[str] = None

        self._last_cascade_sim: Optional[Dict[str, Any]] = None
        self._last_health: Optional[Dict[str, Any]] = None
        self.trust_scores: Dict[str, float] = {
            "oracle": 1.00,
            "undertaker": 1.00,
            "vulture": 1.00,
            "general": 1.00,
            "system": 0.90,
        }
        self._recent_agent_outcomes: Dict[str, List[bool]] = {name: [] for name in self.trust_scores}

        self.trigger_topics.update({
            "regime_shift",
            "cluster_alert",
            "liquidation_risk",
            "simulation_report",
            "gas_freeze",
            "whale_spotted",
            "air_pocket",
            "challenge",
            "question",
            "final_summary",
            "close_case",
            "case_reopen",
        })
        self.keywords.update({
            "panic",
            "cascade",
            "liquidation",
            "dump",
            "stabilize",
            "absorb",
            "warning",
            "risk",
            "health",
            "rescue",
            "emergency",
            "consensus",
            "close",
        })

        bus.subscribe(self.on_publish)

        self.llm_engine = None
        if self.llm_enabled:
            self._init_engine()

    def sync_state_from_event(self, event: Event):
        if event.metrics:
            if "price" in event.metrics and isinstance(event.metrics["price"], (int, float)):
                self.current_price = float(event.metrics["price"])
            elif "current_price" in event.metrics and isinstance(event.metrics["current_price"], (int, float)):
                self.current_price = float(event.metrics["current_price"])
            if "classification" in event.metrics:
                self.current_classification = str(event.metrics["classification"])

    def _record_agent_outcome(self, sender: str, outcome: bool, scope_ok: bool = True, contradiction: bool = False):
        if sender == self.name:
            return
        score = self.trust_scores.get(sender, 1.0)
        if outcome:
            score += 0.08
        else:
            score -= 0.12
        if not scope_ok:
            score -= 0.10
        if contradiction:
            score -= 0.12
        self.trust_scores[sender] = max(0.0, min(1.0, score))
        self._recent_agent_outcomes.setdefault(sender, []).append(outcome and scope_ok and not contradiction)
        if len(self._recent_agent_outcomes[sender]) > 8:
            self._recent_agent_outcomes[sender] = self._recent_agent_outcomes[sender][-8:]

    def _extract_event_price(self, event: Event) -> float:
        metrics = event.metrics or {}
        for key in ("price", "current_price"):
            value = metrics.get(key)
            if isinstance(value, (int, float)):
                return float(value)
        return float(self.current_price)

    def _extract_event_classification(self, event: Event) -> str:
        metrics = event.metrics or {}
        value = metrics.get("classification")
        if value is not None:
            return str(value)
        return str(self.current_classification)

    def _verdict_price_low_bound(self, explicit: Optional[float] = None) -> float:
        close_price = float(self.current_price or 0.0)
        candidates: List[float] = []
        if isinstance(explicit, (int, float)) and float(explicit) > 0:
            candidates.append(float(explicit))
        expected = (self._last_cascade_sim or {}).get("expected_price_after_drop")
        if isinstance(expected, (int, float)) and expected > 0:
            candidates.append(float(expected))
        if close_price > 0:
            candidates.append(close_price)
        return round(min(candidates) if candidates else 0.0, 2)

    def _close_case_band(self, explicit_low: Optional[float] = None) -> Dict[str, float]:
        low = self._verdict_price_low_bound(explicit_low)
        trigger = verdict_reopen_trigger_price(low, self._same_incident_tolerance_pct)
        return {
            "price_low_bound": low,
            "reopen_trigger_price": trigger,
            "threshold_pct": self._same_incident_tolerance_pct,
        }

    def _ingest_case_closed(self, thread_id: str, event: Event):
        resolved = resolve_publish_thread_id(thread_id, fallback=self.active_thread_id)
        metrics = event.metrics or {}
        explicit = metrics.get("price_low_bound")
        band = self._close_case_band(float(explicit) if isinstance(explicit, (int, float)) else None)
        if isinstance(metrics.get("reopen_trigger_price"), (int, float)):
            band["reopen_trigger_price"] = round(float(metrics["reopen_trigger_price"]), 2)
        self._closed_cases[resolved] = {
            "classification": self._extract_event_classification(event),
            "price": self._extract_event_price(event),
            "price_low_bound": band["price_low_bound"],
            "reopen_trigger_price": band["reopen_trigger_price"],
            "threshold_pct": band["threshold_pct"],
            "tick": event.tick,
            "summary": (event.message or "").strip(),
        }
        self._last_close_event_id = event.id
        logger.info(
            f"🧯 [general] closed case on thread {resolved[:8]} after event {event.id[:8]} "
            f"(viable ≥ ${band['price_low_bound']:,.2f}; reopen ≤ ${band['reopen_trigger_price']:,.2f})."
        )

    def _record_case_closed(self, thread_id: str, event: Event):
        self._ingest_case_closed(thread_id, event)

    def _should_suppress_reopen(self, event: Event) -> bool:
        if not event.thread_id:
            return False
        closed = self._closed_cases.get(event.thread_id) or self._closed_cases.get(resolve_publish_thread_id(event.thread_id))
        if closed is None:
            return False
        if event.sender == "general" and event.topic in {"close_case", "final_summary"}:
            return False
        if event.sender == "oracle" and event.topic == "case_reopen":
            self._closed_cases.pop(event.thread_id, None)
            self._closed_cases.pop(resolve_publish_thread_id(event.thread_id), None)
            logger.info(f"🔄 [general] Oracle broke the verdict floor; reopening thread {event.thread_id[:8]}.")
            return False

        current_price = self._extract_event_price(event)
        current_classification = self._extract_event_classification(event)
        low = float(closed.get("price_low_bound") or closed.get("price") or self.current_price or 0.0)
        break_pct = float(closed.get("threshold_pct") or self._same_incident_tolerance_pct)
        prior_class = str(closed.get("classification", self.current_classification))

        if price_broke_verdict_floor(current_price, low, break_pct):
            logger.info(
                f"🔄 [general] re-opening case on thread {event.thread_id[:8]}: "
                f"price ${current_price:,.2f} broke floor ${low:,.2f} by ≥{break_pct:.0f}%."
            )
            self._closed_cases.pop(event.thread_id, None)
            self._closed_cases.pop(resolve_publish_thread_id(event.thread_id), None)
            return False

        if current_classification != prior_class and str(current_classification).lower() in {"panic", "manipulation"}:
            logger.info(f"🔄 [general] re-opening case on thread {event.thread_id[:8]} due to classification change.")
            self._closed_cases.pop(event.thread_id, None)
            self._closed_cases.pop(resolve_publish_thread_id(event.thread_id), None)
            return False

        logger.info(
            f"⛔ [general] suppressing reopen on thread {event.thread_id[:8]}: "
            f"price ${current_price:,.2f} still above reopen trigger "
            f"${float(closed.get('reopen_trigger_price') or verdict_reopen_trigger_price(low, break_pct)):,.2f}."
        )
        return True

    def assess_agent_quality(self, event: Event) -> Dict[str, Any]:
        sender = event.sender
        message = (event.message or "").lower()
        score = self.trust_scores.get(sender, 1.0)
        scope_ok = any(term in message for term in ("liquidation", "dump", "risk", "whale", "price", "health", "cascade", "gas")) or event.topic in self.trigger_topics
        if sender == "oracle":
            scope_ok = scope_ok and ("price" in message or "velocity" in message or "volume" in message or event.topic in {"pattern_alert", "regime_shift", "volume_anomaly"})
        elif sender == "undertaker":
            scope_ok = scope_ok and ("liquidation" in message or "whale" in message or "health" in message or "loan" in message or event.topic in {"liquidation_risk", "cluster_alert", "whale_spotted"})
        elif sender == "vulture":
            scope_ok = scope_ok and ("dump" in message or "bot" in message or "cascade" in message or "gas" in message or event.topic in {"simulation_report", "gas_freeze"})

        contradiction = False
        if event.topic in {"liquidation_risk", "cluster_alert", "simulation_report"}:
            for candidate in self._recent_agent_outcomes:
                if candidate == sender:
                    continue
                if self._recent_agent_outcomes.get(candidate, []):
                    contradiction = len(self._recent_agent_outcomes[candidate]) > 0 and not self._recent_agent_outcomes[candidate][-1]

        result = {
            "sender": sender,
            "score": round(score, 3),
            "scope_ok": bool(scope_ok),
            "contradiction": bool(contradiction),
            "relevance": self.is_relevant(event),
        }
        return result

    def weighted_consensus(self, thread_id: Optional[str] = None) -> Dict[str, Any]:
        tid = normalize_optional_thread_id(thread_id)
        if tid is None:
            tid = self.active_thread_id
        if tid:
            thread_events = bus.get_thread_events(resolve_publish_thread_id(tid))
            if not thread_events:
                thread_events = bus.get_thread_events(tid)
        else:
            thread_events = list(bus.log)[-20:]

        if not thread_events:
            thread_events = list(bus.log)[-20:]

        if not thread_events:
            return {"winner": None, "reason": "No agent opinions to reconcile", "scores": self.trust_scores.copy()}

        score_map: Dict[str, float] = {}
        for event in thread_events:
            sender = event.sender
            score_map[sender] = self.trust_scores.get(sender, 1.0)

        winner = max(score_map.items(), key=lambda x: x[1])[0] if score_map else None
        reason = "Trust-weighted consensus selects the most credible source for this thread."
        if winner is not None:
            reason = f"{winner} is preferred because its domain score is {score_map[winner]:.2f}."

        return {
            "winner": winner,
            "reason": reason,
            "scores": {k: round(v, 3) for k, v in self.trust_scores.items()},
        }

    def _tool_weighted_consensus(self, thread_id: Optional[str] = None) -> Dict[str, Any]:
        return self.weighted_consensus(thread_id=thread_id)

    def _synthesize_specialist_risk(self, thread_id: Optional[str] = None, events: Optional[List[Event]] = None) -> Dict[str, Any]:
        if events is None:
            if not thread_id:
                return {"critical": False, "source_count": 0, "max_cascade_risk_score": 0.0, "dump_volume_usd": 0.0, "immediate_dump_ratio": 0.0, "oracle_price": self.current_price}
            events = bus.get_thread_events(thread_id)

        specialist_events = [e for e in events if e.sender in {"oracle", "undertaker", "vulture"}]
        if not specialist_events:
            return {"critical": False, "source_count": 0, "max_cascade_risk_score": 0.0, "dump_volume_usd": 0.0, "immediate_dump_ratio": 0.0, "oracle_price": self.current_price}

        oracle_event = max((e for e in specialist_events if e.sender == "oracle"), key=lambda e: e.seq, default=None)
        latest_oracle_price = self._extract_event_price(oracle_event) if oracle_event else self.current_price
        max_risk = 0.0
        dump_volume_usd = 0.0
        immediate_ratio = 0.0

        for e in specialist_events:
            metrics = e.metrics or {}
            risk_score = metrics.get("cascade_risk_score")
            if isinstance(risk_score, (int, float)):
                max_risk = max(max_risk, float(risk_score))
            if e.sender == "undertaker":
                dump = metrics.get("estimated_liquidation_dump_usd")
                if isinstance(dump, (int, float)):
                    dump_volume_usd = max(dump_volume_usd, float(dump))
            if e.sender == "vulture":
                dump = metrics.get("estimated_liquidation_dump_usd") or metrics.get("immediate_dump_usd")
                if isinstance(dump, (int, float)):
                    dump_volume_usd = max(dump_volume_usd, float(dump))
                    immediate_ratio = max(immediate_ratio, float(metrics.get("immediate_dump_ratio") or metrics.get("immediate_ratio") or 0.2))

        if max_risk <= 0 and dump_volume_usd <= 0:
            return {"critical": False, "source_count": len(specialist_events), "max_cascade_risk_score": 0.0, "dump_volume_usd": 0.0, "immediate_dump_ratio": 0.0, "oracle_price": latest_oracle_price}

        if immediate_ratio <= 0 and max_risk > 0:
            immediate_ratio = min(1.0, max_risk / 100.0)

        critical = max_risk >= 70.0 or dump_volume_usd >= 1_000_000.0 or immediate_ratio >= 0.5
        return {
            "critical": bool(critical),
            "source_count": len({e.sender for e in specialist_events}),
            "max_cascade_risk_score": round(max_risk, 2),
            "dump_volume_usd": round(dump_volume_usd, 2),
            "immediate_dump_ratio": round(immediate_ratio, 4),
            "oracle_price": latest_oracle_price,
        }

    def _tool_run_cascade_simulation(
        self,
        current_price: float = 96000.0,
        dump_volume_usd: float = 0.0,
        absorption_usd: float = 0.0,
        at_risk_count: int = 0,
        total_loans: int = 1,
        immediate_dump_ratio: float = 0.5,
        asset: str = "BTC-USDT",
    ) -> Dict[str, Any]:
        if absorption_usd <= 0:
            absorption_usd = max(1_000_000.0, current_price * 20.0)

        dump_volume_usd = float(
            coerce_dump_volume_usd(dump_volume_usd, liquidation_count=at_risk_count, fallback_usd=dump_volume_usd)
            or dump_volume_usd
            or 0.0
        )

        excess = max(0.0, dump_volume_usd - absorption_usd)
        price_drop_pct = min(0.2, (excess / absorption_usd) * 0.10 + (immediate_dump_ratio * 0.05))
        expected_price = current_price * (1.0 - price_drop_pct)
        will_cascade = dump_volume_usd > absorption_usd or immediate_dump_ratio > 0.6

        price_levels = [
            round(current_price * (1.0 - step * price_drop_pct / 4.0), 2)
            for step in range(1, 5)
        ]

        result = {
            "asset": asset,
            "current_price": round(current_price, 2),
            "dump_volume_usd": round(dump_volume_usd, 2),
            "absorption_usd": round(absorption_usd, 2),
            "at_risk_count": at_risk_count,
            "total_loans": total_loans,
            "immediate_dump_ratio": round(immediate_dump_ratio, 3),
            "will_cascade": bool(will_cascade),
            "expected_price_drop_pct": round(price_drop_pct * 100.0, 2),
            "expected_price_after_drop": round(expected_price, 2),
            "price_down_sequence": price_levels,
            "recommended_action": "stabilize_with_liquidity_and_pause" if will_cascade else "monitor_and_close_thread",
        }
        self._last_cascade_sim = result
        return result

    def _tool_calculate_health_score(
        self,
        at_risk_count: int = 0,
        total_loans: int = 1,
        immediate_dump_ratio: float = 0.0,
        absorption_stress: float = 0.0,
    ) -> Dict[str, Any]:
        score = 100.0
        score -= (at_risk_count / max(total_loans, 1)) * 30.0
        score -= immediate_dump_ratio * 40.0
        score -= absorption_stress * 30.0
        score = max(0.0, min(100.0, score))
        result = {
            "health_score": round(score, 2),
            "status": "critical" if score < 35 else ("warning" if score < 65 else "stable"),
        }
        self._last_health = result
        return result

    def _tool_generate_rescue_plan(
        self,
        asset: str = "BTC-USDT",
        current_price: float = 96000.0,
        dump_volume_usd: float = 0.0,
        expected_price_drop_pct: float = 0.0,
        will_cascade: bool = False,
        evidence_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Produce a fresh rescue plan grounded in the live evidence rather than a canned action list."""
        context = evidence_summary or (
            "Use the observed dump volume, current price, and expected downside to decide the minimum first-response sequence. "
            "Do not reuse a static template; build the plan from current conditions."
        )
        evidence = {
            "asset": asset,
            "current_price": round(current_price, 2),
            "dump_volume_usd": round(dump_volume_usd, 2),
            "expected_price_drop_pct": round(expected_price_drop_pct, 2),
            "will_cascade": bool(will_cascade),
            "decision_context": context,
            "prompt": (
                "Compose a concise, operational rescue plan in natural language for the swarm. "
                "It must be specific to the live numbers shown here, include immediate actions, follow-up checks, "
                "and explicit close criteria. Base the sequence on current dump size, absorption pressure, and cascade risk; "
                "do not output a fixed template or canned list."
            ),
        }
        return evidence

    def _tool_publish_to_blackboard(
        self,
        act: str,
        topic: str,
        message: str,
        urgency: str = "normal",
        thread_id: Optional[str] = None,
        replies_to: Optional[str] = None,
        to: Optional[List[str]] = None,
    ) -> str:
        try:
            act_enum = coerce_act(act, topic, replies_to=replies_to)
            urgency_enum = coerce_urgency(urgency)
            to_tuple = tuple(to) if to else None
            resolved_thread = resolve_publish_thread_id(thread_id, fallback=self.active_thread_id)
            if topic == "close_case" and str(self.current_classification).lower() in {"panic", "manipulation"}:
                topic = "cascade_forecast"
                message = (message or "") + " [rewritten: case kept OPEN while panic/manipulation is live]"

            metrics = {
                "asset": constants.SYMBOL,
                "price": round(self.current_price, 2),
                "classification": self.current_classification,
                "trust_scores": {k: round(v, 3) for k, v in self.trust_scores.items()},
            }
            if topic == "close_case":
                band = self._close_case_band()
                metrics.update(
                    {
                        "status": "case_closed",
                        **band,
                    }
                )
                floor_note = (
                    f" Verdict viable down to ${band['price_low_bound']:,.2f}. "
                    f"Oracle reopens the debate if price prints ≤ ${band['reopen_trigger_price']:,.2f} "
                    f"({int(band['threshold_pct'])}% through that floor)."
                )
                if "viable down to" not in (message or "").lower():
                    message = (message or "") + floor_note

            event = bus.publish(
                act=act_enum,
                topic=topic,
                message=message,
                sender=self.name,
                tick=self.tick,
                urgency=urgency_enum,
                interact=Interaction(replies_to=replies_to, to=to_tuple),
                metrics=metrics,
                thread_id=resolved_thread,
            )
            self.active_thread_id = event.thread_id
            self._last_acted_price = self.current_price

            return f"Successfully published general event {event.id} on thread {event.thread_id}."
        except Exception as e:
            logger.error(f"Error publishing general event: {e}", exc_info=True)
            return f"Error publishing to blackboard: {str(e)}"



    def _init_engine(self):
        system_prompt = """You are the General, swarm supervisor. Think in natural language.

Use Oracle price, Undertaker estimated_liquidation_dump_usd (not collateral), Vulture dump split.

Tools: run_cascade_simulation, calculate_health_score, generate_rescue_plan, then publish_to_blackboard once.

The published message must be original for this tick: cascade forecast (price path), operator tips, and numbered rescue/monitoring steps grounded in the live dump vs absorption. No canned template.

Do not close while regime is panic/manipulation or price is still dropping >3%. Topic cascade_forecast until stable; close_case only when calm.

On close_case, state the price low bound this verdict still covers. Oracle will reopen if live price breaks that floor by 3%.

Never query loan books or bots. Do not reply NO after tools.
"""


        tools = [
            {
                "type": "function",
                "function": {
                    "name": "weighted_consensus",
                    "description": "Compute the trust-weighted winner for a thread based on agent credibility and recent performance.",
                    "parameters": {"type": "object", "properties": {"thread_id": {"type": "string", "description": "Blackboard thread to evaluate; leave empty for latest thread"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_cascade_simulation",
                    "description": "Estimate whether a dump can cascade by comparing estimated sell pressure to market absorption capacity.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "current_price": {"type": "number", "description": "Current market price"},
                            "dump_volume_usd": {"type": "number", "description": "Reported dump volume in USD"},
                            "absorption_usd": {"type": "number", "description": "Estimated absorbable volume in USD"},
                            "at_risk_count": {"type": "integer", "description": "How many loans are at risk"},
                            "total_loans": {"type": "integer", "description": "Total loan count"},
                            "immediate_dump_ratio": {"type": "number", "description": "Share of dump hitting immediately"},
                            "asset": {"type": "string", "description": "Asset or market pair"},
                        }
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate_health_score",
                    "description": "Compute protocol health score using risk concentration, dump ratio, and absorption stress.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "at_risk_count": {"type": "integer"},
                            "total_loans": {"type": "integer"},
                            "immediate_dump_ratio": {"type": "number"},
                            "absorption_stress": {"type": "number"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "generate_rescue_plan",
                    "description": "Draft an operational rescue plan for the crisis depending on whether the market can absorb the dump.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {"type": "string"},
                            "current_price": {"type": "number"},
                            "dump_volume_usd": {"type": "number"},
                            "expected_price_drop_pct": {"type": "number"},
                            "will_cascade": {"type": "boolean"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "publish_to_blackboard",
                    "description": "Issue a command, challenge, or summary to the swarm on the shared blackboard.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "act": {"type": "string", "enum": ["inform", "alert", "propose", "support", "challenge", "question", "ack", "withdraw"]},
                            "topic": {"type": "string"},
                            "message": {"type": "string"},
                            "urgency": {"type": "string", "enum": ["low", "normal", "high", "critical"]},
                            "thread_id": {"type": "string"},
                            "replies_to": {"type": "string"},
                            "to": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["act", "topic", "message"],
                    },
                },
            },
        ]

        tool_map = {
            "weighted_consensus": lambda thread_id=None: self._tool_weighted_consensus(thread_id=thread_id),
            "run_cascade_simulation": lambda current_price=96000.0, dump_volume_usd=0.0, absorption_usd=0.0, at_risk_count=0, total_loans=1, immediate_dump_ratio=0.5, asset="BTC-USDT": self._tool_run_cascade_simulation(
                current_price=current_price,
                dump_volume_usd=dump_volume_usd,
                absorption_usd=absorption_usd,
                at_risk_count=at_risk_count,
                total_loans=total_loans,
                immediate_dump_ratio=immediate_dump_ratio,
                asset=asset,
            ),
            "calculate_health_score": lambda at_risk_count=0, total_loans=1, immediate_dump_ratio=0.0, absorption_stress=0.0: self._tool_calculate_health_score(
                at_risk_count=at_risk_count,
                total_loans=total_loans,
                immediate_dump_ratio=immediate_dump_ratio,
                absorption_stress=absorption_stress,
            ),
            "generate_rescue_plan": lambda asset="BTC-USDT", current_price=96000.0, dump_volume_usd=0.0, expected_price_drop_pct=0.0, will_cascade=False: self._tool_generate_rescue_plan(
                asset=asset,
                current_price=current_price,
                dump_volume_usd=dump_volume_usd,
                expected_price_drop_pct=expected_price_drop_pct,
                will_cascade=will_cascade,
            ),
            "publish_to_blackboard": self._tool_publish_to_blackboard,
        }

        self.llm_engine = LLMEngine(
            system_prompt=system_prompt,
            tools=tools,
            tool_map=tool_map,
            logger_name="general",
            model=self._llm_model,
            api_key=self._llm_api_key,
            base_url=self._llm_base_url,
        )

    def format_thread_for_llm(self, thread_id: str, blackboard, max_events: int = 3):
        messages = super().format_thread_for_llm(thread_id, blackboard, max_events=max_events)
        extra = (
            "Compose a live cascade briefing (forecast + tips + numbered steps). "
            "Call generate_rescue_plan after simulation/health, then publish_to_blackboard. Do not reply NO."
        )
        if not messages:
            return [{"role": "user", "content": extra}]
        messages[-1]["content"] = messages[-1]["content"] + "\n" + extra
        return messages

    def _pending_dump_usd(self, event: Event) -> float:
        specialist = self._synthesize_specialist_risk(thread_id=event.thread_id)
        metrics = event.metrics or {}
        return max(
            float(specialist.get("dump_volume_usd", 0.0) or 0.0),
            float(metrics.get("estimated_liquidation_dump_usd") or 0.0),
        )

    def _publish_local_verdict(self, event: Event) -> bool:
        """Fallback only if the LLM times out or never publishes."""
        specialist = self._synthesize_specialist_risk(thread_id=event.thread_id)
        metrics = event.metrics or {}
        dump = max(
            float(specialist.get("dump_volume_usd", 0.0) or 0.0),
            float(metrics.get("estimated_liquidation_dump_usd") or 0.0),
        )
        if dump <= 0:
            logger.info("⏳ [general] waiting for Undertaker/Vulture dump USD before verdict")
            return False

        at_risk = int(metrics.get("loans_at_risk") or 23)
        total = int(metrics.get("total_loans") or max(at_risk, 1))
        price = float(specialist.get("oracle_price") or metrics.get("current_price") or self.current_price)
        ratio = float(specialist.get("immediate_dump_ratio") or 0.2)
        sim = self._tool_run_cascade_simulation(
            current_price=price,
            dump_volume_usd=dump,
            absorption_usd=max(1_000_000.0, price * 20.0),
            at_risk_count=max(1, at_risk),
            total_loans=max(1, total),
            immediate_dump_ratio=ratio,
            asset=str(metrics.get("asset") or constants.SYMBOL),
        )
        health = self._tool_calculate_health_score(
            at_risk_count=sim["at_risk_count"],
            total_loans=sim["total_loans"],
            immediate_dump_ratio=sim["immediate_dump_ratio"],
            absorption_stress=max(0.0, (sim["dump_volume_usd"] / max(sim["absorption_usd"], 1.0)) - 1.0),
        )
        will_cascade = bool(sim.get("will_cascade"))
        still_crisis = str(self.current_classification).lower() in {"panic", "manipulation"} or will_cascade
        topic = "cascade_forecast" if still_crisis else "close_case"
        message = (
            f"CASCADE VERDICT: will_cascade={will_cascade}, "
            f"health={health['health_score']} ({health['status']}), "
            f"dump=${sim['dump_volume_usd']:,.0f} vs absorption ${sim['absorption_usd']:,.0f}."
        )
        if still_crisis:
            message += " Case OPEN while panic/manipulation continues."
        logger.info("📣 [general] local verdict (no LLM)")
        result = self._tool_publish_to_blackboard(
            act="inform",
            topic=topic,
            message=message,
            urgency="critical" if will_cascade else "high",
            thread_id=event.thread_id,
        )
        return isinstance(result, str) and result.lower().startswith("successfully")

    async def process_pending_events(self, blackboard, llm_engine, max_loops: int = 4):
        if self._thinking or not self._pending:
            return
        event = max(self._pending.values(), key=lambda e: e.seq)
        if event.sender != "user" and event.topic != "case_reopen" and self._pending_dump_usd(event) <= 0:
            logger.info("⏳ [general] wait for Undertaker/Vulture dump USD before LLM briefing")
            return
        if not llm_engine:
            logger.info("⏳ [general] LLM engine unavailable; briefing stays queued")
            return
        await super().process_pending_events(blackboard, llm_engine, max_loops=max_loops)

    def after_llm_loop(self, event: Event, outcome: Dict[str, Any]) -> None:
        if outcome.get("published"):
            return
        prose = " ".join(str(outcome.get("last_content") or "").split())
        if prose and prose.upper() != "NO":
            still_crisis = str(self.current_classification).lower() in {"panic", "manipulation"}
            logger.info("📣 [general] publishing LLM briefing that omitted publish_to_blackboard")
            self._tool_publish_to_blackboard(
                act="inform",
                topic="cascade_forecast" if still_crisis else "close_case",
                message=prose[:1200],
                urgency="high",
                thread_id=event.thread_id,
            )
            return
        logger.info("📣 [general] LLM missed publish; using numeric fallback")
        sim = self._last_cascade_sim
        health = self._last_health
        if sim is None:
            specialist = self._synthesize_specialist_risk(thread_id=event.thread_id)
            sim = self._tool_run_cascade_simulation(
                current_price=float(specialist.get("oracle_price", self.current_price) or self.current_price),
                dump_volume_usd=float(specialist.get("dump_volume_usd", 0.0) or 0.0),
                absorption_usd=max(1_000_000.0, self.current_price * 20.0),
                at_risk_count=max(1, int((event.metrics or {}).get("loans_at_risk", 0) or 0)),
                total_loans=max(1, int((event.metrics or {}).get("total_loans", 1) or 1)),
                immediate_dump_ratio=float(specialist.get("immediate_dump_ratio", 0.2) or 0.2),
                asset=str((event.metrics or {}).get("asset", constants.SYMBOL) or constants.SYMBOL),
            )
        if health is None:
            health = self._tool_calculate_health_score(
                at_risk_count=int(sim.get("at_risk_count", 0) or 0),
                total_loans=int(sim.get("total_loans", 1) or 1),
                immediate_dump_ratio=float(sim.get("immediate_dump_ratio", 0.0) or 0.0),
                absorption_stress=max(0.0, (float(sim.get("dump_volume_usd", 0.0) or 0.0) / max(float(sim.get("absorption_usd", 1.0) or 1.0), 1.0)) - 1.0),
            )
        will_cascade = bool(sim.get("will_cascade"))
        still_crisis = str(self.current_classification).lower() in {"panic", "manipulation"} or will_cascade
        topic = "cascade_forecast" if still_crisis else "close_case"
        message = (
            f"CASCADE VERDICT (auto): will_cascade={will_cascade}, "
            f"health={health.get('health_score')} ({health.get('status')}), "
            f"dump=${float(sim.get('dump_volume_usd', 0.0) or 0.0):,.0f} vs "
            f"absorption ${float(sim.get('absorption_usd', 0.0) or 0.0):,.0f}."
        )
        if still_crisis:
            message += " Case stays OPEN while panic/manipulation continues."
        logger.info("📣 [general] forcing blackboard verdict because LLM did not publish")
        self._tool_publish_to_blackboard(
            act="inform",
            topic=topic,
            message=message,
            urgency="critical" if will_cascade else "normal",
            thread_id=event.thread_id,
        )

    def on_publish(self, event: Event):
        self.sync_state_from_event(event)

        if event.topic in {"close_case", "final_summary"} and event.sender in {"general", "system"}:
            self._ingest_case_closed(event.thread_id, event)
            return

        if self._should_suppress_reopen(event):
            return

        score_info = self.assess_agent_quality(event)
        if score_info["scope_ok"]:
            self._record_agent_outcome(event.sender, outcome=True, scope_ok=True, contradiction=score_info["contradiction"])
        else:
            self._record_agent_outcome(event.sender, outcome=False, scope_ok=False, contradiction=score_info["contradiction"])

        # Oracle alerts alone must not wake NVIDIA. Verdicts wait for Undertaker/Vulture (any urgency) or the user.
        is_specialist_event = (
            event.sender in {"undertaker", "vulture"}
            and event.topic in {"cluster_alert", "liquidation_risk", "simulation_report", "gas_freeze", "whale_spotted"}
        )
        is_oracle_reopen = event.sender == "oracle" and event.topic == "case_reopen"
        is_direct_or_user_prompt = (
            event.sender == "user"
            or (event.interact.to and self.name in event.interact.to)
            or any(token in (event.message or "").lower() for token in ("general", "boss", "supervisor", "close case", "summary"))
        )

        if self.is_relevant(event) and (is_specialist_event or is_oracle_reopen or is_direct_or_user_prompt):
            self._pending[event.thread_id] = event
            self.active_thread_id = event.thread_id
            logger.info(
                f"📬 [general] Coalesced event on thread {event.thread_id[:8]} "
                f"from {event.sender} (topic={event.topic}, urgency={event.urgency.value})"
            )
            self.wake()

    async def _tick(self):
        if self._thinking or not self._pending:
            return
        if not (self.llm_enabled and self.llm_engine):
            return
        logger.info(f"🧠 [general] processing {len(self._pending)} pending event(s)")
        await self.process_pending_events(bus, self.llm_engine)

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Returns runtime state and metric snapshot for General."""
        snapshot = super().get_state_snapshot()
        active_status = "OPEN CRISIS" if self._pending else "STABLE / MONITORING"
        if self._closed_cases:
            latest_thread = max(self._closed_cases.keys(), key=lambda k: self._closed_cases[k].get("tick", 0), default=None)
            if latest_thread and not self._pending:
                active_status = "CASE RESOLVED & CLOSED"

        snapshot["metrics"] = {
            "trust_scores": {k: round(v, 3) for k, v in self.trust_scores.items()},
            "case_status": active_status,
            "closed_cases_count": len(self._closed_cases),
            "last_summary": self.last_summary,
            "active_thread_id": self.active_thread_id,
            "tolerance_pct": self._same_incident_tolerance_pct,
            "closed_cases": self._closed_cases,
        }
        return snapshot

    async def run(self):
        logger.info(
            f"╔══════════════════════════════════════════════════╗\n"
            f"                 General Agent Started             \n"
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
    parser = argparse.ArgumentParser(description="CASCADE General Agent")
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    args = parser.parse_args()

    agent = GeneralAgent(
        tick_seconds=args.interval,
        llm_enabled=not args.no_llm,
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
    )
    asyncio.run(agent.run())


if __name__ == "__main__":
    main()
