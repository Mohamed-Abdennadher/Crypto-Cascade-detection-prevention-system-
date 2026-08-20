#!/usr/bin/env python3
"""
base_agent.py — Base Agent for Blackboard Multi-Agent Messaging.

Implements zero-cost local relevance filtering (`is_relevant`),
per-thread event coalescing (`_pending[thread_id] = event`),
urgency-priority selection (`pop_next_pending_event`),
and thread-based conversation memory formatting (`format_thread_for_llm`).
"""

import asyncio
import logging
from typing import Dict, Set, Optional, List, Any
from app.src.events import Event, Urgency, Act

logger = logging.getLogger("base_agent")

URGENCY_RANK = {
    Urgency.CRITICAL: 4,
    Urgency.HIGH: 3,
    Urgency.NORMAL: 2,
    Urgency.LOW: 1,
}


class BaseAgent:
    """
    Base Class for Blackboard Swarm Agents.
    Encapsulates zero-cost filtering, coalesced thread queuing, thread memory formatting,
    and instant asynchronous waking for user-interactive chat.
    """

    def __init__(self, name: str):
        self.name = name
        self.trigger_topics: Set[str] = set()
        self.keywords: Set[str] = set()

        # Coalesced pending queue: thread_id -> latest relevant Event
        self._pending: Dict[str, Event] = {}
        self._thinking: bool = False
        self._wake_event: Optional[asyncio.Event] = None
        self.tick: int = 0
        self.shutdown: bool = False
        self.current_price: float = 96000.0
        self.current_classification: str = "flat"
        self._last_acted_price: Optional[float] = None

    def _get_wake_event(self) -> asyncio.Event:
        """Lazily initialize the asyncio Event in the current running event loop."""
        if self._wake_event is None:
            self._wake_event = asyncio.Event()
        return self._wake_event

    def wake(self):
        """Signal the agent's running loop to wake up immediately (sub-millisecond latency)."""
        try:
            if self._wake_event is not None:
                self._wake_event.set()
        except Exception as e:
            logger.debug(f"Wake error for agent {self.name}: {e}")

    def is_relevant(self, event: Event) -> bool:
        """
        Plain Python synchronous zero-cost relevance filter.
        Determines whether an event is worth waking up the LLM for.
        Enforces pipeline flow and anti-ping-pong guards.
        """
        text_content = f"{event.message or ''} {event.metrics or ''}".lower()

        # 1. Never react to our own messages
        if event.sender == self.name:
            return False

        # 2. Explicit user prompt: always wake specialists by direct name, @all, or domain keywords
        if event.sender == "user":
            direct_name = self.name.lower()
            if any(marker in text_content for marker in (f"@{direct_name}", f"{direct_name}:", f"{direct_name},", f"{direct_name} ")):
                return True
            if event.interact.to:
                if self.name in event.interact.to or "@all" in event.interact.to:
                    return True
            else:
                if any(kw in text_content for kw in self.keywords) or event.topic in self.trigger_topics:
                    return True
            if direct_name in (event.message or "").lower():
                return True

        # 3. Explicitly targeted to this agent by name in to field
        if event.interact.to and (self.name in event.interact.to):
            return True

        # 4. Pipeline flow triggers: wake if topic is in this agent's upstream pipeline stage
        if event.topic in self.trigger_topics:
            return True

        # 5. Fallback for CRITICAL alerts with matching domain keywords
        if event.urgency == Urgency.CRITICAL and event.act == Act.ALERT:
            return any(kw in text_content for kw in self.keywords)

        return False


    def sync_state_from_event(self, event: Event):
        """
        Hook for subclasses to passively update local cached state (e.g. current_price)
        from published events without triggering an LLM reasoning loop.
        """
        pass

    def _is_redundant_pending_event(self, event: Event) -> bool:
        """Suppress stale replays of the same fact on the same thread."""
        if not event.thread_id:
            return False

        existing = self._pending.get(event.thread_id)
        if not existing:
            return False

        if existing.topic == event.topic and existing.act == event.act and existing.sender == event.sender:
            existing_metrics = existing.metrics or {}
            event_metrics = event.metrics or {}
            for key in ("classification", "price", "current_price"):
                if key in existing_metrics and key in event_metrics:
                    try:
                        old_val = float(existing_metrics[key])
                        new_val = float(event_metrics[key])
                    except (TypeError, ValueError):
                        continue
                    if abs(old_val - new_val) / max(abs(old_val), 1.0) <= 0.005:
                        return True
        return False

    def on_publish(self, event: Event):
        """
        Synchronous callback invoked when any event is published to the blackboard.
        Passively syncs state, then if relevant, coalesces the event onto the thread's pending slot.
        """
        self.sync_state_from_event(event)

        if self.is_relevant(event):
            if self._is_redundant_pending_event(event):
                logger.info(
                    f"  ⏭️ [{self.name}] ignoring redundant event on thread {event.thread_id} "
                    f"(same signal already pending: {event.topic})"
                )
                return
            # Overwrites older pending event on the same thread_id
            self._pending[event.thread_id] = event
            logger.info(
                f"  📬 [{self.name}] Coalesced event on thread {event.thread_id} "
                f"(sender={event.sender}, act={event.act.value}, urgency={event.urgency.value})"
            )
            # Wake the agent immediately if it's from the user or high urgency
            if event.sender == "user" or event.urgency in (Urgency.HIGH, Urgency.CRITICAL):
                self.wake()

    def pop_next_pending_event(self) -> Optional[Event]:
        """
        Selects and pops the queued thread event with the highest urgency.
        Ties are broken by the latest global monotonic sequence number (`seq`).
        """
        if not self._pending:
            return None

        best_thread_id = max(
            self._pending.keys(),
            key=lambda tid: (
                URGENCY_RANK[self._pending[tid].urgency],
                self._pending[tid].seq,
            ),
        )
        return self._pending.pop(best_thread_id)

    def format_thread_for_llm(self, thread_id: str, blackboard: Any, max_events: int = 3) -> List[Dict[str, str]]:
        """Pack recent thread facts into one short user message."""
        events = blackboard.get_thread_events(thread_id)
        if not events:
            return []

        recent = events[-max_events:]
        lines = [self._compact_event_line(e) for e in recent]
        content = "Latest thread (newest last):\n" + "\n".join(lines)
        refresh = self._material_price_refresh_instruction()
        if refresh:
            content = content + "\n" + refresh
        if any(e.sender == "user" for e in recent):
            content += (
                "\nOperator asked you. First publish_to_blackboard topic=operator_plan "
                "with numbered steps. Then run tools and publish the answer. Do not reply NO."
            )
        return [{"role": "user", "content": content}]

    def _compact_event_line(self, event: Event) -> str:
        metrics = event.metrics or {}
        parts = [f"{event.sender}/{event.act.value}/{event.topic}"]
        for key in (
            "price",
            "current_price",
            "classification",
            "estimated_liquidation_dump_usd",
            "total_collateral_at_risk_usd",
            "loans_at_risk",
            "loans_liquidatable",
            "health_score",
            "will_cascade",
            "price_low_bound",
            "reopen_trigger_price",
        ):
            value = metrics.get(key)
            if value is not None and value != "":
                parts.append(f"{key}={value}")
        prose = " ".join((event.message or "").split())
        if prose:
            parts.append(prose[:160] + ("…" if len(prose) > 160 else ""))
        return " | ".join(parts)

    def _material_price_refresh_instruction(self) -> Optional[str]:
        """Force specialists to re-tool after a >3% Oracle move instead of answering NO."""
        if self.name not in {"undertaker", "vulture", "general"}:
            return None
        if self._last_acted_price is None:
            if self.name == "general":
                return (
                    "First briefing: run cascade + health + rescue-plan tools, then publish a live forecast "
                    "with operator tips and numbered steps. Do not reply NO."
                )
            return "First report: call tools and publish. Dump USD ≠ collateral USD. Do not reply NO."
        delta_pct = abs(self.current_price - self._last_acted_price) / max(abs(self._last_acted_price), 1.0) * 100.0
        if delta_pct <= 3.0:
            return None
        return (
            f"Price ${self.current_price:,.2f} is {delta_pct:.1f}% from last report. "
            "Re-run tools and publish. Do not reply NO."
        )

    async def process_pending_events(self, blackboard: Any, llm_engine: Any, max_loops: int = 3):
        """
        Pops the highest priority queued event and runs the LLM reasoning loop.
        Single-flight guard (`_thinking`) prevents concurrent LLM executions.
        """
        if self._thinking or not self._pending:
            return

        event = self.pop_next_pending_event()
        if not event:
            return

        self._thinking = True
        try:
            logger.info(
                f"🧠 [{self.name}] Waking up to evaluate thread {event.thread_id} "
                f"(triggered by {event.sender}, topic={event.topic}, act={event.act.value})"
            )
            thread_messages = self.format_thread_for_llm(event.thread_id, blackboard, max_events=3)
            llm_engine.set_messages(thread_messages)
            outcome = await llm_engine.run_loop(max_loops=max_loops)
            if isinstance(outcome, dict) and outcome.get("timed_out"):
                logger.warning(
                    f"⏱️ [{self.name}] LLM timed out on thread {event.thread_id}; not re-queued to avoid API pile-up"
                )
            self.after_llm_loop(event, outcome if isinstance(outcome, dict) else {})
        finally:
            self._thinking = False

    def after_llm_loop(self, event: Event, outcome: Dict[str, Any]) -> None:
        """Hook for subclasses after an LLM loop finishes (or times out)."""
        return


    def get_state_snapshot(self) -> Dict[str, Any]:
        """Returns a serializable dictionary representing the current runtime state of the agent."""
        return {
            "name": self.name,
            "is_active": not self.shutdown,
            "is_thinking": self._thinking,
            "tick": self.tick,
            "current_price": round(self.current_price, 2),
            "current_classification": self.current_classification,
            "pending_events_count": len(self._pending),
            "trigger_topics": sorted(list(self.trigger_topics)),
            "keywords": sorted(list(self.keywords)),
            "metrics": {},
        }

