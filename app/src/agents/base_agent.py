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
import os
import re
from typing import Dict, Set, Optional, List, Any
from app.src.agents.tool_runtime import message_addresses_agent
from app.src.events import Event, Urgency, Act, Interaction
from app.src.blackboard import bus
import constants

logger = logging.getLogger("base_agent")

URGENCY_RANK = {
    Urgency.CRITICAL: 4,
    Urgency.HIGH: 3,
    Urgency.NORMAL: 2,
    Urgency.LOW: 1,
}

FORBIDDEN_LEAK_PATTERNS = [
    re.compile(r"^Here'?s? (a |the )?(thinking process|analysis|reasoning):?\s*", re.IGNORECASE),
    re.compile(r"^Thinking Process:?\s*", re.IGNORECASE),
    re.compile(r"^\d+\.\s*(Analyze|Identify|Determine|Synthesize|Assess|Review|Evaluate)\s+.*?\n", re.IGNORECASE),
    re.compile(r"User (provides|wants|instruction|query|prompt):?\s*", re.IGNORECASE),
    re.compile(r"Do not reply NO\.?\s*", re.IGNORECASE),
]


REASONING_LEAK_PHRASES = (
    "let me analyze", "let me examine", "let me check", "let me look",
    "let me verify", "let's analyze", "let's examine", "let's look", "let's check",
    "now i need to", "i need to", "i should", "we need to", "we should",
    "looking at the", "looking at data", "based on the instructions",
    "the user is asking", "the user wants", "the user tags me", "user tags me",
    "the instructions say", "according to instructions", "according to the instructions",
    "from oracle/", "from general/", "from undertaker/", "from vulture/",
    "from oracle/alert", "from general/inform", "from undertaker/inform",
    "wait, there's", "wait, let me", "let me check what", "let me look at",
    "for the cascade simulation", "required for run_", "i need parameters",
    "i need to make", "the mentions:", "in order to determine",
    "first report: call tools", "i will exit immediately",
    "reply 'no' with no tool calls", "in this case, the",
    "step 1:", "step 2:", "my instructions are",
    "analyze user input", "user tags me", "swarm event from",
    "must publish analysis", "must call generate_rescue_plan",
    "verdict viable down to", "we have latest thread context",
)


def looks_like_reasoning_or_scratchpad(text: str) -> bool:
    """Returns True if the text begins like or contains chain-of-thought scratchpad deliberation."""
    if not text:
        return False
    head = text.strip().lower()[:500]
    return any(p in head for p in REASONING_LEAK_PHRASES)


def sanitize_message_body(body: str) -> str:
    """Strips chain-of-thought scratchpad preambles and leaked system directives."""
    if not body:
        return ""
    cleaned = body.strip()
    for pattern in FORBIDDEN_LEAK_PATTERNS:
        cleaned = pattern.sub("", cleaned).strip()
    return cleaned


class BaseAgent:
    """
    Base Class for Blackboard Swarm Agents.
    Encapsulates zero-cost filtering, coalesced thread queuing, thread memory formatting,
    and instant asynchronous waking for user-interactive chat.
    """

    def __init__(self, name: str):
        self.name = name
        self.logger = logging.getLogger(name)
        self.trigger_topics: Set[str] = set()
        self.keywords: Set[str] = set()

        # Coalesced pending queue: thread_id -> latest relevant Event
        self._pending: Dict[str, Event] = {}
        self._thinking: bool = False
        self._wake_event: Optional[asyncio.Event] = None
        self.tick: int = 0
        self.shutdown: bool = False
        self.current_price: float = float(constants.DEFAULT_PRICE_FALLBACK)
        self.current_classification: str = "flat"
        self._last_acted_price: Optional[float] = None
        self._last_seen_price: Optional[float] = None
        self._last_seen_price_tick: int = -1

        # Case state lifecycle: Open (debating) vs Closed (silent mode for specialists)
        # Swarm starts in closed/idle state; ONLY Oracle opens the case upon detecting urgency or cascade.
        self.case_closed: bool = True
        self.case_reopen_floor: float = 0.0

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
            self.logger.debug(f"Wake error for agent {self.name}: {e}")

    def _is_addressed_to_self(self, event: Event) -> bool:
        aliases = ("boss", "supervisor") if self.name == "general" else ()
        if event.interact.to:
            targets = {str(t).lower().lstrip("@") for t in event.interact.to}
            if self.name.lower() in targets:
                return True
        return message_addresses_agent(event.message or "", self.name, aliases=aliases)

    def is_relevant(self, event: Event) -> bool:
        """
        Plain Python synchronous zero-cost relevance filter.
        Determines whether an event is worth waking up the LLM for.
        Enforces pipeline flow, case state lifecycle, and anti-ping-pong guards.
        """
        text_content = f"{event.message or ''} {event.metrics or ''}".lower()

        # 1. Never react to our own messages
        if event.sender == self.name:
            return False

        # 2. Direct @tag / "Name," / interact.to — always allowed (user or peer explicitly tagging this agent)
        if self._is_addressed_to_self(event):
            return True

        # 3. Explicit recipient filter: if message is targeted to specific agents, check if self or 'all' is included
        if event.interact.to:
            targets = {str(t).lower().lstrip("@") for t in event.interact.to}
            if "all" in targets:
                if event.sender == "user":
                    return True
            elif self.name.lower() not in targets:
                return False

        # 4. CASE CLOSED GUARD (Layer 1 synchronous block):
        # When case is closed, only Oracle remains active to ingest market data & publish routine updates.
        # Other agents (Undertaker, Vulture, General) stay quiet until Oracle opens or reopens the case,
        # or when directly queried by the user.
        if self.case_closed and self.name != "oracle":
            if event.topic in {"case_open", "case_reopen"}:
                return True
            return False

        # 5. Untagged user broadcast (to=None): wake ONLY if the prompt matches this agent's domain keywords
        if event.sender == "user":
            return any(kw in text_content for kw in self.keywords)

        # 6. Pipeline flow triggers: wake if topic is in this agent's upstream pipeline stage
        if event.topic in self.trigger_topics:
            return True

        # 7. Fallback for HIGH/CRITICAL peer messages: wake if domain keywords match and not closing case
        if event.urgency in (Urgency.HIGH, Urgency.CRITICAL):
            if event.sender == "general" and event.topic in {"close_case", "final_summary", "cascade_forecast", "verdict"}:
                return False
            return any(kw in text_content for kw in self.keywords)

        return False

    def sync_state_from_event(self, event: Event):
        """
        Hook for subclasses to passively update local cached state (e.g. current_price, tick, case state)
        from published events without triggering an LLM reasoning loop.
        """
        if event.tick is not None and isinstance(event.tick, int):
            self.tick = max(getattr(self, "tick", 0), event.tick)

        if event.metrics:
            price = event.metrics.get("price") or event.metrics.get("current_price")
            tick_val = event.metrics.get("price_tick") or event.tick
            if isinstance(price, (int, float)) and isinstance(tick_val, int):
                if tick_val >= self._last_seen_price_tick:
                    self._last_seen_price = float(price)
                    self._last_seen_price_tick = tick_val

        # Case state synchronization across all agents:
        # General closes the case with its supervisory verdict
        if event.sender in {"general", "system"} and event.topic in {"close_case", "cascade_forecast", "final_summary", "verdict", "final_verdict"}:
            metrics = event.metrics or {}
            reopen_px = float(metrics.get("reopen_trigger_price") or metrics.get("price_low_bound") or 0.0)
            if event.topic in {"close_case", "final_summary"} or reopen_px > 0 or metrics.get("case_closed"):
                self.case_closed = True
                self.case_reopen_floor = reopen_px
                self.logger.info(
                    f"🔒 [{self.name}] Case marked CLOSED by {event.sender} (topic={event.topic}, "
                    f"reopen floor: ${self.case_reopen_floor:,.2f})"
                )
        # ONLY Oracle opens or reopens the case upon detecting urgency / cascade / floor breach
        elif event.sender == "oracle" and (
            event.topic in {"case_open", "case_reopen"}
            or (event.topic in {"pattern_alert", "regime_shift"} and event.urgency == Urgency.CRITICAL and (event.metrics or {}).get("case_open"))
        ):
            if self.case_closed:
                self.case_closed = False
                self.logger.info(f"🔓 [{self.name}] Case OPENED/REOPENED by Oracle ({event.topic}) — debate active")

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
                self.logger.info(
                    f"  ⏭️ [{self.name}] ignoring redundant event on thread {event.thread_id} "
                    f"(same signal already pending: {event.topic})"
                )
                return
            # Overwrites older pending event on the same thread_id
            self._pending[event.thread_id] = event
            self.logger.info(
                f"  📬 [{self.name}] Coalesced event on thread {event.thread_id} "
                f"(sender={event.sender}, act={event.act.value}, urgency={event.urgency.value})"
            )
            # Wake the agent immediately for all relevant events (pure event-driven reactive response)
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

    def format_thread_for_llm(self, thread_id: str, blackboard: Any, max_events: int = 6) -> List[Dict[str, str]]:
        """Pack recent thread facts into one concise, cost-optimized user message."""
        events = blackboard.get_thread_events(thread_id)
        if not events:
            return []

        recent = events[-max_events:]
        lines = [self._compact_event_line(e) for e in recent]
        content = "Latest thread context (newest last):\n" + "\n".join(lines)
        refresh = self._material_price_refresh_instruction()
        if refresh:
            content = content + "\n" + refresh

        # Check if an event in the thread directly addresses this agent
        # Helper: has this agent already replied to a given event?
        def has_replied(evt) -> bool:
            return any(
                e.sender == self.name and getattr(e.interact, "replies_to", None) == evt.id
                for e in events
            )

        addressed_evt = next(
            (e for e in reversed(recent) if self._is_addressed_to_self(e) and not has_replied(e)),
            None,
        )
        if addressed_evt:
            if addressed_evt.sender == "user":
                content += (
                    f"\nOperator query (Event #{addressed_evt.id[:8]}): '{addressed_evt.message}'. "
                    f"You are @{self.name} and were directly addressed. Use your domain tools to analyze the situation and publish your response to the blackboard using publish_to_blackboard (act='inform', topic='user_response', replies_to='{addressed_evt.id}', to=['user']). "
                    "If outside your domain scope, publish a polite note explaining which specialist agent handles it."
                )
            else:
                content += (
                    f"\nDirect query from @{addressed_evt.sender} (Event #{addressed_evt.id[:8]}): '{addressed_evt.message}'. "
                    f"You are @{self.name} and were directly tagged. Use your domain tools to analyze and publish your response using publish_to_blackboard (replies_to='{addressed_evt.id}', to=['{addressed_evt.sender}']). "
                )
        else:
            user_evt = next(
                (e for e in reversed(recent) if e.sender == "user" and not has_replied(e)),
                None,
            )
            if user_evt:
                # Check if the user query was explicitly targeted to another agent (e.g. @undertaker)
                is_targeted_to_other = False
                if user_evt.interact.to:
                    targets = {str(t).lower().lstrip("@") for t in user_evt.interact.to}
                    if "all" not in targets and self.name.lower() not in targets:
                        is_targeted_to_other = True

                if not is_targeted_to_other:
                    content += (
                        f"\nOperator broadcast query (Event #{user_evt.id[:8]}): '{user_evt.message}'. "
                        f"You are @{self.name}. If this request is within your domain scope, use your tools to analyze the situation and publish your response to the blackboard using publish_to_blackboard (act='inform', topic='user_response', replies_to='{user_evt.id}', to=['user']). "
                        "If this request is outside your domain scope, DO NOT PUBLISH ANYTHING. Reply 'NO' so only the responsible specialist responds to the broadcast."
                    )
                else:
                    latest_peer_evt = next((e for e in reversed(recent) if e.sender != self.name), None)
                    if latest_peer_evt:
                        content += (
                            f"\nLatest blackboard event from @{latest_peer_evt.sender} (topic: {latest_peer_evt.topic}): '{latest_peer_evt.message}'. "
                            f"Review state as @{self.name}. If actionable within your scope, respond using publish_to_blackboard."
                        )
            else:
                latest_peer_evt = next((e for e in reversed(recent) if e.sender != self.name), None)
                if latest_peer_evt:
                    content += (
                        f"\nSwarm event from @{latest_peer_evt.sender} (topic: '{latest_peer_evt.topic}', act: '{latest_peer_evt.act.value}'). "
                        f"You are @{self.name}. Review this event. If this event requires your domain analysis or tools, call your tools and publish findings using publish_to_blackboard (thread_id='{thread_id}'). "
                        "If this event is outside your specialty scope or requires no action, reply 'NO' without calling any tools to exit immediately in 1 iteration."
                    )
        return [{"role": "user", "content": content}]

    def _compact_event_line(self, event: Event) -> str:
        metrics = event.metrics or {}
        parts = [f"{event.sender}/{event.act.value}/{event.topic} (id:{event.id[:8]})"]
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
        raw_prose = (event.message or "").strip()
        max_prose_len = 500 if event.sender == "user" else 160
        if raw_prose:
            prose = " ".join(raw_prose.split())
            parts.append(prose[:max_prose_len] + ("…" if len(prose) > max_prose_len else ""))
        return " | ".join(parts)

    def _material_price_refresh_instruction(self) -> Optional[str]:
        """Instruct specialists to refresh their analysis when market price has moved materially."""
        if self.name not in {"undertaker", "vulture", "general"}:
            return None
        if self._last_seen_price_tick < 0:
            return "No confirmed price tick observed yet; wait for Oracle before publishing price-dependent analysis."
        if self._last_acted_price is None:
            if self.name == "general":
                return (
                    "First briefing: run cascade + health + rescue-plan tools, then publish a live forecast "
                    "with operator tips and numbered steps."
                )
            return "First report: call tools and publish. Note: estimated dump USD != total collateral USD."
        delta_pct = abs(self.current_price - self._last_acted_price) / max(abs(self._last_acted_price), 1.0) * 100.0
        if delta_pct <= 3.0:
            return None
        return (
            f"Price ${self.current_price:,.2f} moved {delta_pct:.1f}% from your last report. "
            "Re-run analysis tools and publish updated metrics."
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
            self.logger.info(
                f"🧠 [{self.name}] Waking up to evaluate thread {event.thread_id} "
                f"(triggered by {event.sender}, topic={event.topic}, act={event.act.value})"
            )

            stimulus = {
                "type": "user_query" if event.sender == "user" else "blackboard_event",
                "sender": event.sender,
                "topic": event.topic,
                "act": event.act.value if hasattr(event.act, "value") else str(event.act),
                "urgency": event.urgency.value if hasattr(event.urgency, "value") else str(event.urgency),
                "thread_id": event.thread_id,
                "event_id": event.id[:8] if getattr(event, "id", None) else "none",
                "message": (event.message or "")[:300],
            }

            thread_messages = self.format_thread_for_llm(event.thread_id, blackboard, max_events=6)
            llm_engine.set_messages(thread_messages)

            # --- Dynamically scale timeout based on max_loops and LLM_TIMEOUT (min 300s) ---
            per_loop = float(os.getenv("LLM_TIMEOUT", "300.0"))
            loop_timeout = max(360.0, float(max_loops) * per_loop + 60.0)
            try:
                outcome = await asyncio.wait_for(
                    llm_engine.run_loop(max_loops=max_loops, stimulus=stimulus),
                    timeout=loop_timeout
                )
            except asyncio.TimeoutError:
                self.logger.warning(
                    f"⏱️ [{self.name}] LLM processing timed out after {loop_timeout:.0f}s ({max_loops} loops) on thread {event.thread_id}. "
                    "Publishing fallback."
                )
                outcome = {
                    "timed_out": True,
                    "published": False,
                    "last_content": "",
                    "finish_reason": None,
                    "truncated_mid_thought": False,
                    "status": "timeout"
                }
                # If the agent has its own fallback, it will be triggered in after_llm_loop.
                # We'll still call after_llm_loop with the timeout outcome.
                self.after_llm_loop(event, outcome)
                # Clear pending event to avoid reprocessing
                self._pending.pop(event.thread_id, None)
                return

            if isinstance(outcome, dict) and outcome.get("timed_out"):
                self.logger.warning(
                    f"⏱️ [{self.name}] LLM timed out on thread {event.thread_id}; not re-queued to avoid API pile-up"
                )
            self.after_llm_loop(event, outcome if isinstance(outcome, dict) else {})
        finally:
            self._thinking = False

    def after_llm_loop(self, event: Event, outcome: Dict[str, Any]) -> None:
        """
        Hook for subclasses after an LLM loop finishes.
        Base implementation provides safety net: if the model produced an answer
        in last_content but did not invoke publish_to_blackboard, automatically publish it.
        """
        if outcome.get("published"):
            return
        raw_prose = " ".join(str(outcome.get("last_content") or "").split())
        prose = sanitize_message_body(raw_prose)
        is_direct = self._is_addressed_to_self(event)
        is_user_query = event.sender == "user" and (is_direct or event.interact.to is None or "all" in {str(t).lower().lstrip("@") for t in (event.interact.to or [])})

        if not prose or prose.upper() == "NO" or len(prose) <= 3:
            # If the agent deliberately output NO or abstained, do not publish a fallback unless it was directly addressed by a user query specifically for this agent
            if is_direct and event.sender == "user":
                fallback_msg = f"{self.name.capitalize()} did not respond."
                self.logger.info(f"📣 [{self.name}] LLM produced no answer on thread {event.thread_id[:8]}; publishing '{fallback_msg}'")
                try:
                    bus.publish(
                        act=Act.INFORM,
                        topic="user_response",
                        message=fallback_msg,
                        sender=self.name,
                        tick=self.tick,
                        urgency=Urgency.HIGH if event.urgency in (Urgency.HIGH, Urgency.CRITICAL) else Urgency.NORMAL,
                        interact=Interaction(replies_to=event.id, to=(event.sender,)),
                        thread_id=event.thread_id,
                        metrics={"did_not_respond": True},
                    )
                    outcome["published"] = True
                except Exception as e:
                    self.logger.error(f"Error publishing fallback response for {self.name}: {e}")
            else:
                self.logger.info(f"🤐 [{self.name}] Deliberately abstained on thread {event.thread_id[:8]} (output='{prose}').")
                outcome["suppressed"] = True
            return

        is_broadcast = event.sender == "user" and not is_direct

        # If prose is internal reasoning or scratchpad, suppress it to prevent leakage
        if looks_like_reasoning_or_scratchpad(prose):
            self.logger.info(f"🤐 [{self.name}] LLM output is internal reasoning/scratchpad; suppressing auto-publish.")
            if is_direct and event.sender == "user":
                fallback_msg = f"{self.name.capitalize()} did not respond."
                try:
                    bus.publish(
                        act=Act.INFORM,
                        topic="user_response",
                        message=fallback_msg,
                        sender=self.name,
                        tick=self.tick,
                        urgency=Urgency.HIGH if event.urgency in (Urgency.HIGH, Urgency.CRITICAL) else Urgency.NORMAL,
                        interact=Interaction(replies_to=event.id, to=(event.sender,)),
                        thread_id=event.thread_id,
                        metrics={"did_not_respond": True},
                    )
                    outcome["published"] = True
                except Exception as e:
                    self.logger.error(f"Error publishing fallback response for {self.name}: {e}")
            return

        # If it's a broadcast query and prose is an out-of-scope refusal/redirection, suppress it completely
        out_of_scope_phrases = ["outside my domain", "outside my scope", "please direct", "please ask", "not in my domain", "not in my scope", "refer to @", "falls outside my"]
        if is_broadcast and any(phrase in prose.lower() for phrase in out_of_scope_phrases):
            self.logger.info(f"🤫 [{self.name}] suppressing out-of-scope refusal on broadcast user query.")
            return

        if is_direct or event.sender == "user":
            try:
                bus.publish(
                    act=Act.INFORM,
                    topic="user_response",
                    message=prose[:2000],
                    sender=self.name,
                    tick=self.tick,
                    urgency=Urgency.HIGH,
                    interact=Interaction(replies_to=event.id, to=("user",)),
                    thread_id=event.thread_id,
                    metrics={"auto_published_answer": True},
                )
                self.logger.info(f"📣 [{self.name}] auto-published direct LLM answer to user on thread {event.thread_id[:8]}")
            except Exception as e:
                self.logger.error(f"Error auto-publishing response for {self.name}: {e}")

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
            "metrics": {
                "case_closed": self.case_closed,
                "case_status": "CASE CLOSED" if self.case_closed else "CASE OPEN",
                "case_reopen_floor": self.case_reopen_floor,
            },
        }