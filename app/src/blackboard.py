"""
blackboard.py — CASCADE shared message bus and event log.

Maintains an append-only event log with global monotonic sequence numbers (`seq`).
Enforces thread lifecycle rules at publish time and resolves audience defaults.
Pushes events synchronously to all registered agent subscribers.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Callable, List, Dict, Optional, Tuple, Union

from app.src.agents.tool_runtime import coerce_act, coerce_urgency, resolve_publish_thread_id
from app.src.events import Act, Event, Interaction, Urgency

_logger = logging.getLogger("blackboard")
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_LOG_DIR = _PROJECT_ROOT / "logs"
_BLACKBOARD_LOG_FILE = _LOG_DIR / "blackboard.log"


class Blackboard:
    """
    Append-only shared log with thread lifecycle enforcement and synchronous push.
    """

    def __init__(self):
        self.log: List[Event] = []
        self._seq_counter = itertools.count(1)
        self._subscribers: List[Callable[[Event], None]] = []
        self._last_tick: Optional[int] = None
        self._recent_event_keys: Dict[str, str] = {}
        self._reset_runtime_logs()

    def _reset_runtime_logs(self):
        """Empty the blackboard log once when a fresh swarm process starts."""
        try:
            _LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(_BLACKBOARD_LOG_FILE, "w", encoding="utf-8") as f:
                f.write("")
                f.flush()
        except Exception as e:
            _logger.error(f"Failed to reset blackboard log file ({_BLACKBOARD_LOG_FILE}): {e}")

    def get_event(self, event_id: str) -> Optional[Event]:
        """Find an event by its ID."""
        for e in self.log:
            if e.id == event_id:
                return e
        return None

    def get_thread_events(self, thread_id: str) -> List[Event]:
        """Return all events for a given thread_id, sorted by global monotonic seq."""
        return sorted(
            [e for e in self.log if e.thread_id == thread_id],
            key=lambda e: e.seq,
        )

    @staticmethod
    def _extract_price_from_message(message: str) -> Optional[float]:
        """Best-effort extraction of an asset unit price from prose for provenance checks."""
        if not message:
            return None
        import re
        # Look specifically for asset price mentions, e.g. "price $251.76", "price=$251.76", "@ $251.76"
        matches = re.findall(r"(?:price|at|@)\s*[:=]?\s*\$\s*([0-9][0-9,]*(?:\.\d+)?)", message, re.IGNORECASE)
        if not matches:
            return None
        digits = matches[-1].replace(",", "")
        try:
            return float(digits)
        except ValueError:
            return None

    def publish(
        self,
        act: Union[Act, str],
        topic: str,
        message: str,
        sender: str,
        tick: int,
        urgency: Union[Urgency, str] = Urgency.NORMAL,
        interact: Optional[Interaction] = None,
        metrics: Optional[Dict[str, Any]] = None,
        thread_id: Optional[str] = None,
        entity_id: Optional[str] = None,
        computed_at_tick: Optional[int] = None,
    ) -> Event:
        """
        Publish an immutable Event to the blackboard.
        Enforces thread lifecycle rules and resolves target audience defaults before instantiation.
        """
        if interact is None:
            interact = Interaction()

        act_enum = coerce_act(act, topic, replies_to=interact.replies_to)
        urgency_enum = coerce_urgency(urgency)

        # Duplicate alert suppression at the bus level: identical same-tick events should not create a new crisis thread.
        dedupe_key = (
            sender,
            act_enum.value,
            topic,
            tick,
            urgency_enum.value,
            (message or "").strip(),
            tuple(sorted((metrics or {}).items())) if metrics else None,
        )
        dedupe_key_str = repr(dedupe_key)
        if dedupe_key_str in self._recent_event_keys:
            existing_event = self.get_event(self._recent_event_keys[dedupe_key_str])
            if existing_event is not None:
                _logger.info(
                    "Duplicate event suppressed by blackboard dedupe: sender=%s topic=%s tick=%s",
                    sender,
                    topic,
                    tick,
                )
                return existing_event

        # ---- Case lifecycle enforcement ----
        # Only the General (supervisor) can close a case.  Oracle and General
        # can *open* cases (via ALERT/PROPOSE), but verdict topics are reserved.
        _VERDICT_TOPICS = {"close_case", "final_summary"}
        if topic in _VERDICT_TOPICS and sender not in ("general", "system"):
            raise ValueError(
                f"Case lifecycle violation: sender '{sender}' cannot publish "
                f"topic '{topic}'. Only the General agent may close a case."
            )

        # Allow asynchronous agents to publish late-arriving-but-valid ticks without dropping the event.
        # The shared seq counter remains the authoritative ordering signal; tick is metadata for diagnostics.
        if self._last_tick is not None and tick < self._last_tick:
            _logger.warning(
                "Out-of-order tick observed but not rejected: event tick %s is earlier than the last recorded tick %s; seq ordering remains authoritative.",
                tick,
                self._last_tick,
            )

        # 1. Resolve audience defaults before Event instantiation (to maintain immutability)
        final_to: Optional[Tuple[str, ...]] = interact.to
        parent_event: Optional[Event] = None

        if interact.replies_to:
            parent_event = self.get_event(interact.replies_to)
            if not parent_event:
                raise ValueError(
                    f"Cannot reply to non-existent parent event_id: {interact.replies_to}"
                )
            if final_to is None:
                final_to = (parent_event.sender,)

        resolved_interact = Interaction(
            replies_to=interact.replies_to,
            to=final_to,
        )

        # 2. Thread Lifecycle Rules Enforcement
        asset_hint = (metrics or {}).get("asset") if isinstance(metrics, dict) else None
        thread_id = resolve_publish_thread_id(thread_id, asset=asset_hint)
        resolved_entity_id = entity_id or thread_id or (metrics or {}).get("entity_id") or thread_id
        final_thread_id: str

        if act_enum == Act.INFORM:
            # Routine broadcast: exempt from thread rules
            final_thread_id = thread_id or resolved_entity_id or str(uuid.uuid4())
        elif act_enum in (Act.ALERT, Act.PROPOSE):
            # Starts a thread if replies_to is None. Reuse the same case/entity ID when possible.
            if interact.replies_to is None:
                final_thread_id = thread_id or resolved_entity_id or str(uuid.uuid4())
            else:
                # Replying PROPOSE/ALERT must belong to parent thread
                if parent_event and parent_event.thread_id != thread_id and thread_id is not None:
                    raise ValueError(
                        f"Thread ID mismatch: provided {thread_id} does not match parent thread {parent_event.thread_id}"
                    )
                final_thread_id = parent_event.thread_id if parent_event else (thread_id or resolved_entity_id or str(uuid.uuid4()))
        else:
            # Non-fresh acts (SUPPORT, CHALLENGE, QUESTION, ACK, WITHDRAW) MUST carry replies_to and valid thread_id
            if interact.replies_to is None:
                raise ValueError(
                    f"Act '{act_enum.value}' requires 'interact.replies_to' pointing to a parent event."
                )
            assert parent_event is not None
            if thread_id is not None and thread_id != parent_event.thread_id:
                raise ValueError(
                    f"Thread ID mismatch for act '{act_enum.value}': expected {parent_event.thread_id}, got {thread_id}"
                )
            final_thread_id = parent_event.thread_id

        # 3. Blackboard-assigned fields
        event_id = str(uuid.uuid4())
        seq = next(self._seq_counter)

        # 4. Price provenance sanity check: catch stale/logging lag masquerading as market signal.
        metrics_snapshot = metrics or {}
        if isinstance(metrics_snapshot, dict):
            price_keys = ["price", "current_price"]
            for key in price_keys:
                if key in metrics_snapshot and isinstance(metrics_snapshot[key], (int, float)):
                    msg_price = self._extract_price_from_message(message)
                    if msg_price is not None:
                        delta_pct = abs(msg_price - float(metrics_snapshot[key])) / max(abs(float(metrics_snapshot[key])), 1.0) * 100.0
                        if delta_pct > 5.0:
                            _logger.warning(
                                "Price provenance mismatch detected: message price $%.2f versus metrics[%s]=%.2f (delta=%.2f%%) in sender=%s topic=%s thread=%s",
                                msg_price,
                                key,
                                float(metrics_snapshot[key]),
                                delta_pct,
                                sender,
                                topic,
                                final_thread_id,
                            )

        # 4. Oracle price provenance gate – DISABLED per user request
        price_tick: Optional[int] = None
        if isinstance(metrics_snapshot, dict):
            metric_price = metrics_snapshot.get("price") if "price" in metrics_snapshot else metrics_snapshot.get("current_price")
            if isinstance(metric_price, (int, float)):
                # Price staleness check removed – agents can publish with any price.
                # We still attempt to get the price_tick for tracking if available.
                try:
                    import constants
                    import db.db_setup as db_setup
                    if os.getenv("DATABASE_URL"):
                        row = db_setup.get_latest_price(constants.SYMBOL)
                        if row and "price" in row and row["price"] is not None:
                            price_tick = row.get("updated_at_tick") or tick
                except Exception as e:
                    _logger.debug("DB price check skipped: %s", e)

            if price_tick is None:
                price_tick = metrics_snapshot.get("price_tick") or tick

        # 5. Construct Immutable Event
        event = Event(
            id=event_id,
            thread_id=final_thread_id,
            seq=seq,
            tick=tick,
            sender=sender,
            act=act_enum,
            topic=topic,
            urgency=urgency_enum,
            interact=resolved_interact,
            message=message,
            metrics=metrics_snapshot,
            entity_id=resolved_entity_id,
            computed_at_tick=computed_at_tick if computed_at_tick is not None else tick,
            price_tick=price_tick,
        )

        self._recent_event_keys[dedupe_key_str] = event.id
        self._last_tick = tick if self._last_tick is None else max(self._last_tick, tick)

        # 5. Append to Log, Log to blackboard.log in discussion format & Notify Subscribers
        self.log.append(event)
        self._log_event_discussion(event)

        for callback in list(self._subscribers):
            callback(event)

        return event

    def _log_event_discussion(self, event: Event):
        """Appends event to logs/blackboard.log in a clean, human-readable discussion format."""
        try:
            target_str = ", ".join(event.interact.to) if event.interact.to else "@all"
            reply_str = f" (reply to event #{event.interact.replies_to[:8]})" if event.interact.replies_to else ""
            if event.metrics:
                try:
                    formatted_metrics = json.dumps(event.metrics, default=str)
                except Exception:
                    formatted_metrics = str(event.metrics)
                metrics_str = f"\n  📊 Metrics: {formatted_metrics}"
            else:
                metrics_str = ""
            
            log_entry = (
                f"┌{'─'*78}\n"
                f"│ 💬 [#seq {event.seq} | tick #{event.tick}] THREAD: {str(event.thread_id)[:8]}{reply_str}\n"
                f"│ [{event.act.value.upper()}] {event.sender} ➔ {target_str} (topic: '{event.topic}', urgency: {event.urgency.value.upper()})\n"
                f"│ 📝 {event.message}{metrics_str}\n"
                f"└{'─'*78}\n\n"
            )
            
            _LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(_BLACKBOARD_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(log_entry)
                f.flush()
        except Exception as e:
            _logger.error(f"Failed to append to blackboard log file ({_BLACKBOARD_LOG_FILE}): {e}")

    def subscribe(self, callback: Callable[[Event], None]) -> None:
        """Register a synchronous push subscriber callback."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)


# Process-wide singleton instance
bus = Blackboard()