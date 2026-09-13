#!/usr/bin/env python3
"""
stream_manager.py — Centralized Real-time Event Broadcaster & Swarm Manager for CASCADE.

Manages Server-Sent Events (SSE) and WebSocket subscriber queues, tracks agent states,
intercepts General verdicts / case closures, and orchestrates background multi-agent runs.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.api.models import (
    AgentStateOut,
    EventOut,
    InteractionOut,
    SwarmConfigIn,
    SwarmStatusOut,
    ThreadSummaryOut,
    UserMessageIn,
    VerdictOut,
)
from app.src.agents.general import GeneralAgent
from app.src.agents.oracle import OracleAgent
from app.src.agents.undertaker import UndertakerAgent
from app.src.agents.vulture import VultureAgent
from app.src.agents.tool_runtime import parse_operator_targets
from app.src.blackboard import bus
from app.src.events import Act, Event, Interaction, Urgency
import constants

logger = logging.getLogger("stream_manager")


class StreamManager:
    """
    Singleton broadcaster managing live reactive streams, agent registries,
    verdict aggregation, and operator chat interaction.
    """

    def __init__(self):
        # Broadcast Queues
        self._blackboard_queues: Set[asyncio.Queue] = set()
        self._agent_queues: Dict[str, Set[asyncio.Queue]] = {
            "oracle": set(),
            "undertaker": set(),
            "vulture": set(),
            "general": set(),
        }
        self._verdict_queues: Set[asyncio.Queue] = set()
        self._unified_queues: Set[asyncio.Queue] = set()

        # Agent Instances & Swarm State
        self.agents: Dict[str, Any] = {}
        self.swarm_task: Optional[asyncio.Task] = None
        self.is_running: bool = False
        self.start_time: Optional[float] = None
        self.last_config: Optional[SwarmConfigIn] = None

        # Verdicts & Historical Aggregates
        self.verdicts_history: List[VerdictOut] = []
        self._latest_verdict: Optional[VerdictOut] = None

        # Subscribe synchronously to the singleton blackboard bus
        bus.subscribe(self._on_blackboard_event)
        logger.info("StreamManager initialized and subscribed to shared Blackboard bus.")

    # -----------------------------------------------------------------------
    # Queue Subscription Management
    # -----------------------------------------------------------------------

    def subscribe_blackboard(self) -> asyncio.Queue:
        q = asyncio.Queue(maxsize=500)
        self._blackboard_queues.add(q)
        return q

    def unsubscribe_blackboard(self, q: asyncio.Queue):
        self._blackboard_queues.discard(q)

    def subscribe_agent(self, agent_name: str) -> asyncio.Queue:
        q = asyncio.Queue(maxsize=500)
        name = agent_name.lower()
        if name not in self._agent_queues:
            self._agent_queues[name] = set()
        self._agent_queues[name].add(q)
        return q

    def unsubscribe_agent(self, agent_name: str, q: asyncio.Queue):
        name = agent_name.lower()
        if name in self._agent_queues:
            self._agent_queues[name].discard(q)

    def subscribe_verdicts(self) -> asyncio.Queue:
        q = asyncio.Queue(maxsize=500)
        self._verdict_queues.add(q)
        return q

    def unsubscribe_verdicts(self, q: asyncio.Queue):
        self._verdict_queues.discard(q)

    def subscribe_unified(self) -> asyncio.Queue:
        q = asyncio.Queue(maxsize=1000)
        self._unified_queues.add(q)
        return q

    def unsubscribe_unified(self, q: asyncio.Queue):
        self._unified_queues.discard(q)

    # -----------------------------------------------------------------------
    # Event Serialization & Formatting
    # -----------------------------------------------------------------------

    @staticmethod
    def serialize_event(event: Event) -> Dict[str, Any]:
        """Convert immutable Event dataclass into JSON-serializable dictionary."""
        to_list = list(event.interact.to) if event.interact.to else None
        return {
            "id": str(event.id),
            "thread_id": str(event.thread_id),
            "seq": int(event.seq),
            "tick": int(event.tick),
            "sender": str(event.sender),
            "act": str(event.act.value),
            "topic": str(event.topic),
            "urgency": str(event.urgency.value),
            "message": str(event.message or ""),
            "metrics": dict(event.metrics) if event.metrics else {},
            "interact": {
                "replies_to": event.interact.replies_to,
                "to": to_list,
            },
            "entity_id": event.entity_id,
            "computed_at_tick": event.computed_at_tick,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    # -----------------------------------------------------------------------
    # Blackboard Callback & Broadcasting
    # -----------------------------------------------------------------------

    def _on_blackboard_event(self, event: Event):
        """Synchronous callback from bus.publish(event). Dispatches asynchronously."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        serialized = self.serialize_event(event)

        # Check if event is a verdict or case supervisor signal
        verdict_obj = self._process_verdict_signal(event, serialized)

        if loop and loop.is_running():
            asyncio.create_task(self._dispatch_event(serialized, verdict_obj))
        else:
            # Fallback if published in another thread or before loop starts
            pass

    async def _dispatch_event(self, serialized: Dict[str, Any], verdict_obj: Optional[VerdictOut]):
        """Dispatches event to all registered subscriber queues."""
        # 1. Blackboard Queues
        for q in list(self._blackboard_queues):
            try:
                q.put_nowait(serialized)
            except asyncio.QueueFull:
                pass

        # 2. Agent Queues (sender + targeted recipients)
        sender = serialized.get("sender", "").lower()
        if sender in self._agent_queues:
            for q in list(self._agent_queues[sender]):
                try:
                    q.put_nowait({"type": "event", "data": serialized})
                except asyncio.QueueFull:
                    pass

        to_agents = serialized.get("interact", {}).get("to") or []
        for target in to_agents:
            t_name = str(target).lower()
            if t_name in self._agent_queues and t_name != sender:
                for q in list(self._agent_queues[t_name]):
                    try:
                        q.put_nowait({"type": "event", "data": serialized})
                    except asyncio.QueueFull:
                        pass

        # 3. Verdict Queues
        if verdict_obj:
            verdict_dict = verdict_obj.model_dump()
            for q in list(self._verdict_queues):
                try:
                    q.put_nowait(verdict_dict)
                except asyncio.QueueFull:
                    pass

        # 4. Unified Stream Queues
        unified_item = {
            "channel": "blackboard",
            "event": serialized,
            "verdict": verdict_obj.model_dump() if verdict_obj else None,
            "agent_states": self.get_all_agent_states_dict(),
        }
        for q in list(self._unified_queues):
            try:
                q.put_nowait(unified_item)
            except asyncio.QueueFull:
                pass

    def _process_verdict_signal(self, event: Event, serialized: Dict[str, Any]) -> Optional[VerdictOut]:
        """Detects and constructs structured VerdictOut objects strictly from supervisory verdicts."""
        is_verdict_topic = event.topic in {
            "verdict",
            "final_verdict",
            "close_case",
            "final_summary",
            "cascade_forecast",
            "health_score",
            "rescue_plan",
        }
        is_conversational = event.topic in {
            "question",
            "challenge",
            "user_query",
            "user_response",
            "operator_plan",
            "ack",
        }
        # Only true supervisory verdicts from General/System update the verdict HUD
        is_supervisory = (event.sender in {"general", "system"} and is_verdict_topic) and not is_conversational

        if not is_supervisory:
            return None

        status = "CASE OPEN"
        if event.topic in {"close_case", "final_summary"} or (event.metrics and (event.metrics.get("status") == "case_closed" or event.metrics.get("case_closed"))):
            status = "CASE CLOSED"
        elif (event.metrics and event.metrics.get("will_cascade") is False and (event.metrics.get("health_score", 100) or 100) >= 65):
            status = "CASE CLOSED"
        elif event.topic in {"health_score", "cascade_forecast", "verdict"} and event.urgency == Urgency.LOW:
            status = "CASE CLOSED"

        # Generate or extract operational tips
        tips = self._extract_operational_tips(event)

        metrics = event.metrics or {}
        verdict = VerdictOut(
            id=str(event.id),
            thread_id=str(event.thread_id),
            verdict_type=str(event.topic),
            status=status,
            summary=str(event.message or ""),
            tips=tips,
            health_score=float(metrics["health_score"]) if metrics.get("health_score") is not None else None,
            health_status=str(metrics.get("status") or metrics.get("health_status")) if (metrics.get("health_score") is not None or metrics.get("status") is not None) else None,
            expected_price_drop_pct=float(metrics["expected_price_drop_pct"]) if metrics.get("expected_price_drop_pct") is not None else None,
            expected_price_after_drop=float(metrics["expected_price_after_drop"]) if metrics.get("expected_price_after_drop") is not None else None,
            will_cascade=bool(metrics["will_cascade"]) if metrics.get("will_cascade") is not None else None,
            rescue_plan=metrics.get("rescue_plan") if isinstance(metrics.get("rescue_plan"), dict) else None,
            trust_scores=dict(metrics.get("trust_scores")) if isinstance(metrics.get("trust_scores"), dict) else {},
            resolved_price=float(metrics["price"]) if metrics.get("price") is not None else None,
            price_low_bound=float(metrics["price_low_bound"]) if metrics.get("price_low_bound") is not None else None,
            reopen_trigger_price=float(metrics["reopen_trigger_price"]) if metrics.get("reopen_trigger_price") is not None else None,
            tick=int(event.tick),
            seq=int(event.seq),
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )

        self.verdicts_history.append(verdict)
        if len(self.verdicts_history) > 100:
            self.verdicts_history = self.verdicts_history[-100:]
        self._latest_verdict = verdict
        return verdict

    @staticmethod
    def _extract_operational_tips(event: Event) -> List[str]:
        """Derives actionable tips and operator recommendations based on the event."""
        metrics = event.metrics or {}
        if isinstance(metrics.get("tips"), list) and metrics["tips"]:
            return [str(t) for t in metrics["tips"]]

        tips: List[str] = []
        msg_lower = (event.message or "").lower()

        if event.topic == "close_case":
            low = metrics.get("price_low_bound")
            trigger = metrics.get("reopen_trigger_price")
            if low:
                tips.append(
                    f"Verdict floor: viable while price stays above ${float(low):,.2f}."
                )
            if trigger:
                tips.append(
                    f"Oracle reopens this debate if price prints at or below ${float(trigger):,.2f} (3% through the floor)."
                )
            else:
                tips.append("Case closed: sell pressure is resolved for this incident. Monitor the published price floor.")
        elif "stabilize" in msg_lower or metrics.get("recommended_action") == "stabilize_with_liquidity_and_pause":
            tips.append("Action: Inject protocol buffer liquidity at key liquidation wall support levels.")
            tips.append("Action: Temporarily throttle high-velocity liquidator bot gas bidding to prevent slippage spiral.")
        elif metrics.get("will_cascade"):
            tips.append("Warning: Collateral sell pressure exceeds instantaneous orderbook depth. Cascade imminent.")
            tips.append("Action: Alert market makers and prepare emergency backstop facility.")
        elif "health_score" in metrics:
            score = float(metrics.get("health_score", 100))
            if score < 35:
                tips.append("Critical: Protocol health severely degraded (<35). Immediate stabilization required.")
            elif score < 65:
                tips.append("Caution: Protocol health under stress. Closely track high-debt whale addresses.")
            else:
                tips.append("Nominal: Protocol health stable (>65). Regular liquidation parameters adequate.")
        else:
            if "dump" in msg_lower:
                tips.append("Review seized collateral absorption capacity before executing bulk market orders.")
            if "whale" in msg_lower:
                tips.append("Track targeted high-debt loan health factors for preemptive margin top-up.")

        if not tips:
            tips.append("Continue tracking shared blackboard consensus and oracle velocity readings.")

        return tips

    # -----------------------------------------------------------------------
    # Agent State Querying
    # -----------------------------------------------------------------------

    def get_agent(self, name: str) -> Optional[Any]:
        return self.agents.get(name.lower())

    def get_all_agent_states(self) -> List[AgentStateOut]:
        states: List[AgentStateOut] = []
        agent_names = ["oracle", "undertaker", "vulture", "general"]
        for name in agent_names:
            agent = self.agents.get(name)
            if agent and hasattr(agent, "get_state_snapshot"):
                raw = agent.get_state_snapshot()
                states.append(AgentStateOut(**raw))
            else:
                # Default fallback state when agent not actively instantiated
                states.append(
                    AgentStateOut(
                        name=name,
                        is_active=self.is_running,
                        is_thinking=False,
                        tick=0,
                        current_price=96000.0,
                        current_classification="flat",
                        pending_events_count=0,
                        trigger_topics=[],
                        keywords=[],
                        metrics={},
                    )
                )
        return states

    def get_all_agent_states_dict(self) -> Dict[str, Any]:
        return {state.name: state.model_dump() for state in self.get_all_agent_states()}

    # -----------------------------------------------------------------------
    # User Chat Injection
    # -----------------------------------------------------------------------

    @staticmethod
    def route_operator_target(message: str, target: Optional[str] = None) -> Optional[Tuple[str, ...]]:
        """Resolve @mentions and dropdown target. None means keyword-routed broadcast."""
        return parse_operator_targets(message, target)

    def inject_user_message(self, user_msg: UserMessageIn) -> Event:
        """Publish an operator prompt. Tagged agents wake immediately; untagged prompts match domain keywords."""
        targets = self.route_operator_target(user_msg.message, user_msg.target)
        target_tuple = targets

        urgency_enum = Urgency.HIGH
        if user_msg.urgency:
            try:
                urgency_enum = Urgency(user_msg.urgency.lower())
            except ValueError:
                urgency_enum = Urgency.HIGH

        event = bus.publish(
            act=Act.PROPOSE,
            topic=user_msg.topic or "user_query",
            message=user_msg.message,
            sender="user",
            tick=max([a.tick for a in self.agents.values()], default=0),
            urgency=urgency_enum,
            interact=Interaction(to=target_tuple),
            thread_id=user_msg.thread_id,
            metrics={
                "user_prompt": True,
                "target": list(target_tuple) if target_tuple else "@keyword",
                "plan_then_act": True,
            },
        )

        logger.info(
            f"👤 User prompt injected to Blackboard (event_id={event.id[:8]}, "
            f"target={target_tuple or '@keyword'}, thread={event.thread_id[:8]})"
        )
        return event

    # -----------------------------------------------------------------------
    # Swarm Lifecycle Management
    # -----------------------------------------------------------------------

    async def start_swarm(self, config: Optional[SwarmConfigIn] = None) -> bool:
        """Starts the multi-agent swarm in background asyncio tasks."""
        if self.is_running:
            logger.warning("Swarm is already running.")
            return False

        if config is not None:
            cfg = config
        else:
            cfg = SwarmConfigIn(
                oracle_mode=os.getenv("ORACLE_MODE", "mock"),
                oracle_interval=int(os.getenv("ORACLE_INTERVAL", "10")),
                undertaker_interval=int(os.getenv("UNDERTAKER_INTERVAL", "15")),
                vulture_interval=int(os.getenv("VULTURE_INTERVAL", "15")),
                general_interval=int(os.getenv("GENERAL_INTERVAL", "15")),
                oracle_llm=os.getenv("ORACLE_LLM", "true").lower() in ("true", "1", "yes"),
                undertaker_llm=os.getenv("UNDERTAKER_LLM", "true").lower() in ("true", "1", "yes"),
                vulture_llm=os.getenv("VULTURE_LLM", "true").lower() in ("true", "1", "yes"),
                general_llm=os.getenv("GENERAL_LLM", "true").lower() in ("true", "1", "yes"),
            )
        self.last_config = cfg

        def _clean_env(value):
            return value.strip() if isinstance(value, str) else value

        resolved_oracle_api_key = _clean_env(os.getenv("NVIDEA_API_KEY", os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY"))))
        resolved_undertaker_api_key = _clean_env(os.getenv("NVIDEA_API_KEY2", os.getenv("UNDERTAKER_LLM_API_KEY", os.getenv("LLM_API_KEY"))))
        resolved_vulture_api_key = _clean_env(
            os.getenv("NVIDEA_API_KEY3")
            or os.getenv("VULTURE_LLM_API_KEY")
            or os.getenv("KEY_3SPARE")
            or os.getenv("UNDERTAKER_LLM_API_KEY")
            or os.getenv("LLM_API_KEY")
        )
        resolved_general_api_key = _clean_env(os.getenv("NVIDEA_API_KEY4", os.getenv("GENERAL_LLM_API_KEY", os.getenv("LLM_API_KEY"))))

        oracle = OracleAgent(
            mode=cfg.oracle_mode,
            tick_seconds=cfg.oracle_interval,
            llm_enabled=cfg.oracle_llm,
            api_key=resolved_oracle_api_key,
        )
        undertaker = UndertakerAgent(
            tick_seconds=cfg.undertaker_interval,
            llm_enabled=cfg.undertaker_llm,
            api_key=resolved_undertaker_api_key,
        )
        vulture = VultureAgent(
            tick_seconds=cfg.vulture_interval,
            llm_enabled=cfg.vulture_llm,
            api_key=resolved_vulture_api_key,
        )
        general = GeneralAgent(
            tick_seconds=cfg.general_interval,
            llm_enabled=cfg.general_llm,
            api_key=resolved_general_api_key,
        )

        self.agents = {
            "oracle": oracle,
            "undertaker": undertaker,
            "vulture": vulture,
            "general": general,
        }

        self.is_running = True
        self.start_time = time.time()

        async def _run_all():
            try:
                await asyncio.gather(
                    oracle.run(),
                    undertaker.run(),
                    vulture.run(),
                    general.run(),
                )
            except asyncio.CancelledError:
                logger.info("Swarm background tasks cancelled cleanly.")
            except Exception as e:
                logger.error(f"Error in swarm background execution: {e}", exc_info=True)
            finally:
                self.is_running = False

        self.swarm_task = asyncio.create_task(_run_all())
        logger.info("Swarm orchestrator started in background.")
        return True

    async def stop_swarm(self) -> bool:
        """Gracefully halts all active agents."""
        if not self.is_running and not self.swarm_task:
            return False

        for name, agent in self.agents.items():
            agent.shutdown = True
            if hasattr(agent, "wake"):
                agent.wake()

        if self.swarm_task and not self.swarm_task.done():
            self.swarm_task.cancel()
            try:
                await self.swarm_task
            except asyncio.CancelledError:
                pass

        self.is_running = False
        self.swarm_task = None
        logger.info("Swarm stopped cleanly.")
        return True

    def get_status(self) -> SwarmStatusOut:
        uptime = time.time() - self.start_time if self.start_time and self.is_running else 0.0
        active_names = [name for name, agent in self.agents.items() if not agent.shutdown] if self.is_running else []
        latest_price = 96000.0
        latest_class = "flat"
        if "oracle" in self.agents:
            latest_price = getattr(self.agents["oracle"], "kucoin_price", None) or getattr(self.agents["oracle"], "current_price", 96000.0)
            latest_class = getattr(self.agents["oracle"], "classification", "flat")

        case_status = "MONITORING"
        if self._latest_verdict:
            case_status = self._latest_verdict.status

        trust_scores = {"oracle": 1.0, "undertaker": 1.0, "vulture": 1.0, "general": 1.0}
        if "general" in self.agents and hasattr(self.agents["general"], "trust_scores"):
            trust_scores = {k: round(float(v), 3) for k, v in self.agents["general"].trust_scores.items()}
        elif self._latest_verdict and self._latest_verdict.trust_scores:
            trust_scores = dict(self._latest_verdict.trust_scores)

        return SwarmStatusOut(
            is_running=self.is_running,
            uptime_seconds=round(uptime, 1),
            active_agents=active_names,
            total_events_count=len(bus.log),
            current_price=round(float(latest_price), 2),
            current_classification=str(latest_class),
            case_status=case_status,
            latest_verdict=self._latest_verdict,
            trust_scores=trust_scores,
        )

    def get_thread_summaries(self) -> List[ThreadSummaryOut]:
        threads: Dict[str, List[Event]] = {}
        for e in bus.log:
            threads.setdefault(e.thread_id, []).append(e)

        summaries: List[ThreadSummaryOut] = []
        closed_threads = set()
        if "general" in self.agents:
            closed_threads = set(getattr(self.agents["general"], "_closed_cases", {}).keys())

        for tid, events in threads.items():
            sorted_events = sorted(events, key=lambda e: e.seq)
            participants = list({e.sender for e in sorted_events})
            topics = list({e.topic for e in sorted_events})
            acts = list({e.act.value for e in sorted_events})
            latest = sorted_events[-1]
            summaries.append(
                ThreadSummaryOut(
                    thread_id=tid,
                    event_count=len(sorted_events),
                    start_seq=sorted_events[0].seq,
                    latest_seq=latest.seq,
                    start_tick=sorted_events[0].tick,
                    latest_tick=latest.tick,
                    participants=participants,
                    topics=topics,
                    acts=acts,
                    is_closed=(tid in closed_threads or latest.topic == "close_case"),
                    latest_event=self.serialize_event(latest),
                )
            )
        return sorted(summaries, key=lambda s: s.latest_seq, reverse=True)


# Singleton stream manager instance
stream_manager = StreamManager()
