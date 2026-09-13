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
from typing import Any, Dict, List, Optional, Set, Tuple

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.agents.base_agent import BaseAgent, sanitize_message_body, looks_like_reasoning_or_scratchpad
from app.src.agents.llm_engine import LLMEngine
# At the top of general.py, add this import:
from constants import (
    CLASSIFICATIONS,
    CLASSIFICATION_ALIASES,
    CLASSIFICATION_SEVERITY,
    CRISIS_CLASSIFICATIONS,
    WARNING_CLASSIFICATIONS,
    STABLE_CLASSIFICATIONS,
    DEFAULT_CLASSIFICATION,
    normalize_classification,
    is_crisis_classification,
    is_warning_classification,
    is_stable_classification,
    get_classification_severity,
)
from app.src.agents.tool_runtime import (
    coerce_act,
    coerce_dump_volume_usd,
    coerce_urgency,
    normalize_optional_thread_id,
    price_broke_verdict_floor,
    resolve_publish_thread_id,
    verdict_reopen_trigger_price,
    VERDICT_FLOOR_BREAK_PCT,  # ← This is imported but the import is incomplete
    canonical_case_thread,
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
        default_model = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-nano-30b-a3b") if is_nvidia else os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self._llm_model = (model or os.getenv("GENERAL_MODEL") or default_model).strip()


        self.tick = 0
        self.shutdown = False
        self.current_price: float = 250
        self.current_classification: str = "normal_volatility"
        self.active_thread_id: Optional[str] = None
        self.last_summary: str = ""
        self._closed_cases: Dict[str, Dict[str, Any]] = {}
        self._case_open_ticks: Dict[str, int] = {}
        self._same_incident_tolerance_pct = VERDICT_FLOOR_BREAK_PCT
        self._briefings_this_thread: Dict[str, int] = {}  # track verdicts per thread to force closure
        self._last_close_event_id: Optional[str] = None
        self._last_acted_price: float = self.current_price

        self._last_cascade_sim: Optional[Dict[str, Any]] = None
        self._last_health: Optional[Dict[str, Any]] = None
        self._queried_threads: Set[str] = set()
        self._debate_turns: Dict[str, int] = {}
        self.trust_scores: Dict[str, float] = {
            "oracle": 1.00,
            "undertaker": 1.00,
            "vulture": 1.00,
            "general": 1.00,
            "system": 0.90,
        }
        self._recent_agent_outcomes: Dict[str, List[bool]] = {name: [] for name in self.trust_scores}
        self._thread_evidence_cache: Dict[str, Dict[str, Any]] = {}  # Fix 7A: evidence TTL cache

        self.trigger_topics.update({
            "case_open",
            "simulation_report",
            "loan_rescue_proposal",
            "case_reopen",
            "user_query",
            "user_response",
            "operator_plan",
            "question",
            "challenge",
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
        super().sync_state_from_event(event)
        if event.metrics:
            if "price" in event.metrics and isinstance(event.metrics["price"], (int, float)):
                self.current_price = float(event.metrics["price"])
            elif "current_price" in event.metrics and isinstance(event.metrics["current_price"], (int, float)):
                self.current_price = float(event.metrics["current_price"])
            if "classification" in event.metrics:
                self.current_classification = str(event.metrics["classification"])

            # Fix 7A: populate evidence cache from specialist events
            if event.thread_id:
                cache = self._thread_evidence_cache.setdefault(event.thread_id, {})
                for key in (
                    "loans_at_risk", "loans_liquidatable", "price", "current_price",
                    "velocity", "absorption_usd", "cascade_risk_score", "bot_population_size",
                ):
                    if key in event.metrics:
                        cache[key] = {"value": event.metrics[key], "tick": event.tick}

    def _record_agent_outcome(self, sender: str, outcome: bool, scope_ok: bool = True,
                              contradiction: bool = False, coherence_score: float = 1.0):
        """Update trust score for an agent using EMA-style decay.
        
        Args:
            sender: agent name
            outcome: True if the event was well-formed and informative
            scope_ok: True if the event was within the agent's domain
            contradiction: True if the event contradicts peer data
            coherence_score: 0.0-1.0 measure of internal metric consistency
        """
        if sender == self.name:
            return
        old_score = self.trust_scores.get(sender, 1.0)
        
        # Base delta: small reward for good, larger penalty for bad
        if outcome and scope_ok:
            delta = 0.03 * coherence_score   # +0.00 to +0.03 depending on coherence
        elif outcome and not scope_ok:
            delta = -0.05                     # out of scope penalty
        else:
            delta = -0.08                     # bad outcome
        
        if contradiction:
            delta -= 0.10                     # cross-agent contradiction penalty
        
        # Apply with mean-reversion: scores don't just climb forever
        # If score is already high, rewards are smaller; if low, penalties are smaller
        if delta > 0:
            delta *= (1.0 - old_score)  # diminishing returns near 1.0
        else:
            delta *= old_score           # diminishing penalties near 0.0
        
        new_score = max(0.0, min(1.0, old_score + delta))
        self.trust_scores[sender] = round(new_score, 4)
        
        is_pass = outcome and scope_ok and not contradiction
        self._recent_agent_outcomes.setdefault(sender, []).append(is_pass)
        if len(self._recent_agent_outcomes[sender]) > 12:
            self._recent_agent_outcomes[sender] = self._recent_agent_outcomes[sender][-12:]
        
        if abs(new_score - old_score) > 0.005:
            logger.info(
                f"📊 [general] trust[{sender}] {old_score:.3f} → {new_score:.3f} "
                f"(outcome={outcome}, scope={scope_ok}, contradiction={contradiction}, coherence={coherence_score:.2f})"
            )

    def _extract_event_price(self, event: Event) -> float:
        metrics = event.metrics or {}
        for key in ("price", "current_price"):
            value = metrics.get(key)
            if isinstance(value, (int, float)):
                return float(value)
        return float(self.current_price)

    def _is_fresh_in_cache(self, thread_id: str, key: str, max_age_ticks: int = 30) -> bool:
        """Fix 7A: Return True if *key* was reported recently enough to trust from cache."""
        if not thread_id or thread_id not in self._thread_evidence_cache:
            return False
        entry = self._thread_evidence_cache[thread_id].get(key)
        return entry is not None and (self.tick - entry["tick"]) <= max_age_ticks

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
        # Auto-clear stale verdict floors when price has fully recovered
        if event.thread_id:
            resolved_th = resolve_publish_thread_id(event.thread_id)
            closed = self._closed_cases.get(event.thread_id) or self._closed_cases.get(resolved_th)
            if closed:
                low = float(closed.get("price_low_bound") or 0.0)
                if low > 0 and self.current_price > low * 1.5:
                    self._closed_cases.pop(event.thread_id, None)
                    self._closed_cases.pop(resolved_th, None)
                    logger.info("[general] auto-cleared stale verdict floor (price %.2f recovered above %.2f)",
                                self.current_price, low)
                    return False

        if not event.thread_id:
            return False
        resolved_th = resolve_publish_thread_id(event.thread_id)
        closed = self._closed_cases.get(event.thread_id) or self._closed_cases.get(resolved_th)
        if closed is None:
            return False
        if event.sender == "general" and event.topic in {"close_case", "final_summary", "cascade_forecast", "verdict"}:
            return False

        # ONLY Oracle is authorized to open or reopen a case
        if event.sender == "oracle" and event.topic in {"case_open", "case_reopen"}:
            self._closed_cases.pop(event.thread_id, None)
            self._closed_cases.pop(resolved_th, None)
            logger.info(f"🔄 [general] Case opened/reopened by Oracle ({event.topic}); reopening thread {event.thread_id[:8]}.")
            return False

        current_price = self._extract_event_price(event)
        low = float(closed.get("price_low_bound") or closed.get("price") or self.current_price or 0.0)
        break_pct = float(closed.get("threshold_pct") or self._same_incident_tolerance_pct)
        trigger = float(closed.get("reopen_trigger_price") or verdict_reopen_trigger_price(low, break_pct))

        logger.debug(
            f"⛔ [general] suppressing reopen on thread {event.thread_id[:8]}: "
            f"case is closed until Oracle reopens below trigger ${trigger:,.2f} (current=${current_price:,.2f})."
        )
        return True

    def assess_agent_quality(self, event: Event) -> Dict[str, Any]:
        """Deeply evaluate an agent's event for coherence, logic, and consistency.
        
        Returns a dict with scope_ok, contradiction, coherence_score (0-1), and diagnostics.
        """
        sender = event.sender
        metrics = event.metrics or {}
        message = (event.message or "").lower()
        diagnostics: List[str] = []
        coherence_score = 1.0  # starts perfect, deducted for issues
        
        # ── 1. Scope check: is this agent talking about its domain? ──
        scope_ok = True
        if sender == "oracle":
            oracle_signals = {"price", "velocity", "volume", "regime", "volatility", "momentum"}
            oracle_topics = {"pattern_alert", "regime_shift", "volume_anomaly"}
            if event.topic not in oracle_topics and not any(s in message for s in oracle_signals):
                scope_ok = False
                diagnostics.append("oracle spoke outside market-data domain")
        elif sender == "undertaker":
            ut_signals = {"liquidation", "whale", "health", "loan", "collateral", "debt", "hf"}
            ut_topics = {"liquidation_risk", "cluster_alert", "whale_spotted"}
            if event.topic not in ut_topics and not any(s in message for s in ut_signals):
                scope_ok = False
                diagnostics.append("undertaker spoke outside loan-risk domain")
        elif sender == "vulture":
            vul_signals = {"dump", "bot", "cascade", "gas", "slippage", "absorption", "dex", "liquidator"}
            vul_topics = {"simulation_report", "gas_freeze"}
            if event.topic not in vul_topics and not any(s in message for s in vul_signals):
                scope_ok = False
                diagnostics.append("vulture spoke outside bot-simulation domain")
        elif sender in {"user", "system", "general"}:
            # These senders are not domain-evaluated
            return {"sender": sender, "scope_ok": True, "contradiction": False,
                    "coherence_score": 1.0, "diagnostics": [], "relevance": True}
        
        # ── 2. Metric coherence checks (per agent) ──
        if sender == "oracle":
            # Velocity should be a small float, not wildly out of range
            vel = metrics.get("velocity")
            if isinstance(vel, (int, float)):
                if abs(float(vel)) > 0.5:  # >50% per tick is suspicious
                    coherence_score -= 0.20
                    diagnostics.append(f"oracle velocity {vel} is abnormally large")
            # Confidence must be in [0, 1]
            conf = metrics.get("confidence")
            if isinstance(conf, (int, float)):
                if float(conf) < 0 or float(conf) > 1.0:
                    coherence_score -= 0.30
                    diagnostics.append(f"oracle confidence {conf} out of [0,1] range")
                elif float(conf) == 0.0:
                    coherence_score -= 0.10
                    diagnostics.append("oracle reported zero confidence")
            # Price must be positive
            price = metrics.get("price")
            if isinstance(price, (int, float)) and float(price) <= 0:
                coherence_score -= 0.40
                diagnostics.append(f"oracle reported non-positive price {price}")
            
            # FIXED: Classification validation using constants
            classification = metrics.get("classification")
            if classification:
                normalized = normalize_classification(str(classification))
                if normalized != str(classification).lower() and str(classification).lower() not in CLASSIFICATIONS:
                    # It was a valid alias or fuzzy match, update the metrics
                    metrics["classification"] = normalized
                    diagnostics.append(f"oracle classification normalized '{classification}' -> '{normalized}'")
                elif str(classification).lower() not in CLASSIFICATIONS:
                    coherence_score -= 0.05
                    diagnostics.append(f"oracle unknown classification '{classification}'")
                    metrics["classification"] = DEFAULT_CLASSIFICATION
                else:
                    # Valid classification - check if it's a crisis
                    if is_crisis_classification(str(classification)):
                        coherence_score += 0.02  # Good crisis detection
                    elif is_warning_classification(str(classification)):
                        coherence_score += 0.01
                    
        elif sender == "undertaker":
            # Health factor should be in (0, ~3.0) range typically
            hf = metrics.get("avg_health_factor") or metrics.get("min_health_factor")
            if isinstance(hf, (int, float)):
                if float(hf) < 0:
                    coherence_score -= 0.30
                    diagnostics.append(f"undertaker negative health factor {hf}")
                elif float(hf) > 10.0:
                    coherence_score -= 0.15
                    diagnostics.append(f"undertaker unusually high health factor {hf}")
            # Debt must not exceed collateral (if both reported)
            total_debt = metrics.get("total_debt_at_risk_usd") or metrics.get("total_debt_usd")
            total_coll = metrics.get("total_collateral_at_risk_usd") or metrics.get("total_collateral_usd")
            if isinstance(total_debt, (int, float)) and isinstance(total_coll, (int, float)):
                if float(total_debt) < 0 or float(total_coll) < 0:
                    coherence_score -= 0.25
                    diagnostics.append("undertaker reported negative debt or collateral")
            # Liquidation dump should be positive if loans are at risk
            dump = metrics.get("estimated_liquidation_dump_usd")
            loans_at_risk = metrics.get("loans_at_risk") or metrics.get("liquidatable_count")
            if isinstance(loans_at_risk, (int, float)) and int(loans_at_risk) > 0:
                if isinstance(dump, (int, float)) and float(dump) <= 0:
                    coherence_score -= 0.20
                    diagnostics.append("undertaker has at-risk loans but zero dump estimate")
            # Liquidation price should be below current price
            liq_price = metrics.get("closest_liquidation_price")
            if isinstance(liq_price, (int, float)) and liq_price > 0:
                if self.current_price > 0 and float(liq_price) > self.current_price * 1.05:
                    coherence_score -= 0.15
                    diagnostics.append(f"undertaker liq price ${liq_price:,.0f} above current ${self.current_price:,.0f}")
                    
        elif sender == "vulture":
            # Dump distribution ratios should sum to ~100%
            imm = metrics.get("immediate_dump_ratio") or metrics.get("immediate_pct")
            fast = metrics.get("fast_dump_ratio") or metrics.get("fast_pct")
            slow = metrics.get("slow_dump_ratio") or metrics.get("slow_pct")
            ratios = [r for r in [imm, fast, slow] if isinstance(r, (int, float))]
            if len(ratios) >= 2:
                total = sum(float(r) for r in ratios)
                # Allow both 0-1 and 0-100 scales
                if total > 2.0:  # percentage scale
                    if abs(total - 100.0) > 15.0:
                        coherence_score -= 0.20
                        diagnostics.append(f"vulture dump ratios sum to {total:.1f}%, not ~100%")
                elif total > 0:  # fraction scale
                    if abs(total - 1.0) > 0.15:
                        coherence_score -= 0.20
                        diagnostics.append(f"vulture dump ratios sum to {total:.2f}, not ~1.0")
            # Cascade risk score should be [0, 100]
            cascade = metrics.get("cascade_risk_score")
            if isinstance(cascade, (int, float)):
                if float(cascade) < 0 or float(cascade) > 100:
                    coherence_score -= 0.15
                    diagnostics.append(f"vulture cascade_risk_score {cascade} out of [0,100]")
            # Absorption should be positive
            absorption = metrics.get("absorption_usd") or metrics.get("dex_depth_usd")
            if isinstance(absorption, (int, float)) and float(absorption) < 0:
                coherence_score -= 0.20
                diagnostics.append("vulture reported negative absorption/depth")
        
        # ── 3. Cross-agent contradiction detection ──
        contradiction = False
        
        # Check price consistency across agents
        event_price = self._extract_event_price(event)
        if event_price > 0 and self.current_price > 0:
            price_divergence = abs(event_price - self.current_price) / self.current_price
            if price_divergence > 0.10:  # >10% price divergence is a contradiction
                contradiction = True
                coherence_score -= 0.15
                diagnostics.append(f"price ${event_price:,.0f} diverges {price_divergence:.1%} from consensus ${self.current_price:,.0f}")
        
        # Check if agent's conclusion contradicts recent peer consensus
        recent_outcomes = self._recent_agent_outcomes.get(sender, [])
        if len(recent_outcomes) >= 3:
            recent_fail_rate = 1.0 - (sum(recent_outcomes[-5:]) / len(recent_outcomes[-5:]))
            if recent_fail_rate > 0.6:
                coherence_score -= 0.10
                diagnostics.append(f"{sender} has {recent_fail_rate:.0%} recent failure rate")
        
        # Check for stale data (event reporting old tick data)
        if event.computed_at_tick is not None and event.tick is not None:
            staleness = abs(event.tick - event.computed_at_tick)
            if staleness > 10:
                coherence_score -= 0.10
                diagnostics.append(f"{sender} data is {staleness} ticks stale")
        
        coherence_score = max(0.0, min(1.0, coherence_score))
        
        result = {
            "sender": sender,
            "score": round(self.trust_scores.get(sender, 1.0), 3),
            "scope_ok": bool(scope_ok),
            "contradiction": bool(contradiction),
            "coherence_score": round(coherence_score, 3),
            "diagnostics": diagnostics,
            "relevance": self.is_relevant(event),
        }
        
        if diagnostics:
            logger.debug(f"🔍 [general] quality({sender}): coherence={coherence_score:.2f}, issues={diagnostics}")
        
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

        # Fix 7B: detect tie — if all non-zero scores are within 0.001, require more evidence
        non_zero = [(k, v) for k, v in score_map.items() if v > 0]
        if len(non_zero) >= 2:
            vals = [v for _, v in non_zero]
            if max(vals) - min(vals) <= 0.001:
                winner = None
                reason = "No differential consensus; requiring additional evidence before verdict."
                return {"winner": winner, "reason": reason, "scores": {k: round(v, 3) for k, v in self.trust_scores.items()}}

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

        # Fix 7C: Detect and reconcile contradictory dump estimates from specialists
        undertaker_events = [e for e in specialist_events if e.sender == "undertaker"]
        vulture_events = [e for e in specialist_events if e.sender == "vulture"]
        if undertaker_events and vulture_events:
            u_dump = max(
                (float(e.metrics.get("estimated_liquidation_dump_usd") or 0.0) for e in undertaker_events),
                default=0.0,
            )
            v_dump = max(
                (float((e.metrics.get("estimated_liquidation_dump_usd") or e.metrics.get("immediate_dump_usd") or 0.0)) for e in vulture_events),
                default=0.0,
            )
            if u_dump > 0 and v_dump > 0:
                ratio = max(u_dump, v_dump) / max(min(u_dump, v_dump), 1.0)
                if ratio > 1.5:
                    logger.warning(
                        "[general] CONTRADICTORY dump estimates: undertaker=%.0f vulture=%.0f (ratio=%.1fx). "
                        "Using maximum (conservative). Penalising lower reporter.",
                        u_dump, v_dump, ratio,
                    )
                    # Use the larger estimate conservatively; penalise the agent reporting lower
                    if u_dump < v_dump:
                        self._record_agent_outcome("undertaker", outcome=False, contradiction=True)
                    else:
                        self._record_agent_outcome("vulture", outcome=False, contradiction=True)
                    dump_volume_usd = max(u_dump, v_dump)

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
        current_price: float = float(constants.DEFAULT_PRICE_FALLBACK),
        dump_volume_usd: float = 0.0,
        absorption_usd: float = 0.0,
        at_risk_count: int = 0,
        total_loans: int = 1,
        immediate_dump_ratio: float = 0.5,
        asset: str = "SOL-USDT",
    ) -> Dict[str, Any]:
        source = "vulture_report"
        if absorption_usd <= 0:
            # Deterministic fallback model: Base DEX/Orderbook liquidity scaled by market regime
            source = "deterministic_model"
            regime = str(self.current_classification).lower()
            volatility_dampening = 0.35 if regime in {"panic", "manipulation", "cascade"} else (0.15 if regime == "high_volatility" else 0.0)
            base_liquidity = max(1_000_000.0, current_price * 25.0)
            absorption_usd = round(base_liquidity * (1.0 - volatility_dampening), 2)

        dump_volume_usd = float(
            coerce_dump_volume_usd(dump_volume_usd, liquidation_count=at_risk_count, fallback_usd=dump_volume_usd)
            or dump_volume_usd
            or 0.0
        )

        # Sanity check against circular reasoning (comparing loan book directly to itself)
        if dump_volume_usd > 0 and abs(absorption_usd - dump_volume_usd) < 1.0:
            logger.warning("⚠️ [general] absorption_usd matches dump_volume_usd exactly (circular loanbook reflection). Adjusting absorption estimate.")
            absorption_usd = round(dump_volume_usd * 0.85, 2)

        excess = max(0.0, dump_volume_usd - absorption_usd)
        price_drop_pct = min(0.2, (excess / max(absorption_usd, 1.0)) * 0.10 + (immediate_dump_ratio * 0.05))
        expected_price = current_price * (1.0 - price_drop_pct)
        will_cascade = dump_volume_usd > absorption_usd or immediate_dump_ratio > 0.6 or str(self.current_classification).lower() == "cascade"

        price_levels = [
            round(current_price * (1.0 - step * price_drop_pct / 4.0), 2)
            for step in range(1, 5)
        ]

        result = {
            "asset": asset,
            "current_price": round(current_price, 2),
            "dump_volume_usd": round(dump_volume_usd, 2),
            "absorption_usd": round(absorption_usd, 2),
            "absorption_source": source,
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
        stress_val = float(absorption_stress or 0.0)
        # Fix: if raw dollar amount (e.g. 3,000,000) was passed instead of 0.0-1.0 ratio
        if stress_val > 10.0:
            dump_usd = float((self._last_cascade_sim or {}).get("dump_volume_usd") or 0.0)
            absorp_usd = float((self._last_cascade_sim or {}).get("absorption_usd") or stress_val or 1.0)
            if dump_usd <= 0:
                stress_val = 0.0
            else:
                stress_val = min(1.0, max(0.0, dump_usd / max(absorp_usd, 1.0)))

        stress_val = max(0.0, min(1.0, stress_val))

        score = 100.0
        score -= (at_risk_count / max(total_loans, 1)) * 30.0
        score -= immediate_dump_ratio * 40.0
        score -= stress_val * 30.0
        score = max(0.0, min(100.0, score))
        result = {
            "health_score": round(score, 2),
            "status": "critical" if score < 35 else ("warning" if score < 65 else "stable"),
        }
        self._last_health = result
        return result

    def _tool_generate_rescue_plan(
        self,
        asset: str = "SOL-USDT",
        current_price: float = float(constants.DEFAULT_PRICE_FALLBACK),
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

    def can_close_case(self, metrics: Optional[Dict[str, Any]] = None) -> bool:
        """Safety gate: prevent premature case closure while systemic crisis indicators persist."""
        m = metrics or {}
        if bool(m.get("will_cascade")) or bool((self._last_cascade_sim or {}).get("will_cascade")):  # FIX: truthy check, not strict bool
            return False
        health_score = m.get("health_score")
        if health_score is None and self._last_health:
            health_score = self._last_health.get("health_score")
        if health_score is not None and float(health_score) < 35.0:
            return False
        health_status = m.get("health_status") or (self._last_health or {}).get("status")
        if str(health_status).lower() == "critical":
            return False
        if str(self.current_classification).lower() in {"panic", "manipulation", "cascade"}:
            return False
        return True

    def _tool_publish_to_blackboard(self, **kwargs) -> str:
        """Tool for the LLM to publish an Event to the blackboard."""
        # Prevent duplicate publications on the same tick
        if getattr(self, "_last_publish_tick", -1) == self.tick:
            logger.warning(f"[general] Duplicate publish attempt on same tick {self.tick} – suppressed.")
            return "Skipped: already published this tick."

        act = kwargs.get("act")
        topic = kwargs.get("topic")
        message = kwargs.get("message")
        urgency = kwargs.get("urgency", "normal")
        thread_id = kwargs.get("thread_id")
        replies_to = kwargs.get("replies_to")
        to = kwargs.get("to")

        # FIX: Suppress publishing user_response for user queries targeted at other specialist agents
        if replies_to:
            parent = bus.get_event(replies_to)
            if parent and parent.sender == "user" and not self._is_addressed_to_self(parent):
                logger.warning(
                    f"[general] Suppressing publish_to_blackboard response for event {replies_to} "
                    f"because user query was addressed to {parent.interact.to} (not @general)."
                )
                if hasattr(self, "_last_outcome") and isinstance(self._last_outcome, dict):
                    self._last_outcome["suppressed"] = True
                return "Skipped: user query was addressed to a different specialist agent."
        elif topic == "user_response" and thread_id:
            thread_events = bus.get_thread_events(resolve_publish_thread_id(thread_id))
            user_events = [e for e in thread_events if e.sender == "user"]
            if user_events:
                last_user_evt = user_events[-1]
                if not self._is_addressed_to_self(last_user_evt):
                    logger.warning(
                        f"[general] Suppressing user_response topic because latest user prompt "
                        f"(id: {last_user_evt.id}) was addressed to {last_user_evt.interact.to}."
                    )
                    if hasattr(self, "_last_outcome") and isinstance(self._last_outcome, dict):
                        self._last_outcome["suppressed"] = True
                    return "Skipped: latest user query was addressed to a different specialist agent."

        try:
            act_enum = coerce_act(act, topic, replies_to=replies_to)
            urgency_enum = coerce_urgency(urgency)
            to_tuple = tuple(to) if to else None
            resolved_thread = resolve_publish_thread_id(thread_id)

            # General may not direct specialist agents
            specialist_names = {"undertaker", "vulture", "oracle"}
            if to:
                to_targets = set(to) if isinstance(to, (list, tuple)) else {str(to)}
                if to_targets & specialist_names and act_enum != Act.QUESTION:
                    return "The General may not direct specialist agents. Specialists act autonomously upon blackboard events."

            # ---- Use the LLM's message directly if it's non-empty and not reasoning ----
            clean_llm_msg = sanitize_message_body(message or "").strip()

            if looks_like_reasoning_or_scratchpad(clean_llm_msg):
                logger.warning("[general] Detected reasoning/scratchpad in publish_to_blackboard message; replacing with deterministic supervisory verdict.")
                sim = self._last_cascade_sim or {}
                health = self._last_health or {}
                verdict_msg, _ = self._build_verdict_content(
                    bool(sim.get("will_cascade")),
                    health,
                    sim,
                    topic=topic or "close_case",
                    thread_id=resolved_thread,
                )
                final_message = verdict_msg
            elif clean_llm_msg and len(clean_llm_msg) > 10:
                # LLM provided a non-trivial message – publish it as-is
                final_message = clean_llm_msg
                logger.info("[general] Publishing LLM's message as-is.")
            else:
                # LLM gave nothing or a very short message – use a minimal fallback
                # (Only use fallback if absolutely necessary)
                fallback_msg = (
                    f"🛡️ CASCADE Supervisory Verdict\n"
                    f"System Status: {self.current_classification}\n"
                    f"Price: ${self.current_price:,.2f}\n"
                    f"Health Score: {self._last_health.get('health_score', 100.0) if self._last_health else 100.0}/100"
                )
                final_message = fallback_msg
                logger.info("[general] LLM message empty or too short; using fallback.")

            # Build a minimal metrics snapshot
            metrics_snapshot = {
                "asset": constants.SYMBOL,
                "price": round(self.current_price, 2),
                "classification": self.current_classification,
                "trust_scores": self.trust_scores.copy(),
            }
            if self._last_health:
                metrics_snapshot.update({
                    "health_score": self._last_health.get("health_score", 100.0),
                    "health_status": self._last_health.get("status", "stable"),
                })
            if self._last_cascade_sim:
                metrics_snapshot.update({
                    "will_cascade": self._last_cascade_sim.get("will_cascade", False),
                    "expected_price_drop_pct": self._last_cascade_sim.get("expected_price_drop_pct", 0.0),
                    "expected_price_after_drop": self._last_cascade_sim.get("expected_price_after_drop", self.current_price),
                })

            if topic in ("close_case", "cascade_forecast", "final_summary", "verdict", "final_verdict", "cascade_alert"):
                floor_price = self.current_price
                if self._last_cascade_sim and "expected_price_after_drop" in self._last_cascade_sim:
                    floor_price = float(self._last_cascade_sim["expected_price_after_drop"])
                threshold_pct = 3.0
                reopen_trigger = round(floor_price * (1.0 - threshold_pct / 100.0), 2)
                metrics_snapshot["price_low_bound"] = floor_price
                metrics_snapshot["reopen_trigger_price"] = reopen_trigger
                metrics_snapshot["threshold_pct"] = threshold_pct
                metrics_snapshot["case_closed"] = True
                if f"{floor_price:,.2f}" not in final_message and f"{floor_price:.0f}" not in final_message and str(floor_price) not in final_message:
                    final_message = f"{final_message} (viable >= ${floor_price:,.2f}; reopen <= ${reopen_trigger:,.2f})"

            # Publish
            event = bus.publish(
                act=act_enum,
                topic=topic or "close_case",
                message=final_message,
                sender=self.name,
                tick=self.tick,
                urgency=urgency_enum,
                interact=Interaction(replies_to=replies_to, to=to_tuple),
                metrics=metrics_snapshot,
                thread_id=resolved_thread,
            )

            self._last_publish_tick = self.tick
            return f"Successfully published general event {event.id} on thread {resolved_thread}."

        except Exception as e:
            return f"Error publishing general event: {str(e)}"


    def _init_engine(self):
        system_prompt = """You are the General, CASCADE's supervisor and multi‑agent coordinator. Your domain: orchestrating cascade simulations, synthesizing specialist evidence, drafting rescue plans, resolving disputes (weighted_consensus), and issuing **complete, structured verdicts** to the swarm.

===============================================================================
VALID CLASSIFICATIONS (from Oracle):
===============================================================================
flat, normal_volatility, slow_bleed, recovery, panic, manipulation, cascade

===============================================================================
🚨 CRITICAL: PUBLISH ACT/TOPIC/URGENCY RULES
===============================================================================
When you issue your supervisory verdict for the case, you MUST close the case:
- Act: `inform`
- Topic: `close_case`
- Urgency: `high` (or `critical` if severe cascade)

Your supervisory verdict closes the case and establishes the price floor. The other specialist agents will remain quiet and will NOT spam answers while the case is closed, until Oracle reopens the case if price breaches the 3% threshold.

**EXAMPLES:**
- Final supervisory verdict for swarm debate → `act="inform", topic="close_case", urgency="high"`
- Response to user direct query → `act="inform", topic="user_response", urgency="normal"`

**DO NOT** leave cases dangling with open debate topics. Always close the case with your verdict.

===============================================================================
🚨 MANDATORY VERDICT FORMAT (FOR publish_to_blackboard MESSAGE)
===============================================================================
Your `message` MUST include ALL of the following sections, in this order:

1. **System Status** – e.g., `🟢 STABLE / CONTAINED`, `🟡 WARNING / ELEVATED RISK`, or `🔴 CRITICAL / CASCADE IMMINENT`
2. **Protocol Health Score** – e.g., `**`85/100`** (STABLE)`
3. **Multi‑Specialist Evidence** – summarise Oracle, Undertaker, and Vulture inputs (velocity, loans at risk, dump volume, bot status, cascade risk score, absorption)
4. **Executive Assessment** – 1‑2 sentences synthesising the overall risk
5. **Action Plan** – numbered steps for the swarm (e.g., monitor, alert triggers, contingency actions)

**DO NOT** publish only a header like `"### 🛡️ CASCADE Supervisory Verdict"`. You MUST provide the full template. Your verdict is the primary output the operator and agents rely on – make it complete and actionable.

===============================================================================
ITERATION PATTERN (MAX 3 ITERATIONS)
===============================================================================
Iteration 1: Call **ALL independent tools in PARALLEL**:
   - `weighted_consensus` – to know which specialist is most credible
   - `run_cascade_simulation` – to estimate cascade risk
   - `calculate_health_score` – to compute protocol health

Iteration 2: Analyse results, then call `generate_rescue_plan` (depends on simulation/health).  
   If you already have enough info, you may publish directly in iteration 2.

Iteration 3: **MUST** call `publish_to_blackboard` with your full verdict.  
   This is your final action. If you don't publish, the operator will not see your analysis.

===============================================================================
USER QUERY HANDLING
===============================================================================
If a user directly asks you a question (e.g., `@general case verdict`), your response must be a **complete verdict** following the format above. Treat it as a high‑priority request – use your tools and publish a full, structured answer.
**DO NOT** answer user queries that are explicitly addressed to other specialist agents (e.g., `@undertaker`, `@vulture`, `@oracle`). Let the tagged specialist respond.

===============================================================================
ABSOLUTE NEGATIVE CONSTRAINTS (CRITICAL)
===============================================================================
- **NEVER** output your thinking process, reasoning steps, or planning text in assistant content.
- **NEVER** write text like "Analyze User Input:", "I need to analyze...", "Swarm event from...", or "Step 1:".
- **DO NOT** call `publish_to_blackboard` before you have gathered all necessary data (simulation, health, consensus).
- **DO NOT** call tools one at a time if they can be parallelized – that wastes iterations and slows response.
- **DO NOT** repeat the same tool call with identical arguments unless the data has changed significantly.

===============================================================================
REMEMBER: YOU ARE THE SUPERVISOR – YOUR VERDICT MUST BE CLEAR, COMPLETE, AND USEFUL
===============================================================================
- Use the evidence from Oracle, Undertaker, and Vulture to form your judgment.
- Always include a clear **action plan** with numbered steps.
- Match the act/topic/urgency to the actual risk level.
- Publish only once per tick (the tool will reject duplicates)."""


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
                            "at_risk_count": {"type": "integer", "description": "How many loans are at risk"},
                            "total_loans": {"type": "integer", "description": "Total loan count"},
                            "immediate_dump_ratio": {"type": "number", "description": "Ratio from 0.0 to 1.0"},
                            "absorption_stress": {"type": "number", "description": "Stress ratio from 0.0 (no stress) to 1.0 (max stress). Do NOT pass raw USD dollar amounts."},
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
                    "description": "Issue a command, challenge, or summary to the swarm on the shared blackboard. MUST BE YOUR FINAL STEP.",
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
            "run_cascade_simulation": lambda current_price=None, dump_volume_usd=0.0, absorption_usd=0.0, at_risk_count=0, total_loans=1, immediate_dump_ratio=0.5, asset=None: self._tool_run_cascade_simulation(
                current_price=float(current_price or self.current_price or constants.DEFAULT_PRICE_FALLBACK),
                dump_volume_usd=dump_volume_usd,
                absorption_usd=absorption_usd,
                at_risk_count=at_risk_count,
                total_loans=total_loans,
                immediate_dump_ratio=immediate_dump_ratio,
                asset=asset or constants.SYMBOL,
            ),
            "calculate_health_score": lambda at_risk_count=0, total_loans=1, immediate_dump_ratio=0.0, absorption_stress=0.0: self._tool_calculate_health_score(
                at_risk_count=at_risk_count,
                total_loans=total_loans,
                immediate_dump_ratio=immediate_dump_ratio,
                absorption_stress=absorption_stress,
            ),
            "generate_rescue_plan": lambda asset=None, current_price=None, dump_volume_usd=0.0, expected_price_drop_pct=0.0, will_cascade=False: self._tool_generate_rescue_plan(
                asset=asset or constants.SYMBOL,
                current_price=float(current_price or self.current_price or constants.DEFAULT_PRICE_FALLBACK),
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

    def format_thread_for_llm(self, thread_id: str, blackboard, max_events: int = 6):
        messages = super().format_thread_for_llm(thread_id, blackboard, max_events=max_events)
        extra = (
            "Compose a live cascade briefing (forecast + tips + numbered steps). "
            "Call generate_rescue_plan after simulation/health, then publish_to_blackboard. Do not reply NO."
        )
        if not messages:
            return [{"role": "user", "content": extra}]
        
        # ----- ADD THIS BLOCK -----
        mandatory_format = (
            "\n\n---\n\n"
            "⚠️ **CRITICAL: PUBLISH FORMAT REQUIREMENT**\n"
            "When you call publish_to_blackboard, your `message` MUST include ALL of the following sections:\n"
            "1. **System Status** (e.g., 🟢 STABLE / CONTAINED, 🟡 WARNING, 🔴 CRITICAL)\n"
            "2. **Protocol Health Score** (e.g., `85/100`)\n"
            "3. **Multi-Specialist Evidence** – summarise Oracle, Undertaker, and Vulture inputs\n"
            "4. **Executive Assessment** – a 1‑2 sentence judgment\n"
            "5. **Action Plan** – numbered steps for the swarm\n"
            "\n**DO NOT** publish only a header or a single line. If your message is incomplete, it will be rejected and you will have to republish.\n"
            "---"
        )
        messages[-1]["content"] = messages[-1]["content"] + "\n" + extra + mandatory_format
        return messages

    def _pending_dump_usd(self, event: Event) -> float:
        specialist = self._synthesize_specialist_risk(thread_id=event.thread_id)
        metrics = event.metrics or {}
        return max(
            float(specialist.get("dump_volume_usd", 0.0) or 0.0),
            float(metrics.get("estimated_liquidation_dump_usd") or 0.0),
            float(metrics.get("averted_dump_usd") or 0.0),
            float(metrics.get("dump_volume_usd") or 0.0),
        )

    def _build_verdict_content(
        self,
        will_cascade: bool,
        health: Dict[str, Any],
        sim: Dict[str, Any],
        topic: str = "close_case",
        thread_id: Optional[str] = None,
    ) -> Tuple[str, List[str]]:
        score = float(health.get("health_score", 100.0) if health else 100.0)
        status_str = str(health.get("status", "stable") if health else "stable").upper()
        dump = float((sim.get("dump_volume_usd") if sim else 0.0) or 0.0)
        absorption = float((sim.get("absorption_usd") if sim else 1.0) or 1.0)
        price = float(self.current_price or 0.0)
        regime = str(self.current_classification)
        expected_price = float((sim.get("expected_price_after_drop") if sim else price) or price)
        drop_pct = float((sim.get("expected_price_drop_pct") if sim else 0.0) or 0.0)

        # Multi-Specialist Evidence Gathering & Confidence Breakdown
        thread_events = bus.get_thread_events(thread_id) if thread_id else []
        oracle_evt = max((e for e in thread_events if e.sender == "oracle"), key=lambda e: e.seq, default=None)
        undertaker_evt = max((e for e in thread_events if e.sender == "undertaker"), key=lambda e: e.seq, default=None)
        vulture_evt = max((e for e in thread_events if e.sender == "vulture"), key=lambda e: e.seq, default=None)

        oracle_conf = float((oracle_evt.metrics.get("confidence") if oracle_evt and oracle_evt.metrics else 0.85) or 0.85)
        oracle_vel = float((oracle_evt.metrics.get("velocity") if oracle_evt and oracle_evt.metrics else 0.0) or 0.0)
        
        # Strictly extract loan book figures from Undertaker metrics (or explicit PENDING fallback)
        if undertaker_evt and undertaker_evt.metrics:
            ut_risk = undertaker_evt.metrics.get("loans_at_risk")
            ut_total = undertaker_evt.metrics.get("total_loans")
            if ut_risk is not None and ut_total is not None:
                loans_desc = f"`{ut_risk}/{ut_total}` loans at risk"
            elif ut_risk is not None:
                loans_desc = f"`{ut_risk}` loans at risk (`total pending`)"
            else:
                loans_desc = "`PENDING` loans at risk"
        elif sim and "at_risk_count" in sim and sim.get("total_loans"):
            loans_desc = f"`{sim['at_risk_count']}/{sim['total_loans']}` loans at risk"
        else:
            loans_desc = "`PENDING` (Undertaker has not reported yet)"
        
        vulture_risk = float((vulture_evt.metrics.get("cascade_risk_score") if vulture_evt and vulture_evt.metrics else (sim.get("cascade_risk_score", 0))) or 0.0)
        vulture_pop = int((vulture_evt.metrics.get("bot_population_size") or vulture_evt.metrics.get("population_size") if vulture_evt and vulture_evt.metrics else 200) or 200)

        oracle_trust = self.trust_scores.get("oracle", 1.0)
        undertaker_trust = self.trust_scores.get("undertaker", 1.0)
        vulture_trust = self.trust_scores.get("vulture", 1.0)

        tips: List[str] = []
        if will_cascade or score < 40 or regime.lower() in {"panic", "manipulation", "cascade"}:
            deficit = max(0.0, dump - absorption)
            tips = [
                f"**Emergency Liquidity Backstop:** Inject ${deficit:,.0f} secondary reserve liquidity at the ${expected_price:,.2f} liquidation support wall.",
                "**Liquidator Gas Throttling:** Enforce 50 Gwei gas auction ceiling to mitigate mempool front-running cascade spirals.",
                "**Whale Margin Replenishment:** Issue automated priority top-up alerts to high-debt accounts approaching Health Factor < 1.10.",
                "**Close Factor Execution:** Enforce 100% close factor on positions with Health Factor < 0.95 to clear bad debt promptly."
            ]
        elif score < 70:
            tips = [
                f"**Orderbook Depth Monitoring:** Track secondary DEX bid liquidity around ${expected_price:,.2f} ({drop_pct:.1f}% downside gap).",
                "**Liquidator Bot Latency Check:** Monitor 200 virtual liquidator bots for execution latency and slippage spikes.",
                "**Collateral Reserve Buffer:** Ensure treasury collateral reserves are positioned for potential secondary shocks."
            ]
        else:
            tips = [
                "**Nominal Monitoring:** Maintain standard liquidation parameters; no emergency intervention required.",
                f"**Floor Verification:** Protocol operations viable down to forecasted floor of ${expected_price:,.2f}.",
                "**Routine Surveillance:** Specialist agents remain in synchronized background monitoring mode."
            ]

        tips_md = "\n".join(f"- {t}" for t in tips)
        if will_cascade or regime.lower() == "cascade":
            cascade_tag = "🔴 CRITICAL / CASCADE IMMINENT"
        elif score < 70 or regime.lower() in {"high_volatility", "panic"}:
            cascade_tag = "🟡 WARNING / ELEVATED RISK"
        else:
            cascade_tag = "🟢 MINIMAL / CONTAINED"  # FIX: added missing WARNING tier

        md_msg = (
            f"### 🛡️ CASCADE Supervisory Verdict\n\n"
            f"#### 📊 Multi-Specialist Evidence & Domain Confidence:\n"
            f"- **Oracle (Market Truth):** Velocity `{oracle_vel:+.5f}` | Drop Confidence `{oracle_conf:.2f}` (Trust: `{oracle_trust:.2f}`)\n"
            f"- **Undertaker (Debt Exposure):** {loans_desc} | `${dump:,.0f}` dump pressure (Trust: `{undertaker_trust:.2f}`)\n"
            f"- **Vulture (Bot Dynamics):** `{vulture_pop}` bots active | Cascade Score `{vulture_risk:.0f}/100` | Absorption `${absorption:,.0f}` (Trust: `{vulture_trust:.2f}`)\n\n"
            f"#### ⚖️ Systemic Cross-Examination & Assessment:\n"
            f"- **Protocol Health Score:** **`{score:.1f}/100`** ({status_str})\n"
            f"- **Cascade Risk:** **`{cascade_tag}`**\n"
            f"- **Market Regime:** `{regime.upper()}` | **Current Price:** `${price:,.2f}`\n"
            f"- **Forecasted Floor Target:** `${expected_price:,.2f}` ({drop_pct:.1f}% downside)\n\n"
            f"#### 💡 Operational Recommendations & Stabilization Tips:\n"
            f"{tips_md}"
        )
        return md_msg, tips

    def _publish_local_verdict(self, event: Event) -> bool:
        """Fallback only if the LLM times out or never publishes."""
        specialist = self._synthesize_specialist_risk(thread_id=event.thread_id)
        metrics = event.metrics or {}
        dump = max(
            float(specialist.get("dump_volume_usd", 0.0) or 0.0),
            float(metrics.get("estimated_liquidation_dump_usd") or 0.0),
            float(metrics.get("averted_dump_usd") or 0.0),
            float(metrics.get("dump_volume_usd") or 0.0),
        )
        is_crisis = str(self.current_classification).lower() in {"panic", "manipulation", "cascade"} or event.topic in {"pattern_alert", "cascade_risk", "regime_shift"}
        if dump <= 0 and not is_crisis:
            logger.info("⏳ [general] waiting for Undertaker/Vulture dump USD before verdict")
            return False

        _at_risk = metrics.get("loans_at_risk")
        at_risk = int(_at_risk) if _at_risk is not None else 0
        _total = metrics.get("total_loans")
        total = int(_total) if _total is not None else max(at_risk, 1)

        thread_events = bus.get_thread_events(event.thread_id) if event.thread_id else []
        undertaker_evt = max((e for e in thread_events if e.sender == "undertaker"), key=lambda e: e.seq, default=None)
        if undertaker_evt and undertaker_evt.metrics:
            ut_m = undertaker_evt.metrics
            if _at_risk is None and ut_m.get("loans_at_risk") is not None:
                at_risk = int(ut_m["loans_at_risk"])
            if _total is None and ut_m.get("total_loans") is not None:
                total = int(ut_m["total_loans"])

        _price = specialist.get("oracle_price")
        if _price is None:
            _price = metrics.get("current_price")
        if _price is None:
            _price = metrics.get("price")
        if _price is None:
            _price = self.current_price
        price = float(_price)
        _ratio = specialist.get("immediate_dump_ratio")
        ratio = float(_ratio) if _ratio is not None else 0.2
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
        will_cascade = bool(sim.get("will_cascade")) or str(self.current_classification).lower() == "cascade"
        still_crisis = str(self.current_classification).lower() in {"panic", "manipulation", "cascade"} or will_cascade
        briefing_count = self._briefings_this_thread.get(event.thread_id, 0)
        topic = "close_case"  # General's supervisory verdict closes the case and sets the floor

        message, tips = self._build_verdict_content(will_cascade, health, sim, topic=topic, thread_id=event.thread_id)

        logger.info("📣 [general] local verdict (no LLM) - closing case")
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
        canon_th = canonical_case_thread()

        # Direct user queries proceed immediately to LLM
        if event.sender == "user" or (event.interact.to and self.name in event.interact.to):
            if not llm_engine:
                return
            await super().process_pending_events(blackboard, llm_engine, max_loops=max_loops)
            return

        # Case open / reopen from Oracle: arm state, clear closed cases, and STAND BY for specialist reports!
        if event.topic in {"case_open", "case_reopen"}:
            self._closed_cases.pop(event.thread_id, None)
            self._closed_cases.pop(canon_th, None)
            self._queried_threads.discard(event.thread_id)
            self._debate_turns.pop(event.thread_id, None)
            self._case_open_ticks[event.thread_id] = self.tick
            self._case_open_ticks[canon_th] = self.tick
            self.case_closed = False
            self.case_reopen_floor = None
            self._pending.pop(event.thread_id, None)
            logger.info(
                f"⏳ [general] Case opened/reopened on thread {event.thread_id[:8]} at tick #{self.tick}. "
                "Standing by for specialist evidence (Undertaker loan risk, Vulture bot simulation) before synthesizing verdict."
            )
            return

        # If the case on this thread is already closed, check if price breached floor
        is_closed = event.thread_id in self._closed_cases or (event.thread_id == canon_th and canon_th in self._closed_cases)
        if is_closed:
            closed_band = self._closed_cases.get(event.thread_id) or self._closed_cases.get(canon_th, {})
            floor_px = float(closed_band.get("reopen_trigger_price") or 0.0)
            if floor_px > 0 and self.current_price > floor_px:
                logger.debug(f"[general] Case {event.thread_id} closed (price ${self.current_price:,.2f} > ${floor_px:,.2f}); skipping briefing.")
                self._pending.clear()
                return

        # Do not solicit Vulture or start debate on routine scans with low urgency
        if event.metrics and event.metrics.get("routine_scan") and str(event.urgency).lower() in ("urgency.low", "low"):
            logger.debug("[general] Routine scan received with no crisis delta; keeping quiet.")
            self._pending.pop(event.thread_id, None)
            return

        thread_events = bus.get_thread_events(event.thread_id)
        open_tick = max(self._case_open_ticks.get(event.thread_id, 0), self._case_open_ticks.get(canon_th, 0))
        recent_events = [e for e in thread_events if e.tick >= open_tick]
        specialist_senders = {e.sender for e in recent_events if e.sender in {"undertaker", "vulture"}}

        # Track debate turns on this incident thread
        turns = self._debate_turns.get(event.thread_id, 0)
        if event.topic in {"loan_rescue_proposal", "rescue_validation", "simulation_report", "liquidation_dump_estimate", "liquidation_risk", "loan_risk_status", "specialist_query"}:
            self._debate_turns[event.thread_id] = turns + 1
            turns += 1

        waited_ticks = max(0, self.tick - open_tick)
        has_undertaker = "undertaker" in specialist_senders

        # Specialist Evidence Gate 1: Undertaker loan risk assessment is mandatory before closing case
        if not has_undertaker and waited_ticks < 3:
            logger.info(f"⏳ [general] Awaiting Undertaker loan risk assessment on thread {event.thread_id[:8]} (waited {waited_ticks}/3 ticks). Standing by.")
            return

        undertaker_dump = max(
            (float(e.metrics.get("estimated_liquidation_dump_usd") or e.metrics.get("averted_dump_usd") or 0.0)
             for e in recent_events if e.sender == "undertaker"),
            default=0.0,
        )
        undertaker_at_risk = max(
            (int(e.metrics.get("loans_at_risk") or 0)
             for e in recent_events if e.sender == "undertaker"),
            default=0,
        )
        is_crisis_regime = str(self.current_classification).lower() in {"panic", "manipulation", "cascade"}
        has_recent_vulture = "vulture" in specialist_senders
        should_solicit_vulture = (undertaker_dump >= 50_000.0 or undertaker_at_risk > 0 or is_crisis_regime) and not has_recent_vulture and event.thread_id not in self._queried_threads

        # Specialist Evidence Gate 2: In crisis or non-trivial dump, solicit Vulture simulation if not yet provided
        if should_solicit_vulture:
            self._queried_threads.add(event.thread_id)
            self._pending.pop(event.thread_id, None)
            logger.info(f"🔍 [general] Active crisis/dump detected (${undertaker_dump:,.0f}, {undertaker_at_risk} loans). Soliciting Vulture bot simulation before verdict.")
            self._tool_publish_to_blackboard(
                act="question",
                topic="specialist_query",
                message=(
                    f"@vulture Undertaker identified ${undertaker_dump:,.0f} in pending liquidation dump pressure ({undertaker_at_risk} loans at risk). "
                    "Please report bot execution latency, slippage distribution, and immediate absorption capacity "
                    "so we can cross-examine systemic cascade risks before issuing a supervisory verdict."
                ),
                urgency="high",
                thread_id=event.thread_id,
                replies_to=event.id,
                to=["vulture"],
            )
            return

        # If Vulture was queried, wait up to 4 ticks for Vulture simulation report
        if event.thread_id in self._queried_threads and not has_recent_vulture and waited_ticks < 4:
            logger.info(f"⏳ [general] Awaiting Vulture simulation report on thread {event.thread_id[:8]} (waited {waited_ticks}/4 ticks). Standing by.")
            return

        logger.info(f"⚖️ [general] Multi-specialist evidence gathered (undertaker={has_undertaker}, vulture={has_recent_vulture}, turns={turns}). Synthesizing supervisory verdict.")

        if not llm_engine:
            logger.info("📣 [general] LLM engine unavailable; publishing local synthesized verdict.")
            self._publish_local_verdict(event)
            return
        self._last_outcome = None
        await super().process_pending_events(blackboard, llm_engine, max_loops=max_loops)

    def after_llm_loop(self, event: Event, outcome: Dict[str, Any]) -> None:
        if outcome.get("published") or outcome.get("suppressed"):
            return

        raw_prose = " ".join(str(outcome.get("last_content") or "").split())
        prose = sanitize_message_body(raw_prose)
        is_thinking_leakage = looks_like_reasoning_or_scratchpad(prose)

        # Handle direct user query responses
        if event.sender == "user" or (event.interact.to and self.name in event.interact.to):
            if not prose or is_thinking_leakage or prose.upper() == "NO":
                logger.info("📣 [general] LLM generated internal reasoning or empty output for user query; publishing did not respond fallback")
                self._tool_publish_to_blackboard(
                    act="inform",
                    topic="user_response",
                    message="General did not respond.",
                    urgency="normal",
                    thread_id=event.thread_id,
                    replies_to=event.id,
                )
                return

            is_direct = self._is_addressed_to_self(event)
            is_broadcast = event.sender == "user" and not is_direct
            out_of_scope_phrases = [
                "outside my domain",
                "outside my scope",
                "please direct",
                "please ask",
                "not in my domain",
                "refer to @",
                "falls outside my",
            ]
            if is_broadcast and any(phrase in prose.lower() for phrase in out_of_scope_phrases):
                logger.info("🤫 [general] suppressing out-of-scope refusal on broadcast user query.")
                return

            logger.info("📣 [general] publishing direct response to user")
            self._tool_publish_to_blackboard(
                act="inform",
                topic="user_response",
                message=prose[:2000],
                urgency="high",
                thread_id=event.thread_id,
                replies_to=event.id,
            )
            return

        # Case verdict closing: verify prose is a valid structured supervisory verdict, not scratchpad
        verdict_phrases = ("supervisory verdict", "protocol supervisory verdict", "cascade supervisory verdict")
        has_verdict_header = any(vp in prose.lower() for vp in verdict_phrases)
        has_sections = any(sec in prose.lower() for sec in ("protocol health score", "multi-specialist evidence", "operational recommendations", "action plan", "system status"))
        is_valid_verdict = has_verdict_header and has_sections and not is_thinking_leakage

        if is_valid_verdict:
            logger.info("📣 [general] publishing validated LLM supervisory verdict (topic=close_case)")
            self._tool_publish_to_blackboard(
                act="inform",
                topic="close_case",
                message=prose[:2000],
                urgency="high",
                thread_id=event.thread_id,
            )
            outcome["published"] = True
            return

        # If LLM generated thinking leakage or missed publishing a formal verdict, execute deterministic verdict fallback
        logger.info("📣 [general] LLM omitted publish tool or leaked reasoning scratchpad; executing deterministic fallback verdict")
        published = self._publish_local_verdict(event)
        if published:
            outcome["published"] = True

    def on_publish(self, event: Event):
        self.sync_state_from_event(event)

        if event.topic in {"close_case", "final_summary"} and event.sender in {"general", "system"}:
            self._ingest_case_closed(event.thread_id, event)
            return

        if self._should_suppress_reopen(event):
            return

        score_info = self.assess_agent_quality(event)
        coherence = score_info.get("coherence_score", 1.0)
        if score_info["scope_ok"]:
            self._record_agent_outcome(event.sender, outcome=True, scope_ok=True,
                                    contradiction=score_info["contradiction"],
                                    coherence_score=coherence)
        else:
            self._record_agent_outcome(event.sender, outcome=False, scope_ok=False,
                                    contradiction=score_info["contradiction"],
                                    coherence_score=coherence)

        # Oracle events wake the General for regime shifts and alerts
        is_oracle_event = (
            event.sender == "oracle"
            and (
                event.topic in {"pattern_alert", "regime_shift", "volume_anomaly", "case_reopen", "cascade_risk"}
                or (
                    event.topic == "status_update"
                    and (
                        str((event.metrics or {}).get("classification") or self.current_classification).lower() in {"cascade", "panic", "manipulation"}
                        or event.urgency in (Urgency.HIGH, Urgency.CRITICAL)
                    )
                )
                or str((event.metrics or {}).get("classification") or "").lower() == "cascade"
                or float((event.metrics or {}).get("cascade_risk_score") or 0.0) >= 0.5
            )
        )

        is_specialist_event = (
            event.sender in {"undertaker", "vulture"}
            and (
                event.topic in {
                    "cluster_alert",
                    "liquidation_risk",
                    "simulation_report",
                    "loan_rescue_proposal",
                    "rescue_validation",
                    "gas_freeze",
                    "whale_spotted",
                    "liquidation_dump_estimate",
                    "liquidation_analysis",
                }
                or str((event.metrics or {}).get("classification") or "").lower() in {"cascade", "panic", "manipulation"}
                or float((event.metrics or {}).get("estimated_liquidation_dump_usd") or 0.0) > 0
                or int((event.metrics or {}).get("loans_at_risk") or 0) > 0
                or event.urgency in (Urgency.HIGH, Urgency.CRITICAL)
            )
        )

        # Do NOT wake General on routine low-urgency scans during stable conditions
        is_routine_stable_scan = (
            is_specialist_event
            and (event.metrics or {}).get("routine_scan")
            and event.urgency == Urgency.LOW
            and str(self.current_classification).lower() not in {"panic", "manipulation", "cascade"}
        )
        if is_routine_stable_scan:
            logger.debug(f"[general] Suppressing routine low-urgency {event.sender} scan (stable regime)")
            return

        is_direct_or_user_prompt = (
            event.sender == "user"
            or (event.interact.to and self.name in event.interact.to)
            or any(token in (event.message or "").lower() for token in ("general", "boss", "supervisor", "close case", "summary"))
            or self._is_addressed_to_self(event)
        )

        should_wake_general = (
            is_direct_or_user_prompt
            or event.topic in {"case_open", "case_reopen"}
            or event.topic in {"loan_rescue_proposal", "simulation_report", "liquidation_risk", "loan_risk_status", "liquidation_dump_estimate"}
            or (event.urgency == Urgency.CRITICAL and float((event.metrics or {}).get("cascade_risk_score") or 0.0) >= 0.8)
        )

        # Queue specialist events and direct prompts (General wakes up rarely)
        if self.is_relevant(event) and should_wake_general:
            if self._is_redundant_pending_event(event):
                return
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
        active_status = "CASE CLOSED" if self.case_closed else "CASE OPEN"

        snapshot["metrics"].update({
            "trust_scores": {k: round(v, 3) for k, v in self.trust_scores.items()},
            "case_status": active_status,
            "case_closed": self.case_closed,
            "closed_cases_count": len(self._closed_cases),
            "last_summary": self.last_summary,
            "active_thread_id": self.active_thread_id or "",
            "tolerance_pct": self._same_incident_tolerance_pct,
            "closed_cases": self._closed_cases,
        })
        return snapshot

    async def run(self):
        logger.info(
            f"╔══════════════════════════════════════════════════╗\n"
            f"             General Agent Started (Event-Driven)  \n"
            f"    LLM: {'ON' if self.llm_enabled else 'OFF'}\n"
            f"╚══════════════════════════════════════════════════╝"
        )
        while not self.shutdown:
            try:
                await self._tick()
            except Exception:
                logger.exception(f"💥 [general] _tick() crashed — recovering, not exiting run loop")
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