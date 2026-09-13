#!/usr/bin/env python3
"""Shared helpers for LLM tool calls, thread IDs, and blackboard acts."""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import constants
from app.src.events import Act, Urgency

VERDICT_FLOOR_BREAK_PCT = 3.0
KNOWN_AGENTS: Tuple[str, ...] = ("oracle", "undertaker", "vulture", "general")
_PLACEHOLDER_THREADS = {
    "",
    "latest",
    "none",
    "null",
    "undefined",
    "current",
    "new",
    "auto",
}
_HALLUCINATED_THREAD_TOKENS = ("cascade", "manipulation", "panic", "crisis", "debate")
_ACT_ALIASES = {
    "alert": Act.ALERT,
    "inform": Act.INFORM,
    "propose": Act.PROPOSE,
    "support": Act.SUPPORT,
    "challenge": Act.CHALLENGE,
    "question": Act.QUESTION,
    "ack": Act.ACK,
    "acknowledge": Act.ACK,
    "withdraw": Act.WITHDRAW,
}
_TOPIC_DEFAULT_ACT = {
    "simulation_report": Act.ALERT,
    "liquidation_risk": Act.ALERT,
    "liquidation_simulation": Act.ALERT,
    "pattern_alert": Act.ALERT,
    "cluster_alert": Act.ALERT,
    "regime_shift": Act.INFORM,
    "volume_anomaly": Act.ALERT,
    "gas_freeze": Act.ALERT,
    "whale_spotted": Act.ALERT,
    "case_open": Act.ALERT,
    "case_reopen": Act.ALERT,
    "verdict": Act.INFORM,
    "final_verdict": Act.INFORM,
    "cascade_forecast": Act.INFORM,
    "close_case": Act.INFORM,
    "user_query": Act.PROPOSE,
    "user_response": Act.INFORM,
    "operator_plan": Act.PROPOSE,
}
_PARENT_REQUIRED = {Act.SUPPORT, Act.CHALLENGE, Act.QUESTION, Act.ACK, Act.WITHDRAW}
_DUMP_PRICE_LIKE_MAX = 10_000.0


def canonical_case_thread(asset: Optional[str] = None) -> str:
    symbol = constants.SYMBOL.upper()
    if asset:
        try:
            normalized = str(asset).strip().upper()
            if normalized in {
                constants.SYMBOL.upper(),
                "SOL", "WSOL", "SOL-USDT", "SOLUSDT",
                "BTC", "WBTC", "BTC-USDT", "BTCUSDT",
            }:
                symbol = constants.SYMBOL.upper()
            else:
                symbol = normalized
        except Exception:
            pass
    return f"case:{symbol}"


def normalize_optional_thread_id(thread_id: Optional[str]) -> Optional[str]:
    if thread_id is None:
        return None
    raw = str(thread_id).strip()
    if raw.lower() in _PLACEHOLDER_THREADS:
        return None
    return raw


def resolve_publish_thread_id(
    thread_id: Optional[str] = None,
    fallback: Optional[str] = None,
    asset: Optional[str] = None,
) -> str:
    """Collapse LLM placeholders onto the live case thread; keep real ids intact."""
    canonical = canonical_case_thread(asset)

    def _normalize(value: Optional[str]) -> Optional[str]:
        raw = normalize_optional_thread_id(value)
        if raw is None:
            return None
        lowered = raw.lower()
        if lowered.startswith("case:"):
            return canonical
        if any(tok in lowered for tok in _HALLUCINATED_THREAD_TOKENS) and not lowered.startswith("t-"):
            return canonical
        return raw

    return _normalize(thread_id) or _normalize(fallback) or canonical


def filter_tool_kwargs(fn: Callable[..., Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Drop LLM-invented keys that the Python tool does not accept."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs or {})
    parameters = signature.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return dict(kwargs or {})
    allowed = {
        name
        for name, param in parameters.items()
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    return {key: value for key, value in (kwargs or {}).items() if key in allowed}


def coerce_act(act: Any, topic: Optional[str] = None, replies_to: Optional[str] = None) -> Act:
    if isinstance(act, Act):
        return act
    raw = str(act or "").strip().lower()
    topic_key = str(topic or "").strip().lower()
    resolved = _ACT_ALIASES.get(raw)
    if resolved is None:
        try:
            resolved = Act(raw)
        except ValueError:
            resolved = _TOPIC_DEFAULT_ACT.get(raw) or _TOPIC_DEFAULT_ACT.get(topic_key) or Act.ALERT
    if resolved in _PARENT_REQUIRED and not replies_to:
        return Act.ALERT
    return resolved


def coerce_urgency(urgency: Any, default: Urgency = Urgency.NORMAL) -> Urgency:
    if isinstance(urgency, Urgency):
        return urgency
    raw = str(urgency or "").strip().lower()
    try:
        return Urgency(raw)
    except ValueError:
        return default


def coerce_dump_volume_usd(
    value: Any,
    liquidation_count: Optional[int] = None,
    fallback_usd: Optional[float] = None,
) -> float:
    """Repair dump USD when the model confuses millions with a short decimal (e.g. 14.17)."""
    try:
        volume = float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        volume = 0.0

    fallback: Optional[float] = None
    try:
        if fallback_usd is not None:
            fallback = float(fallback_usd)
    except (TypeError, ValueError):
        fallback = None

    if 0 < volume < _DUMP_PRICE_LIKE_MAX:
        if fallback is not None and fallback >= _DUMP_PRICE_LIKE_MAX:
            return fallback
        return volume * 1_000_000.0
    if volume > 0:
        return volume
    if fallback is not None and fallback > 0:
        return fallback
    return 0.0


def verdict_reopen_trigger_price(price_low_bound: float, threshold_pct: float = VERDICT_FLOOR_BREAK_PCT) -> float:
    low = float(price_low_bound or 0.0)
    pct = float(threshold_pct if threshold_pct is not None else VERDICT_FLOOR_BREAK_PCT)
    return round(low * (1.0 - pct / 100.0), 2)


def price_broke_verdict_floor(
    current_price: float,
    price_low_bound: float,
    threshold_pct: float = VERDICT_FLOOR_BREAK_PCT,
) -> bool:
    current = float(current_price or 0.0)
    trigger = verdict_reopen_trigger_price(price_low_bound, threshold_pct)
    return current > 0 and trigger > 0 and current <= trigger


def parse_operator_targets(message: str = "", target: Optional[str] = None) -> Optional[Tuple[str, ...]]:
    """
    Resolve @mentions and an explicit dropdown target.

    Returns a tuple of agent names, or None when the prompt is an unscoped
    broadcast that should be keyword-routed by each agent.
    """
    found: list[str] = []
    text = message or ""
    for mention in re.findall(r"@([A-Za-z]+)", text):
        name = mention.lower()
        if name == "all":
            return KNOWN_AGENTS
        if name in KNOWN_AGENTS and name not in found:
            found.append(name)

    explicit = (target or "").replace("@", "").strip().lower()
    if explicit == "all":
        return tuple(found) if found else KNOWN_AGENTS
    if explicit in KNOWN_AGENTS and explicit not in found:
        found.append(explicit)

    return tuple(found) if found else None


def message_addresses_agent(message: str, agent_name: str, aliases: Optional[Iterable[str]] = None) -> bool:
    text = (message or "").lower()
    names = [agent_name.lower(), *(str(a).lower() for a in (aliases or ()))]
    for name in names:
        if re.search(rf"(^|[^\w])@{re.escape(name)}\b", text):
            return True
        if re.search(rf"(^|[^\w]){re.escape(name)}\s*[,:]", text):
            return True
    return False
