#!/usr/bin/env python3
"""
models.py — Pydantic Schemas for CASCADE Swarm API.

Provides typed validation models for blackboard events, agent state snapshots,
verdicts, thread summaries, user chat messages, and swarm configurations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class InteractionOut(BaseModel):
    replies_to: Optional[str] = None
    to: Optional[List[str]] = None


class EventOut(BaseModel):
    id: str
    thread_id: str
    seq: int
    tick: int
    sender: str
    act: str
    topic: str
    urgency: str
    message: str = ""
    metrics: Dict[str, Any] = Field(default_factory=dict)
    interact: InteractionOut = Field(default_factory=InteractionOut)
    entity_id: Optional[str] = None
    computed_at_tick: Optional[int] = None
    timestamp: Optional[str] = None


class AgentStateOut(BaseModel):
    name: str
    is_active: bool = True
    is_thinking: bool = False
    tick: int = 0
    current_price: float = 96000.0
    current_classification: str = "flat"
    pending_events_count: int = 0
    trigger_topics: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)


class VerdictOut(BaseModel):
    id: str
    thread_id: str
    verdict_type: str = "verdict"  # close_case | final_summary | health_score | cascade_forecast
    status: str = "OPEN CRISIS"    # OPEN CRISIS | CASE RESOLVED & CLOSED | STABLE / MONITORING
    summary: str = ""
    tips: List[str] = Field(default_factory=list)
    health_score: Optional[float] = None
    health_status: Optional[str] = None
    expected_price_drop_pct: Optional[float] = None
    expected_price_after_drop: Optional[float] = None
    will_cascade: Optional[bool] = None
    rescue_plan: Optional[Dict[str, Any]] = None
    trust_scores: Dict[str, float] = Field(default_factory=dict)
    resolved_price: Optional[float] = None
    price_low_bound: Optional[float] = None
    reopen_trigger_price: Optional[float] = None
    tick: int = 0
    seq: int = 0
    timestamp: Optional[str] = None


class ThreadSummaryOut(BaseModel):
    thread_id: str
    event_count: int = 0
    start_seq: int = 0
    latest_seq: int = 0
    start_tick: int = 0
    latest_tick: int = 0
    participants: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    acts: List[str] = Field(default_factory=list)
    is_closed: bool = False
    latest_event: Optional[Dict[str, Any]] = None


class UserMessageIn(BaseModel):
    message: str = Field(..., description="Message text or instruction to the swarm")
    target: Optional[str] = Field(None, description="Optional target agent: 'oracle', 'undertaker', 'vulture', 'general', or '@all'")
    topic: Optional[str] = Field("user_query", description="Event topic")
    urgency: Optional[str] = Field("high", description="Urgency: 'low', 'normal', 'high', 'critical'")
    thread_id: Optional[str] = Field(None, description="Optional blackboard thread ID to continue an ongoing case")


class SwarmConfigIn(BaseModel):
    oracle_mode: str = Field("mock", description="'mock' or 'live'")
    oracle_interval: int = Field(3, description="Oracle tick interval in seconds")
    undertaker_interval: int = Field(5, description="Undertaker tick interval in seconds")
    vulture_interval: int = Field(5, description="Vulture tick interval in seconds")
    general_interval: int = Field(5, description="General tick interval in seconds")
    oracle_llm: bool = Field(True, description="Enable LLM for Oracle")
    undertaker_llm: bool = Field(True, description="Enable LLM for Undertaker")
    vulture_llm: bool = Field(True, description="Enable LLM for Vulture")
    general_llm: bool = Field(True, description="Enable LLM for General")


class SwarmStatusOut(BaseModel):
    is_running: bool
    uptime_seconds: float
    active_agents: List[str]
    total_events_count: int
    current_price: float
    current_classification: str
    case_status: str
    latest_verdict: Optional[VerdictOut] = None
    trust_scores: Dict[str, float] = Field(default_factory=dict)


class GenericResponse(BaseModel):
    status: str
    message: str
    data: Optional[Any] = None
