#!/usr/bin/env python3
"""
events.py — Typed Event Schema for CASCADE Shared Blackboard.

Defines immutable Event envelope, Act types, Urgency levels, and Interaction metadata.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple, Dict, Any


class Urgency(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


class Act(str, Enum):
    INFORM    = "inform"     # routine broadcast — exempt from thread rules
    ALERT     = "alert"      # starts a thread
    PROPOSE   = "propose"    # starts a thread
    SUPPORT   = "support"    # requires thread_id + replies_to
    CHALLENGE = "challenge"  # requires thread_id + replies_to
    QUESTION  = "question"   # requires thread_id + replies_to
    ACK       = "ack"        # requires thread_id + replies_to
    WITHDRAW  = "withdraw"   # requires thread_id + replies_to


@dataclass(frozen=True)
class Interaction:
    replies_to: Optional[str] = None   # event id this responds to; None = starts new thread
    to: Optional[Tuple[str, ...]] = None  # None = broadcast; tuple of named agent(s) for immutability


@dataclass(frozen=True)
class Event:
    id: str            # blackboard-generated (uuid4)
    thread_id: str     # blackboard-generated / enforced
    seq: int           # blackboard-generated, global monotonic ordering (TRUTH FOR ORDERING)
    tick: int          # caller-supplied simulation tick (informational)
    sender: str        # caller-supplied agent name
    act: Act           # singular act per event
    topic: str         # domain routing for is_relevant cheap subscription check
    urgency: Urgency = Urgency.NORMAL
    interact: Interaction = field(default_factory=Interaction)
    message: str = ""  # LLM-authored prose — what other agents' LLMs read
    metrics: Dict[str, Any] = field(default_factory=dict)  # auto-attached state snapshot
    entity_id: Optional[str] = None  # stable case/entity ID for case continuity across threads
    computed_at_tick: Optional[int] = None  # source tick used to compute the event's core facts
    price_tick: Optional[int] = None  # tick index of the price data used to compute this event
