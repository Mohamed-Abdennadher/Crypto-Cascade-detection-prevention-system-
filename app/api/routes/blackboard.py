#!/usr/bin/env python3
"""
blackboard.py — REST Endpoints for CASCADE Blackboard Event Bus.

Provides event inspection, thread hierarchy exploration, message filtering, and bus resets.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query

from app.api.models import EventOut, GenericResponse, ThreadSummaryOut, UserMessageIn
from app.api.stream_manager import stream_manager
from app.src.blackboard import bus

logger = logging.getLogger("routes.blackboard")
router = APIRouter(prefix="/api/blackboard", tags=["Blackboard Event Bus"])


@router.get(
    "/events",
    summary="Get Blackboard Events",
    description="Query chronological events with optional filters by thread, sender, topic, urgency, and seq.",
)
async def get_blackboard_events(
    thread_id: Optional[str] = None,
    sender: Optional[str] = None,
    topic: Optional[str] = None,
    urgency: Optional[str] = None,
    since_seq: Optional[int] = Query(None, description="Return events with seq > since_seq"),
    limit: int = Query(100, ge=1, le=1000),
):
    events = bus.log

    if thread_id:
        events = [e for e in events if e.thread_id == thread_id]
    if sender:
        events = [e for e in events if e.sender.lower() == sender.lower()]
    if topic:
        events = [e for e in events if e.topic.lower() == topic.lower()]
    if urgency:
        events = [e for e in events if e.urgency.value.lower() == urgency.lower()]
    if since_seq is not None:
        events = [e for e in events if e.seq > since_seq]

    sorted_events = sorted(events, key=lambda e: e.seq)
    paginated = sorted_events[-limit:]

    return {
        "total_count": len(events),
        "returned_count": len(paginated),
        "events": [stream_manager.serialize_event(e) for e in paginated],
    }


@router.get(
    "/threads",
    response_model=List[ThreadSummaryOut],
    summary="List Blackboard Threads",
    description="Returns high-level summaries of all active and resolved conversation threads.",
)
async def get_blackboard_threads():
    return stream_manager.get_thread_summaries()


@router.get(
    "/threads/{thread_id}",
    summary="Get Specific Thread Events",
    description="Returns all ordered events for a single conversation thread.",
)
async def get_thread_events(thread_id: str):
    events = bus.get_thread_events(thread_id)
    if not events:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    return {
        "thread_id": thread_id,
        "event_count": len(events),
        "events": [stream_manager.serialize_event(e) for e in events],
    }


@router.post(
    "/inject",
    response_model=GenericResponse,
    summary="Inject Event to Blackboard",
    description="Allows manual publication of an event into the shared blackboard.",
)
async def inject_event(user_msg: UserMessageIn):
    if not user_msg.message or not user_msg.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    event = stream_manager.inject_user_message(user_msg)
    return GenericResponse(
        status="success",
        message="Event injected successfully",
        data=stream_manager.serialize_event(event),
    )


@router.post(
    "/reset",
    response_model=GenericResponse,
    summary="Reset Blackboard Log",
    description="Empties the in-memory blackboard log and resets sequence counters for a fresh crisis run.",
)
async def reset_blackboard():
    bus.log.clear()
    bus._reset_runtime_logs()
    stream_manager.verdicts_history.clear()
    stream_manager._latest_verdict = None

    return GenericResponse(
        status="success",
        message="Blackboard log and verdict history have been reset.",
    )
