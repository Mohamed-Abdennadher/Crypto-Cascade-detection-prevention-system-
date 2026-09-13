#!/usr/bin/env python3
"""
chat.py — Real-Time User Contribution & Chat Endpoints for CASCADE.

Allows the operator to contribute questions, instructions, and hypotheses to the blackboard
and have relevant specialists immediately respond in their domain.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException

from app.api.models import EventOut, GenericResponse, UserMessageIn
from app.api.stream_manager import stream_manager
from app.src.blackboard import bus

logger = logging.getLogger("routes.chat")
router = APIRouter(prefix="/api/chat", tags=["User Contribution & Chat"])


@router.post(
    "",
    response_model=GenericResponse,
    summary="Submit User Prompt to Swarm",
    description=(
        "Publishes an operator prompt onto the Blackboard. "
        "Specialist agents (@oracle, @undertaker, @vulture, @general) will automatically match domain "
        "keywords, wake up instantly (<50ms), and publish their analytical answers back to the conversation."
    ),
)
@router.post(
    "/",
    response_model=GenericResponse,
    include_in_schema=False,
)
async def post_user_message(user_msg: UserMessageIn):

    if not user_msg.message or not user_msg.message.strip():
        raise HTTPException(status_code=400, detail="Message content cannot be empty.")

    event = stream_manager.inject_user_message(user_msg)
    serialized = stream_manager.serialize_event(event)

    return GenericResponse(
        status="success",
        message=f"Prompt published to blackboard on thread {event.thread_id[:8]}",
        data={
            "event": serialized,
            "target": user_msg.target or "@all",
            "thread_id": event.thread_id,
            "seq": event.seq,
        },
    )


@router.get(
    "/history",
    summary="Get User Chat History",
    description="Retrieves all user-submitted prompts and direct specialist responses from the blackboard.",
)
async def get_chat_history(limit: int = 50):
    user_events = [e for e in bus.log if e.sender == "user"]
    user_thread_ids = {e.thread_id for e in user_events}

    # Gather conversation around user threads
    chat_events = [
        stream_manager.serialize_event(e)
        for e in bus.log
        if e.thread_id in user_thread_ids or e.sender == "user" or (e.interact.to and "user" in e.interact.to)
    ]

    return {
        "total_chat_events": len(chat_events),
        "events": chat_events[-limit:],
    }
