#!/usr/bin/env python3
"""
stream.py — Server-Sent Events (SSE) Streaming Endpoints for CASCADE.

Provides streaming endpoints for the entire blackboard conversation, per-agent states
and outputs, General verdicts and tips, and a unified multiplexed stream.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncGenerator
from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse

from app.api.stream_manager import stream_manager

logger = logging.getLogger("routes.stream")
router = APIRouter(prefix="/api/stream", tags=["Streaming (SSE)"])


async def sse_event_generator(
    queue: asyncio.Queue,
    event_type: Optional[str] = None,
    keepalive_interval: float = 15.0,
) -> AsyncGenerator[str, None]:
    """Generic async generator formatting queued messages into SSE frames."""
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=keepalive_interval)
                payload = json.dumps(item, default=str)
                if event_type:
                    yield f"event: {event_type}\ndata: {payload}\n\n"
                else:
                    yield f"data: {payload}\n\n"
            except asyncio.TimeoutError:
                # SSE keepalive ping to prevent connection timeout through proxies
                yield ": keepalive ping\n\n"
    except asyncio.CancelledError:
        pass


@router.get(
    "/blackboard",
    summary="Stream Entire Blackboard Conversation",
    description="Streams all blackboard discussion events in real-time as Server-Sent Events (SSE).",
)
async def stream_blackboard(request: Request):
    queue = stream_manager.subscribe_blackboard()

    async def _generator():
        try:
            # Yield initial connect frame
            yield f"data: {json.dumps({'type': 'connected', 'channel': 'blackboard', 'timestamp': str(asyncio.get_event_loop().time())})}\n\n"
            async for frame in sse_event_generator(queue):
                if await request.is_disconnected():
                    break
                yield frame
        finally:
            stream_manager.unsubscribe_blackboard(queue)

    return StreamingResponse(
        _generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/agent/{agent_name}",
    summary="Stream Individual Agent State & Outputs",
    description="Streams real-time state transitions, active/thinking indicators, and emitted messages for a specific agent.",
)
async def stream_agent(agent_name: str, request: Request):
    name = agent_name.lower()
    valid_agents = {"oracle", "undertaker", "vulture", "general"}
    if name not in valid_agents:
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_name}' not recognized. Valid agents are: {sorted(list(valid_agents))}",
        )

    queue = stream_manager.subscribe_agent(name)

    async def _generator():
        try:
            # Yield initial snapshot of agent state
            agent_obj = stream_manager.get_agent(name)
            initial_state = agent_obj.get_state_snapshot() if agent_obj and hasattr(agent_obj, "get_state_snapshot") else {
                "name": name,
                "is_active": stream_manager.is_running,
                "is_thinking": False,
            }
            yield f"data: {json.dumps({'type': 'initial_state', 'agent': name, 'state': initial_state})}\n\n"

            async for frame in sse_event_generator(queue):
                if await request.is_disconnected():
                    break
                yield frame
        finally:
            stream_manager.unsubscribe_agent(name, queue)

    return StreamingResponse(
        _generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/verdicts",
    summary="Stream General's Verdicts & Stabilization Tips",
    description="Streams case closures, final verdicts, protocol health score assessments, and operational tips emitted by the General.",
)
async def stream_verdicts(request: Request):
    queue = stream_manager.subscribe_verdicts()

    async def _generator():
        try:
            # Yield latest verdict snapshot if available
            if stream_manager._latest_verdict:
                yield f"data: {json.dumps({'type': 'initial_verdict', 'verdict': stream_manager._latest_verdict.model_dump()})}\n\n"

            async for frame in sse_event_generator(queue):
                if await request.is_disconnected():
                    break
                yield frame
        finally:
            stream_manager.unsubscribe_verdicts(queue)

    return StreamingResponse(
        _generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/all",
    summary="Unified Multi-Channel Real-time Stream",
    description="Streams all blackboard events, agent states, and verdicts over a single multiplexed SSE connection.",
)
async def stream_all(request: Request):
    queue = stream_manager.subscribe_unified()

    async def _generator():
        try:
            # Yield full initial system snapshot
            initial_snapshot = {
                "type": "init",
                "status": stream_manager.get_status().model_dump(),
                "agent_states": stream_manager.get_all_agent_states_dict(),
                "latest_verdict": stream_manager._latest_verdict.model_dump() if stream_manager._latest_verdict else None,
            }
            yield f"event: init\ndata: {json.dumps(initial_snapshot, default=str)}\n\n"

            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=1.0)
                    yield f"event: message\ndata: {json.dumps(item, default=str)}\n\n"
                except asyncio.TimeoutError:
                    heartbeat = {
                        "type": "heartbeat",
                        "status": stream_manager.get_status().model_dump(),
                        "agent_states": stream_manager.get_all_agent_states_dict(),
                        "latest_verdict": stream_manager._latest_verdict.model_dump() if stream_manager._latest_verdict else None,
                    }
                    yield f"event: heartbeat\ndata: {json.dumps(heartbeat, default=str)}\n\n"
        finally:
            stream_manager.unsubscribe_unified(queue)

    return StreamingResponse(
        _generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
