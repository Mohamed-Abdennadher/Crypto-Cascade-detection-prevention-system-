#!/usr/bin/env python3
"""
websockets.py — Full-Duplex Real-Time WebSocket Endpoints for CASCADE.

Supports bidirectional chat, live blackboard streaming, individual agent streams,
and interactive control commands.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Optional
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.models import UserMessageIn
from app.api.stream_manager import stream_manager

logger = logging.getLogger("routes.websockets")
router = APIRouter(tags=["WebSockets"])


@router.websocket("/ws/chat")
async def websocket_chat_endpoint(websocket: WebSocket):
    """
    Full-duplex real-time chat WebSocket.
    Clients receive all conversation messages and can send user questions/prompts
    which immediately wake specialist agents and stream their responses.
    """
    await websocket.accept()
    queue = stream_manager.subscribe_unified()

    # Send initial snapshot
    init_payload = {
        "type": "init",
        "status": stream_manager.get_status().model_dump(),
        "agent_states": stream_manager.get_all_agent_states_dict(),
        "latest_verdict": stream_manager._latest_verdict.model_dump() if stream_manager._latest_verdict else None,
    }
    await websocket.send_text(json.dumps(init_payload, default=str))

    async def _reader():
        try:
            while True:
                data_text = await websocket.receive_text()
                try:
                    payload = json.loads(data_text)
                except Exception:
                    payload = {"message": data_text}

                msg_type = payload.get("type", "chat")
                if msg_type in ("chat", "user_message", "inject"):
                    user_msg = UserMessageIn(
                        message=payload.get("message", ""),
                        target=payload.get("target"),
                        topic=payload.get("topic", "user_query"),
                        urgency=payload.get("urgency", "high"),
                        thread_id=payload.get("thread_id"),
                    )
                    event = stream_manager.inject_user_message(user_msg)
                    ack = {
                        "type": "ack",
                        "event_id": event.id,
                        "thread_id": event.thread_id,
                        "status": "published_to_blackboard",
                    }
                    await websocket.send_text(json.dumps(ack, default=str))
                elif msg_type == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.debug(f"WS reader error: {e}")

    async def _writer():
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=1.0)
                    await websocket.send_text(json.dumps({"type": "stream", "payload": item}, default=str))
                except asyncio.TimeoutError:
                    heartbeat = {
                        "type": "heartbeat",
                        "status": stream_manager.get_status().model_dump(),
                        "agent_states": stream_manager.get_all_agent_states_dict(),
                        "latest_verdict": stream_manager._latest_verdict.model_dump() if stream_manager._latest_verdict else None,
                    }
                    await websocket.send_text(json.dumps(heartbeat, default=str))
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.debug(f"WS writer error: {e}")

    reader_task = asyncio.create_task(_reader())
    writer_task = asyncio.create_task(_writer())

    done, pending = await asyncio.wait(
        [reader_task, writer_task],
        return_when=asyncio.FIRST_COMPLETED,
    )
    for t in pending:
        t.cancel()

    stream_manager.unsubscribe_unified(queue)


@router.websocket("/ws/blackboard")
async def websocket_blackboard_endpoint(websocket: WebSocket):
    """Streams live blackboard discussion events to WebSocket clients."""
    await websocket.accept()
    queue = stream_manager.subscribe_blackboard()

    try:
        # Initial connect frame
        await websocket.send_text(json.dumps({"type": "connected", "channel": "blackboard"}))
        while True:
            item = await queue.get()
            await websocket.send_text(json.dumps(item, default=str))
    except WebSocketDisconnect:
        pass
    finally:
        stream_manager.unsubscribe_blackboard(queue)


@router.websocket("/ws/agent/{agent_name}")
async def websocket_agent_endpoint(websocket: WebSocket, agent_name: str):
    """Streams specific agent state and individual outputs to WebSocket clients."""
    name = agent_name.lower()
    await websocket.accept()
    queue = stream_manager.subscribe_agent(name)

    try:
        agent_obj = stream_manager.get_agent(name)
        initial_state = agent_obj.get_state_snapshot() if agent_obj and hasattr(agent_obj, "get_state_snapshot") else {
            "name": name,
            "is_active": stream_manager.is_running,
            "is_thinking": False,
        }
        await websocket.send_text(json.dumps({"type": "initial_state", "agent": name, "state": initial_state}))

        while True:
            item = await queue.get()
            await websocket.send_text(json.dumps(item, default=str))
    except WebSocketDisconnect:
        pass
    finally:
        stream_manager.unsubscribe_agent(name, queue)


@router.websocket("/ws/verdicts")
async def websocket_verdicts_endpoint(websocket: WebSocket):
    """Streams General's verdicts, case closures, and stabilization tips."""
    await websocket.accept()
    queue = stream_manager.subscribe_verdicts()

    try:
        if stream_manager._latest_verdict:
            await websocket.send_text(json.dumps({"type": "initial_verdict", "verdict": stream_manager._latest_verdict.model_dump()}))

        while True:
            item = await queue.get()
            await websocket.send_text(json.dumps(item, default=str))
    except WebSocketDisconnect:
        pass
    finally:
        stream_manager.unsubscribe_verdicts(queue)


@router.websocket("/ws/all")
async def websocket_all_endpoint(websocket: WebSocket):
    """Multiplexed WebSocket streaming all events, states, verdicts with command dispatch."""
    await websocket.accept()
    queue = stream_manager.subscribe_unified()

    try:
        init_payload = {
            "type": "init",
            "status": stream_manager.get_status().model_dump(),
            "agent_states": stream_manager.get_all_agent_states_dict(),
            "latest_verdict": stream_manager._latest_verdict.model_dump() if stream_manager._latest_verdict else None,
        }
        await websocket.send_text(json.dumps(init_payload, default=str))

        async def _reader():
            while True:
                text = await websocket.receive_text()
                try:
                    payload = json.loads(text)
                    if payload.get("type") in ("chat", "inject"):
                        user_msg = UserMessageIn(
                            message=payload.get("message", ""),
                            target=payload.get("target"),
                            topic=payload.get("topic", "user_query"),
                            urgency=payload.get("urgency", "high"),
                            thread_id=payload.get("thread_id"),
                        )
                        stream_manager.inject_user_message(user_msg)
                except Exception as e:
                    logger.debug(f"WS all reader error: {e}")

        async def _writer():
            while True:
                item = await queue.get()
                await websocket.send_text(json.dumps(item, default=str))

        r_task = asyncio.create_task(_reader())
        w_task = asyncio.create_task(_writer())

        done, pending = await asyncio.wait([r_task, w_task], return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        stream_manager.unsubscribe_unified(queue)
