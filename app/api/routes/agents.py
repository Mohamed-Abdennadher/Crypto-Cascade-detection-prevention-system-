#!/usr/bin/env python3
"""
agents.py — REST Endpoints for CASCADE Specialist Agent States.

Provides inspection of Oracle, Undertaker, Vulture, and General agents,
including thinking flags, domain metrics, active topics, and recent outputs.
"""

from __future__ import annotations

import logging
from typing import List
from fastapi import APIRouter, HTTPException

from app.api.models import AgentStateOut
from app.api.stream_manager import stream_manager
from app.src.blackboard import bus

logger = logging.getLogger("routes.agents")
router = APIRouter(prefix="/api/agents", tags=["Specialist Agents"])


@router.get(
    "",
    response_model=List[AgentStateOut],
    summary="Get All Agents State",
    description="Returns live state snapshots for all agents (active status, thinking state, price, and domain metrics).",
)
@router.get(
    "/",
    response_model=List[AgentStateOut],
    include_in_schema=False,
)
async def get_all_agents():

    return stream_manager.get_all_agent_states()


@router.get(
    "/{agent_name}",
    response_model=AgentStateOut,
    summary="Get Specific Agent State",
    description="Returns detailed parameters, keywords, trigger topics, and live metrics for a specific agent.",
)
async def get_agent_state(agent_name: str):
    name = agent_name.lower()
    agent_obj = stream_manager.get_agent(name)

    if agent_obj and hasattr(agent_obj, "get_state_snapshot"):
        return AgentStateOut(**agent_obj.get_state_snapshot())

    # Fallback if agent is not currently instantiated in active swarm
    valid_agents = {"oracle", "undertaker", "vulture", "general"}
    if name in valid_agents:
        return AgentStateOut(
            name=name,
            is_active=stream_manager.is_running,
            is_thinking=False,
            tick=0,
            current_price=96000.0,
            current_classification="flat",
            pending_events_count=0,
            trigger_topics=[],
            keywords=[],
            metrics={},
        )

    raise HTTPException(
        status_code=404,
        detail=f"Agent '{agent_name}' not found. Valid agents: {sorted(list(valid_agents))}",
    )


@router.get(
    "/{agent_name}/events",
    summary="Get Agent's Emitted Events",
    description="Returns chronological events published by or targeted at this specialist agent.",
)
async def get_agent_events(agent_name: str, limit: int = 50):
    name = agent_name.lower()
    events = [
        stream_manager.serialize_event(e)
        for e in bus.log
        if e.sender.lower() == name or (e.interact.to and name in [t.lower() for t in e.interact.to])
    ]
    return {
        "agent": name,
        "total_events": len(events),
        "events": events[-limit:],
    }
