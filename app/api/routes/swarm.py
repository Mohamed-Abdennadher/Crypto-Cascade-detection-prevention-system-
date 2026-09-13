#!/usr/bin/env python3
"""
swarm.py — REST Endpoints for CASCADE Swarm Lifecycle Control.

Provides starting, stopping, and monitoring the multi-agent background orchestrator.
"""

from __future__ import annotations

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException

from app.api.models import GenericResponse, SwarmConfigIn, SwarmStatusOut
from app.api.stream_manager import stream_manager

logger = logging.getLogger("routes.swarm")
router = APIRouter(prefix="/api/swarm", tags=["Swarm Lifecycle Control"])


@router.post(
    "/start",
    response_model=GenericResponse,
    summary="Start Swarm Multi-Agent Orchestrator",
    description="Initializes and starts Oracle, Undertaker, Vulture, and General agents in background tasks.",
)
async def start_swarm(config: Optional[SwarmConfigIn] = None):
    success = await stream_manager.start_swarm(config)
    if not success:
        raise HTTPException(status_code=400, detail="Swarm is already running.")

    return GenericResponse(
        status="success",
        message="Swarm multi-agent orchestrator started successfully.",
        data=stream_manager.get_status().model_dump(),
    )


@router.post(
    "/stop",
    response_model=GenericResponse,
    summary="Stop Swarm Multi-Agent Orchestrator",
    description="Gracefully halts all running agents.",
)
async def stop_swarm():
    success = await stream_manager.stop_swarm()
    if not success:
        return GenericResponse(status="info", message="Swarm was not running.")

    return GenericResponse(
        status="success",
        message="Swarm multi-agent orchestrator stopped cleanly.",
    )


@router.get(
    "/status",
    response_model=SwarmStatusOut,
    summary="Get Swarm Running Status",
    description="Returns uptime, active agents count, price level, and case status.",
)
async def get_swarm_status():
    return stream_manager.get_status()
