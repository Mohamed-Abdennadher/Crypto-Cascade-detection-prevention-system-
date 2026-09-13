#!/usr/bin/env python3
"""
verdicts.py — REST Endpoints for CASCADE General Verdicts & Stabilization Tips.

Provides endpoints for querying supervisor case decisions, consensus calculations,
protocol health assessments, and operational rescue plans.
"""

from __future__ import annotations

import logging
from typing import List, Optional
from fastapi import APIRouter

from app.api.models import VerdictOut
from app.api.stream_manager import stream_manager

logger = logging.getLogger("routes.verdicts")
router = APIRouter(prefix="/api/verdicts", tags=["General Verdicts & Case Closures"])


@router.get(
    "",
    response_model=List[VerdictOut],
    summary="Get All Verdicts History",
    description="Returns chronological list of all General verdicts, summaries, health scores, and case closures.",
)
@router.get(
    "/",
    response_model=List[VerdictOut],
    include_in_schema=False,
)
async def get_all_verdicts(limit: int = 50):

    return stream_manager.verdicts_history[-limit:]


@router.get(
    "/latest",
    response_model=Optional[VerdictOut],
    summary="Get Latest Case Verdict & Stabilization Tips",
    description="Returns the most recent supervisor verdict, protocol health score, downside forecast, and actionable stabilization tips.",
)
async def get_latest_verdict():
    return stream_manager._latest_verdict
