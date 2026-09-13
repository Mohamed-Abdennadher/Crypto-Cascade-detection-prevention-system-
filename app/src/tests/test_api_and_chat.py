#!/usr/bin/env python3
"""
test_api_and_chat.py — Comprehensive Test Suite for CASCADE Streaming API & Full-Duplex Chat.
"""

import sys
import asyncio
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.api.main import app
from app.api.stream_manager import stream_manager
from app.api.models import UserMessageIn
from app.src.blackboard import bus, Blackboard
from app.src.events import Act, Event, Interaction, Urgency
from app.src.agents.oracle import OracleAgent
from app.src.agents.undertaker import UndertakerAgent
from app.src.agents.vulture import VultureAgent
from app.src.agents.general import GeneralAgent


client = TestClient(app)


def test_health_check_endpoint():
    """Verify GET /api/health responds with healthy status."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "swarm_running" in data


def test_get_agents_endpoint():
    """Verify GET /api/agents returns 4 specialist agents with snapshots."""
    response = client.get("/api/agents")
    assert response.status_code == 200
    agents = response.json()
    assert isinstance(agents, list)
    agent_names = {a["name"] for a in agents}
    assert {"oracle", "undertaker", "vulture", "general"}.issubset(agent_names)

    # Test single agent lookup
    oracle_res = client.get("/api/agents/oracle")
    assert oracle_res.status_code == 200
    oracle_data = oracle_res.json()
    assert oracle_data["name"] == "oracle"
    assert "current_price" in oracle_data


def test_post_user_chat_and_blackboard_injection():
    """Verify user can submit prompt via POST /api/chat and inject onto the bus."""
    payload = {
        "message": "What is the closest liquidation wall?",
        "target": "undertaker",
        "topic": "user_query",
        "urgency": "high",
    }
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "success"
    assert "event" in res_data["data"]

    injected_event = res_data["data"]["event"]
    assert injected_event["sender"] == "user"
    assert injected_event["message"] == payload["message"]
    assert injected_event["interact"]["to"] == ["undertaker"]

    # Verify event appears in GET /api/blackboard/events
    events_res = client.get("/api/blackboard/events?sender=user")
    assert events_res.status_code == 200
    events_data = events_res.json()
    assert events_data["total_count"] >= 1
    assert any(e["id"] == injected_event["id"] for e in events_data["events"])


def test_general_verdict_extraction_and_tips():
    """Verify General's case closures and supervisory events generate structured verdicts with tips."""
    # Publish a supervisor close_case event
    event = bus.publish(
        act=Act.INFORM,
        topic="close_case",
        message="The cascade crisis is fully resolved. Seized collateral was absorbed without price slippage.",
        sender="general",
        tick=10,
        urgency=Urgency.NORMAL,
        metrics={
            "status": "case_closed",
            "price": 96200.0,
            "threshold_pct": 3.0,
            "trust_scores": {"oracle": 1.0, "undertaker": 0.95, "vulture": 0.92, "general": 1.0},
        },
    )

    # Query latest verdict endpoint
    response = client.get("/api/verdicts/latest")
    assert response.status_code == 200
    verdict = response.json()
    assert verdict is not None
    assert verdict["status"] == "CASE RESOLVED & CLOSED"
    assert "resolved for this incident" in " ".join(verdict["tips"]).lower()
    assert verdict["resolved_price"] == 96200.0


def test_agent_relevance_matching_for_user_prompts():
    """Verify agents wake on user prompts directed to them or containing domain keywords."""
    oracle = OracleAgent(llm_enabled=False)
    undertaker = UndertakerAgent(llm_enabled=False)
    vulture = VultureAgent(llm_enabled=False)
    general = GeneralAgent(llm_enabled=False)

    # 1. Targeted @oracle
    oracle_evt = Event(
        id="evt-1",
        thread_id="t-1",
        seq=1,
        tick=1,
        sender="user",
        act=Act.QUESTION,
        topic="user_query",
        urgency=Urgency.HIGH,
        interact=Interaction(to=("oracle",)),
        message="Calculate current velocity and volume ratio",
    )
    assert oracle.is_relevant(oracle_evt) is True
    assert undertaker.is_relevant(oracle_evt) is False

    # 2. Keyword liquidation -> Undertaker
    liq_evt = Event(
        id="evt-2",
        thread_id="t-2",
        seq=2,
        tick=1,
        sender="user",
        act=Act.QUESTION,
        topic="user_query",
        urgency=Urgency.HIGH,
        interact=Interaction(to=None),
        message="Are there any whale liquidation clusters nearby?",
    )
    assert undertaker.is_relevant(liq_evt) is True

    # 3. Keyword bot dump -> Vulture
    vulture_evt = Event(
        id="evt-3",
        thread_id="t-3",
        seq=3,
        tick=1,
        sender="user",
        act=Act.QUESTION,
        topic="user_query",
        urgency=Urgency.HIGH,
        interact=Interaction(to=None),
        message="Simulate 200 bots cascade risk score and immediate dump speed",
    )
    assert vulture.is_relevant(vulture_evt) is True

    # 4. Keyword consensus & supervisor -> General
    general_evt = Event(
        id="evt-4",
        thread_id="t-4",
        seq=4,
        tick=1,
        sender="user",
        act=Act.QUESTION,
        topic="user_query",
        urgency=Urgency.HIGH,
        interact=Interaction(to=None),
        message="General, please provide final verdict and close case",
    )
    assert general.is_relevant(general_evt) is True

    # 5. Multi-tagging @oracle @undertaker
    multi_evt = Event(
        id="evt-5",
        thread_id="t-5",
        seq=5,
        tick=1,
        sender="user",
        act=Act.QUESTION,
        topic="user_query",
        urgency=Urgency.HIGH,
        interact=Interaction(to=("oracle", "undertaker")),
        message="Compare price velocity against loan liquidation walls",
    )
    assert oracle.is_relevant(multi_evt) is True
    assert undertaker.is_relevant(multi_evt) is True
    assert vulture.is_relevant(multi_evt) is False
    assert general.is_relevant(multi_evt) is False

    # 6. Tagging @all
    all_evt = Event(
        id="evt-6",
        thread_id="t-6",
        seq=6,
        tick=1,
        sender="user",
        act=Act.QUESTION,
        topic="user_query",
        urgency=Urgency.HIGH,
        interact=Interaction(to=("all",)),
        message="System status check across all specialists",
    )
    assert oracle.is_relevant(all_evt) is True
    assert undertaker.is_relevant(all_evt) is True
    assert vulture.is_relevant(all_evt) is True
    assert general.is_relevant(all_evt) is True


def test_blackboard_thread_summaries():
    """Verify GET /api/blackboard/threads returns ordered thread summaries."""
    response = client.get("/api/blackboard/threads")
    assert response.status_code == 200
    threads = response.json()
    assert isinstance(threads, list)
    if threads:
        first = threads[0]
        assert "thread_id" in first
        assert "event_count" in first
        assert "participants" in first


def test_blackboard_reset_endpoint():
    """Verify POST /api/blackboard/reset clears log."""
    res = client.post("/api/blackboard/reset")
    assert res.status_code == 200
    assert res.json()["status"] == "success"
    assert len(bus.log) == 0


if __name__ == "__main__":
    pytest.main(["-v", __file__])
