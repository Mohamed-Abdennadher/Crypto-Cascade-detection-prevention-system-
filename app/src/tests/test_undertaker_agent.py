#!/usr/bin/env python3
"""
test_undertaker_agent.py — Test suite for Undertaker Agent and Financial Tools.
"""

import math
import pytest
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.blackboard import bus, Blackboard
from app.src.events import Act, Urgency, Interaction
from app.src.tools.processing.undertaker_tools import UndertakerCalculator, mask_wallet_address
from app.src.agents.undertaker import UndertakerAgent


def test_health_factor_zero_guards():
    calc = UndertakerCalculator()

    # 1. Zero debt -> infinity (maximally safe)
    res_zero_debt = calc.calculate_health_factor(collateral_amount=10.0, debt_amount=0.0, liquidation_threshold=0.80, current_price=66000.0)
    assert math.isinf(res_zero_debt["health_factor"])
    assert res_zero_debt["liquidation_price"] == 0.0

    # 2. Zero price -> 0.0 (underwater)
    res_zero_price = calc.calculate_health_factor(collateral_amount=10.0, debt_amount=1000.0, liquidation_threshold=0.80, current_price=0.0)
    assert res_zero_price["health_factor"] == 0.0

    # 3. Zero collateral -> 0.0 (underwater)
    res_zero_collat = calc.calculate_health_factor(collateral_amount=0.0, debt_amount=1000.0, liquidation_threshold=0.80, current_price=66000.0)
    assert res_zero_collat["health_factor"] == 0.0


def test_privacy_wallet_masking():
    retail_wallet = "0x111122223333444455556666777788889999aaaa"
    whale_wallet = "0x9999888877776666555544443333222211110000"

    # Small loan (< $1M) -> masked
    masked = mask_wallet_address(retail_wallet, collateral_usd=100_000.0)
    assert masked == "0x1111...aaaa"

    # Whale loan (>= $1M) -> full address
    unmasked = mask_wallet_address(whale_wallet, collateral_usd=2_500_000.0)
    assert unmasked == whale_wallet


def test_death_queue_ordering():
    calc = UndertakerCalculator()
    res = calc.build_death_queue(current_price=220.0, asset="SOL-USDT", buffer_pct=0.50)
    death_queue = res["queue"] if isinstance(res, dict) and "queue" in res else res

    assert len(death_queue) > 0
    # Verify distance ASC ordering
    distances = [item["distance"] for item in death_queue]
    assert distances == sorted(distances)


def test_asset_scoped_clusters():
    calc = UndertakerCalculator()
    # Filter SOL-USDT clusters
    res = calc.detect_clusters(current_price=220.0, asset="SOL-USDT", radius=2.5, max_hf=1.15)
    clusters = res["clusters"] if isinstance(res, dict) and "clusters" in res else res
    assert isinstance(clusters, list)
    for c in clusters:
        assert c["asset"] in ("SOL-USDT", "SOL", "WSOL")


def test_silent_state_sync():
    agent = UndertakerAgent(llm_enabled=False)
    test_bus = Blackboard()
    test_bus.subscribe(agent.on_publish)

    # Publish routine INFORM price update
    event = test_bus.publish(
        act=Act.INFORM,
        topic="price_update",
        message="Price tick update",
        sender="oracle",
        tick=1,
        urgency=Urgency.LOW,
        metrics={"price": 62500.0, "classification": "panic"},
    )

    # Verify agent state was updated silently
    assert agent.current_price == 62500.0
    assert agent.current_classification == "panic"

    # Verify event was NOT added to _pending (no LLM trigger for routine price updates)
    assert len(agent._pending) == 0


def test_undertaker_blackboard_publish():
    agent = UndertakerAgent(llm_enabled=False)
    agent.tick = 5

    # 1. Step 1: Undertaker publishes ALERT (mints thread)
    alert_resp = agent._tool_publish_to_blackboard(
        act="alert",
        topic="cluster_alert",
        message="Liquidation cluster detected at $60,000",
        urgency="high",
    )
    assert "Successfully published event" in alert_resp

    # Verify event logged in blackboard
    alert_event = bus.log[-1]
    assert alert_event.act == Act.ALERT
    assert alert_event.sender == "undertaker"

    # 2. Step 2: Undertaker asks Oracle a QUESTION as follow-up on same thread
    question_resp = agent._tool_publish_to_blackboard(
        act="question",
        topic="cluster_alert",
        message="If $5M ETH dumps, can current order book depth absorb it?",
        urgency="high",
        thread_id=alert_event.thread_id,
        replies_to=alert_event.id,
        to=["oracle"],
    )
    assert "Successfully published event" in question_resp

    question_event = bus.log[-1]
    assert question_event.act == Act.QUESTION
    assert question_event.thread_id == alert_event.thread_id
    assert question_event.interact.replies_to == alert_event.id
    assert question_event.interact.to == ("oracle",)


if __name__ == "__main__":
    pytest.main(["-v", __file__])
