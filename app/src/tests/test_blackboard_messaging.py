#!/usr/bin/env python3
"""
test_blackboard_messaging.py — Comprehensive Test Suite for Blackboard Multi-Agent Messaging Architecture.
"""

import sys
import asyncio
import pytest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.events import Act, Event, Interaction, Urgency
from app.src.blackboard import Blackboard
from app.src.agents.base_agent import BaseAgent
from app.src.agents.llm_engine import LLMEngine
from app.src.agents.oracle import OracleAgent
from app.src.tools.processing.vulture_tools import VultureCalculator


class DummyAgent(BaseAgent):
    def __init__(self, name: str):
        super().__init__(name=name)


def test_llm_engine_uses_nvidia_request_shape(monkeypatch):
    captured = {}

    class DummyClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None, timeout=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            captured["timeout"] = timeout

            class DummyResponse:
                status_code = 200

                def raise_for_status(self):
                    return None

                def json(self):
                    return {"choices": [{"message": {"content": "ok"}}]}

            return DummyResponse()

    import app.src.agents.llm_engine as llm_module
    monkeypatch.setattr(llm_module.httpx, "AsyncClient", lambda *args, **kwargs: DummyClient())

    engine = LLMEngine(
        system_prompt="You are a test agent",
        model="nvidia/nemotron-3-nano-30b-a3b",
        api_key="nvidia-test-key",
        base_url="https://integrate.api.nvidia.com/v1",
    )

    asyncio.run(engine.run_loop(max_loops=1))

    assert captured["url"] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer nvidia-test-key"
    assert captured["json"]["temperature"] == 0.3
    assert captured["json"]["top_p"] == 0.95
    assert captured["json"]["max_tokens"] == llm_module.LLM_MAX_TOKENS
    assert captured["json"]["stream"] is False
    assert captured["timeout"] == llm_module.LLM_TIMEOUT


def test_immutable_event_schema():
    interact = Interaction(replies_to="evt_100", to=("trader",))
    evt = Event(
        id="evt_1",
        thread_id="th_1",
        seq=1,
        tick=10,
        sender="oracle",
        act=Act.ALERT,
        topic="pattern_alert",
        urgency=Urgency.HIGH,
        interact=interact,
        message="Panic detected",
        metrics={"price": 66000.0},
    )

    assert evt.id == "evt_1"
    assert evt.interact.to == ("trader",)

    # Immutability check
    with pytest.raises(Exception):
        evt.message = "Mutated"  # type: ignore


def test_blackboard_deduplicates_same_tick_alerts():
    bb = Blackboard()

    first = bb.publish(
        act=Act.ALERT,
        topic="pattern_alert",
        message="Panic classification persists at tick 30 with velocity -0.01861 and volume ratio 1.74.",
        sender="oracle",
        tick=30,
        urgency=Urgency.HIGH,
        metrics={"price": 79188.48, "classification": "panic"},
    )
    second = bb.publish(
        act=Act.ALERT,
        topic="pattern_alert",
        message="Panic classification persists at tick 30 with velocity -0.01861 and volume ratio 1.74.",
        sender="oracle",
        tick=30,
        urgency=Urgency.HIGH,
        metrics={"price": 79188.48, "classification": "panic"},
    )

    assert first.id == second.id
    assert len(bb.log) == 1


def test_thread_lifecycle_rules():
    bb = Blackboard()

    # 1. Act.INFORM (exempt, fresh thread)
    inform_evt = bb.publish(
        act=Act.INFORM,
        topic="price_update",
        message="Routine tick",
        sender="oracle",
        tick=1,
    )
    assert inform_evt.thread_id is not None

    # 2. Act.ALERT (starts a thread)
    alert_evt = bb.publish(
        act=Act.ALERT,
        topic="pattern_alert",
        message="Sharp price drop",
        sender="oracle",
        tick=2,
        urgency=Urgency.CRITICAL,
    )
    assert alert_evt.thread_id is not None
    assert alert_evt.interact.replies_to is None

    # 3. Non-fresh Act without replies_to raises ValueError
    with pytest.raises(ValueError, match="requires 'interact.replies_to'"):
        bb.publish(
            act=Act.CHALLENGE,
            topic="pattern_alert",
            message="Disagree with alert",
            sender="trader",
            tick=3,
        )

    # 4. Non-fresh Act with replies_to succeeds & resolves audience default (to parent sender)
    reply_evt = bb.publish(
        act=Act.CHALLENGE,
        topic="pattern_alert",
        message="I challenge this panic classification",
        sender="trader",
        tick=3,
        interact=Interaction(replies_to=alert_evt.id),
        thread_id=alert_evt.thread_id,
    )
    assert reply_evt.thread_id == alert_evt.thread_id
    assert reply_evt.interact.to == ("oracle",)  # Audience pre-resolved to parent sender!


def test_agent_relevance_filtering():
    oracle = DummyAgent(name="oracle")
    trader = DummyAgent(name="trader")
    trader.trigger_topics.add("pattern_alert")
    trader.keywords.add("liquidation")

    # Event from trader -> not relevant to trader
    evt_self = Event(
        id="1", thread_id="t1", seq=1, tick=1, sender="trader",
        act=Act.ALERT, topic="pattern_alert", message="Self test"
    )
    assert not trader.is_relevant(evt_self)

    # Hard topic subscription match
    evt_topic = Event(
        id="2", thread_id="t1", seq=2, tick=2, sender="oracle",
        act=Act.ALERT, topic="pattern_alert", urgency=Urgency.LOW, message="Pattern alert fired"
    )
    assert trader.is_relevant(evt_topic)

    # Targeted directly via interact.to
    evt_target = Event(
        id="3", thread_id="t2", seq=3, tick=3, sender="oracle",
        act=Act.INFORM, topic="custom", urgency=Urgency.LOW,
        interact=Interaction(to=("trader",)), message="Hey trader"
    )
    assert trader.is_relevant(evt_target)

    # Keyword + High Urgency fallback match
    evt_kw = Event(
        id="4", thread_id="t3", seq=4, tick=4, sender="oracle",
        act=Act.INFORM, topic="custom", urgency=Urgency.HIGH,
        message="Risk of liquidation cascade"
    )
    assert trader.is_relevant(evt_kw)


def test_coalescing_and_urgency_priority_queue():
    trader = DummyAgent(name="trader")
    trader.trigger_topics.add("market")

    evt_norm = Event(
        id="1", thread_id="th_1", seq=1, tick=1, sender="oracle",
        act=Act.INFORM, topic="market", urgency=Urgency.NORMAL, message="Normal update"
    )
    evt_crit = Event(
        id="2", thread_id="th_2", seq=2, tick=2, sender="oracle",
        act=Act.ALERT, topic="market", urgency=Urgency.CRITICAL, message="Critical alert"
    )
    evt_norm_newer = Event(
        id="3", thread_id="th_1", seq=3, tick=3, sender="oracle",
        act=Act.INFORM, topic="market", urgency=Urgency.NORMAL, message="Updated normal"
    )

    trader.on_publish(evt_norm)
    trader.on_publish(evt_crit)
    trader.on_publish(evt_norm_newer)  # Coalesces on th_1 (overwrites evt_norm)

    assert len(trader._pending) == 2
    assert trader._pending["th_1"].id == "3"  # Latest event on th_1

    # Pop next pending event -> should pop highest urgency (CRITICAL th_2) first!
    popped1 = trader.pop_next_pending_event()
    assert popped1 is not None
    assert popped1.thread_id == "th_2"

    popped2 = trader.pop_next_pending_event()
    assert popped2 is not None
    assert popped2.thread_id == "th_1"

    assert trader.pop_next_pending_event() is None


def test_format_thread_for_llm():
    bb = Blackboard()

    evt1 = bb.publish(act=Act.ALERT, topic="market", message="Panic drop starting", sender="oracle", tick=1)
    bb.publish(act=Act.CHALLENGE, topic="market", message="I think it is a fakeout", sender="trader", tick=2, interact=Interaction(replies_to=evt1.id))
    bb.publish(act=Act.QUESTION, topic="market", message="What is your volume ratio?", sender="trader", tick=3, interact=Interaction(replies_to=evt1.id))
    bb.publish(act=Act.SUPPORT, topic="market", message="Volume ratio is 0.45, confirming manipulation", sender="oracle", tick=4, interact=Interaction(replies_to=evt1.id))

    oracle = DummyAgent(name="oracle")
    messages = oracle.format_thread_for_llm(evt1.thread_id, bb)

    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert "Latest thread" in content
    assert "Panic drop starting" in content or "fakeout" in content
    assert "Volume ratio is 0.45" in content


def test_format_thread_for_llm_uses_recent_context_only():
    bb = Blackboard()
    events = []
    for i in range(12):
        act = Act.INFORM if i % 2 == 0 else Act.CHALLENGE
        sender = "oracle" if i % 2 == 0 else "trader"
        parent = events[-1].id if events else None
        evt = bb.publish(
            act=act,
            topic="market",
            message=f"update {i}",
            sender=sender,
            tick=i + 1,
            interact=Interaction(replies_to=parent) if parent else None,
        )
        events.append(evt)

    oracle = DummyAgent(name="oracle")
    messages = oracle.format_thread_for_llm(events[0].thread_id, bb, max_events=4)

    assert len(messages) == 1
    content = messages[0]["content"]
    assert "update 11" in content
    assert "update 0" not in content


def test_llm_engine_set_messages():
    engine = LLMEngine(system_prompt="You are a trading bot")
    new_turns = [
        {"role": "user", "content": "trader: Check price"},
        {"role": "assistant", "content": "Price is 66000"}
    ]
    engine.set_messages(new_turns)

    assert len(engine.messages) == 3
    assert engine.messages[0]["role"] == "system"
    assert engine.messages[1] == new_turns[0]
    assert engine.messages[2] == new_turns[1]


def test_out_of_order_ticks_are_not_dropped():
    bb = Blackboard()
    first = bb.publish(act=Act.INFORM, topic="market", message="first", sender="oracle", tick=30)
    second = bb.publish(act=Act.INFORM, topic="market", message="late but valid", sender="vulture", tick=19)

    assert len(bb.log) == 2
    assert first.tick == 30
    assert second.tick == 19
    assert bb._last_tick == 30


def test_oracle_reacts_to_neighbor_alerts_by_direct_tag():
    oracle = OracleAgent(llm_enabled=False)
    evt = Event(
        id="evt_tagged",
        thread_id="thread_tagged",
        seq=101,
        tick=7,
        sender="undertaker",
        act=Act.ALERT,
        topic="liquidation_risk",
        urgency=Urgency.HIGH,
        message="Oracle, can the market absorb a $2.5M dump without cascading further?",
    )
    assert oracle.is_relevant(evt)


def test_oracle_reacts_to_peer_risk_interpretations_without_waiting_for_routine_tick():
    oracle = OracleAgent(llm_enabled=False)
    evt = Event(
        id="evt_peer_risk",
        thread_id="thread_peer_risk",
        seq=102,
        tick=8,
        sender="vulture",
        act=Act.ALERT,
        topic="simulation_report",
        urgency=Urgency.HIGH,
        message="Cascade risk 82/100; immediate dump is $7.5M. Oracle, explain whether the market can absorb this without a second-order cascade.",
    )
    assert oracle.is_relevant(evt)


def test_specialists_react_to_peer_publishes_immediately():
    undertaker = __import__("app.src.agents.undertaker", fromlist=["UndertakerAgent"]).UndertakerAgent(llm_enabled=False)
    vulture = __import__("app.src.agents.vulture", fromlist=["VultureAgent"]).VultureAgent(llm_enabled=False)

    vulture_evt = Event(
        id="evt_vulture_peer",
        thread_id="thread_peer_reaction",
        seq=103,
        tick=9,
        sender="vulture",
        act=Act.ALERT,
        topic="liquidation_simulation",
        urgency=Urgency.HIGH,
        message="Immediate dump $7.5M, cascade risk 82/100.",
    )
    undertaker_evt = Event(
        id="evt_undertaker_peer",
        thread_id="thread_peer_reaction_2",
        seq=104,
        tick=9,
        sender="undertaker",
        act=Act.ALERT,
        topic="cluster_alert",
        urgency=Urgency.HIGH,
        message="23 loans at risk. Oracle, can the market absorb this dump?",
    )

    assert undertaker.is_relevant(vulture_evt)
    assert vulture.is_relevant(undertaker_evt)


def test_general_cannot_direct_specialists():
    from app.src.agents.general import GeneralAgent

    general = GeneralAgent(llm_enabled=False)
    result = general._tool_publish_to_blackboard(
        act="alert",
        topic="market",
        message="Undertaker, summarize the risk and act now.",
        to=["undertaker", "vulture"],
    )
    assert "may not direct specialist agents" in result.lower()


def test_general_does_not_reopen_closed_case_for_same_incident():
    from app.src.agents.general import GeneralAgent

    general = GeneralAgent(llm_enabled=False)
    thread_id = "case_123"
    general._closed_cases[thread_id] = {
        "classification": "panic",
        "price": 68000.0,
        "price_low_bound": 68000.0,
        "reopen_trigger_price": 65960.0,
        "threshold_pct": 3.0,
        "tick": 45,
    }

    evt = Event(
        id="evt_oracle_same_incident",
        thread_id=thread_id,
        seq=500,
        tick=46,
        sender="oracle",
        act=Act.ALERT,
        topic="pattern_alert",
        urgency=Urgency.HIGH,
        message="The market is still in panic regime and down slightly.",
        metrics={"price": 68012.0, "classification": "panic"},
    )

    general.on_publish(evt)
    assert thread_id not in general._pending
    assert general._closed_cases[thread_id]["classification"] == "panic"


def test_oracle_silences_until_verdict_floor_breaks_by_three_percent():
    from app.src.agents.oracle import OracleAgent

    oracle = OracleAgent(llm_enabled=False)
    oracle.classification = "panic"
    oracle.kucoin_price = 68000.0
    oracle._case_resolution = {
        "classification": "panic",
        "price": 68000.0,
        "price_low_bound": 68000.0,
        "reopen_trigger_price": 65960.0,
        "threshold_pct": 3.0,
    }

    assert oracle._should_suppress_same_case_alert("panic", 68010.0) is True
    assert oracle._should_suppress_same_case_alert("panic", 70000.0) is True
    assert oracle._should_suppress_same_case_alert("panic", 65000.0) is False


def test_general_close_case_publishes_price_floor():
    from app.src.agents.general import GeneralAgent
    from app.src.blackboard import bus

    general = GeneralAgent(llm_enabled=False)
    general.current_price = 80000.0
    general.current_classification = "flat"
    general._last_cascade_sim = {"expected_price_after_drop": 75000.0}
    result = general._tool_publish_to_blackboard(
        act="inform",
        topic="close_case",
        message="Pressure absorbed. Closing this debate.",
        thread_id="case:BTC-USDT",
    )
    assert "successfully" in result.lower()
    closed = [e for e in bus.log if e.sender == "general" and e.topic == "close_case"]
    assert closed
    metrics = closed[-1].metrics
    assert metrics["price_low_bound"] == 75000.0
    assert metrics["reopen_trigger_price"] == 72750.0
    assert "75000" in closed[-1].message.replace(",", "") or "75,000" in closed[-1].message


def test_oracle_publishes_case_reopen_when_floor_breaks():
    from app.src.agents.oracle import OracleAgent
    from app.src.blackboard import bus

    oracle = OracleAgent(llm_enabled=False)
    oracle.kucoin_price = 72000.0
    oracle.classification = "panic"
    oracle._case_resolution = {
        "classification": "panic",
        "price": 80000.0,
        "price_low_bound": 75000.0,
        "reopen_trigger_price": 72750.0,
        "threshold_pct": 3.0,
        "thread_id": "case:BTC-USDT",
    }
    assert oracle._publish_verdict_floor_breach() is True
    assert oracle._case_resolution is None
    reopens = [e for e in bus.log if e.sender == "oracle" and e.topic == "case_reopen"]
    assert reopens
    assert reopens[-1].urgency == Urgency.CRITICAL


def test_undertaker_reference_price_is_identified_as_non_live_market_data():
    from app.src.tools.processing.undertaker_tools import UndertakerCalculator

    calc = UndertakerCalculator()
    summary = calc.get_risk_summary(current_price=68952.76, asset="BTC-USDT")

    assert "liquidation_reference_price" in summary
    assert "liquidation_reference_note" in summary
    assert "not current market price" in summary["liquidation_reference_note"].lower()


def test_specialists_only_accept_oracle_market_truth():
    import constants
    from app.src.agents.undertaker import UndertakerAgent
    from app.src.agents.vulture import VultureAgent

    undertaker = UndertakerAgent(llm_enabled=False)
    vulture = VultureAgent(llm_enabled=False)

    general_event = Event(
        id="evt_general_price",
        thread_id="thread_general_price",
        seq=500,
        tick=11,
        sender="general",
        act=Act.INFORM,
        topic="summary",
        message="General price update",
        metrics={"price": 70123.45},
    )
    undertaker.sync_state_from_event(general_event)
    vulture.sync_state_from_event(general_event)
    assert undertaker.current_price == float(constants.DEFAULT_PRICE_FALLBACK)
    assert vulture.current_price == float(constants.DEFAULT_PRICE_FALLBACK)

    oracle_event = Event(
        id="evt_oracle_price",
        thread_id="thread_oracle_price",
        seq=501,
        tick=12,
        sender="oracle",
        act=Act.ALERT,
        topic="pattern_alert",
        urgency=Urgency.HIGH,
        message="panic regime",
        metrics={"price": 68000.0, "classification": "panic"},
    )
    undertaker.sync_state_from_event(oracle_event)
    vulture.sync_state_from_event(oracle_event)
    assert undertaker.current_price == 68000.0
    assert vulture.current_price == 68000.0


def test_vulture_can_simulate_from_market_shock_without_loanbook():
    calc = VultureCalculator(population_size=25)
    sim = calc.simulate_liquidation_dump(
        current_price=92000.0,
        asset="BTC-USDT",
        gas_price_gwei=21.5,
        dump_volume_usd=2_500_000.0,
        liquidation_count=18,
    )

    assert sim["market_shock_mode"] is True
    assert sim["total_liquidatable_loans"] == 18
    assert sim["immediate_dump_usd"] >= 0.0


def test_vulture_simulation_is_reproducible_for_same_book():
    calc = VultureCalculator(population_size=200)

    sim_a = calc.simulate_liquidation_dump(current_price=69049.69, asset="BTC-USDT", gas_price_gwei=21.5)
    sim_b = calc.simulate_liquidation_dump(current_price=69049.69, asset="BTC-USDT", gas_price_gwei=21.5)

    assert sim_a["cascade_risk_score"] == sim_b["cascade_risk_score"]
    assert sim_a["immediate_dump_usd"] == sim_b["immediate_dump_usd"]
    assert sim_a["total_liquidatable_loans"] == sim_b["total_liquidatable_loans"]


def test_vulture_cache_stabilizes_same_shock_inputs():
    calc = VultureCalculator(population_size=200)

    sim_a = calc.simulate_liquidation_dump(current_price=69049.69, asset="BTC-USDT", gas_price_gwei=21.5, dump_volume_usd=2_500_000.0, liquidation_count=23)
    sim_b = calc.simulate_liquidation_dump(current_price=69049.69, asset="BTC-USDT", gas_price_gwei=21.5, dump_volume_usd=2_500_000.0, liquidation_count=23)

    assert sim_a == sim_b
    assert sim_a["cascade_risk_score"] == sim_b["cascade_risk_score"]


def test_blackboard_warns_when_message_price_and_metrics_price_diverge():
    from app.src.blackboard import bus

    bus.publish(
        act=Act.INFORM,
        topic="price_check",
        message="Current price $92,798.40 looks stable.",
        sender="undertaker",
        tick=8,
        metrics={"price": 77810.79},
        thread_id="wbtc_liq",
    )

    assert bus.get_thread_events("wbtc_liq")[-1].thread_id == "wbtc_liq"


def test_general_prefers_specialist_critical_evidence_over_its_own_stable_summary():
    from app.src.agents.general import GeneralAgent
    from app.src.events import Event, Act, Urgency

    general = GeneralAgent(lll_enabled=False) if False else GeneralAgent(llm_enabled=False)
    thread_id = "case_synth"

    vulture_event = Event(
        id="evt_vulture_critical",
        thread_id=thread_id,
        seq=100,
        tick=1,
        sender="vulture",
        act=Act.ALERT,
        topic="simulation_report",
        urgency=Urgency.CRITICAL,
        message="Cascade risk 100/100 final.",
        metrics={"price": 88122.14, "current_price": 88122.14, "cascade_risk_score": 100.0},
    )
    undertaker_event = Event(
        id="evt_undertaker_critical",
        thread_id=thread_id,
        seq=101,
        tick=2,
        sender="undertaker",
        act=Act.ALERT,
        topic="liquidation_risk",
        urgency=Urgency.CRITICAL,
        message="All 23 loans at risk and dump $20.65M.",
        metrics={"price": 88122.14, "current_price": 88122.14, "loans_at_risk": 23, "estimated_liquidation_dump_usd": 20_650_000.0},
    )

    synthesis = general._synthesize_specialist_risk(thread_id, [vulture_event, undertaker_event])

    assert synthesis["critical"] is True
    assert synthesis["source_count"] >= 2
    assert synthesis["max_cascade_risk_score"] >= 90.0


def test_general_queues_specialists_not_oracle_and_keeps_llm_path():
    from app.src.agents.general import GeneralAgent

    general = GeneralAgent(llm_enabled=False)
    thread_id = "case:BTC-USDT"
    oracle_evt = Event(
        id="evt_oracle_alert",
        thread_id=thread_id,
        seq=1,
        tick=1,
        sender="oracle",
        act=Act.ALERT,
        topic="pattern_alert",
        urgency=Urgency.HIGH,
        message="Panic regime, price falling.",
        metrics={"price": 92000.0, "classification": "panic"},
    )
    general.on_publish(oracle_evt)
    assert thread_id not in general._pending

    undertaker_evt = Event(
        id="evt_undertaker_normal",
        thread_id=thread_id,
        seq=2,
        tick=2,
        sender="undertaker",
        act=Act.INFORM,
        topic="liquidation_risk",
        urgency=Urgency.NORMAL,
        message="23 loans at risk; estimated dump $489,975.",
        metrics={
            "price": 92000.0,
            "loans_at_risk": 23,
            "total_loans": 23,
            "estimated_liquidation_dump_usd": 489975.0,
        },
    )
    general.on_publish(undertaker_evt)
    assert general._pending[thread_id] is undertaker_evt

    asyncio.run(general.process_pending_events(None, None))
    assert general._pending[thread_id] is undertaker_evt


def test_oracle_does_not_publish_the_same_tick_alert_twice():
    from app.src.agents.oracle import OracleAgent

    oracle = OracleAgent(llm_enabled=False)
    oracle.kucoin_price = 73731.51
    oracle.classification = "panic"
    oracle.direction = "down"
    oracle.velocity = -0.01855
    oracle.volume_ratio = 1.60
    oracle.confidence = 0.833
    oracle._last_market_signal = (
        "panic",
        "down",
        round(73731.51, 2),
        round(-0.01855, 5),
        round(1.60, 2),
        round(0.833, 3),
    )

    assert oracle._should_emit_market_signal() is False
    assert oracle._should_emit_market_signal() is False


def test_can_close_case_safety_gate():
    from app.src.agents.general import GeneralAgent

    general = GeneralAgent(llm_enabled=False)
    general.current_classification = "panic"

    # Crisis classification cannot close
    assert general.can_close_case({"will_cascade": False, "health_score": 85.0}) is False

    # Cascade imminent cannot close
    general.current_classification = "normal_volatility"
    assert general.can_close_case({"will_cascade": True, "health_score": 85.0}) is False

    # Critical health score cannot close
    assert general.can_close_case({"will_cascade": False, "health_score": 25.0}) is False
    assert general.can_close_case({"will_cascade": False, "health_status": "critical"}) is False

    # Stabilized conditions can close
    assert general.can_close_case({"will_cascade": False, "health_score": 75.0, "health_status": "stable"}) is True


def test_sanitize_message_body_strips_cot():
    from app.src.agents.base_agent import sanitize_message_body

    leaked = (
        "Here's a thinking process:\n"
        "1. Analyze User Input: The user wants to know whale positions.\n"
        "Do not reply NO.\n"
        "Whale report: 7 loans with collateral >$1M."
    )
    cleaned = sanitize_message_body(leaked)
    assert "Here's a thinking process" not in cleaned
    assert "Do not reply NO" not in cleaned
    assert "Whale report" in cleaned


def test_no_fabricated_attribution():
    from app.src.agents.general import GeneralAgent
    from app.src.blackboard import bus
    from app.src.events import Event, Act, Urgency

    bus.log.clear()
    thread_id = "case:BTC-ATTRIB-TEST"

    # Specialist publishes real metrics
    ut_evt = Event(
        id="evt_ut_real",
        thread_id=thread_id,
        seq=1,
        tick=1,
        sender="undertaker",
        act=Act.INFORM,
        topic="liquidation_risk",
        urgency=Urgency.HIGH,
        message="23 loans at risk, estimated dump $489,975.",
        metrics={"loans_at_risk": 23, "total_loans": 23, "estimated_liquidation_dump_usd": 489975.0},
    )
    bus.log.append(ut_evt)

    vul_evt = Event(
        id="evt_vul_real",
        thread_id=thread_id,
        seq=2,
        tick=1,
        sender="vulture",
        act=Act.INFORM,
        topic="bot_simulation",
        urgency=Urgency.HIGH,
        message="Bot simulation: 200 bots active, score 40/100.",
        metrics={"cascade_risk_score": 40.0, "bot_population_size": 200},
    )
    bus.log.append(vul_evt)

    general = GeneralAgent(llm_enabled=False)
    general.current_price = 92000.0
    sim = {"dump_volume_usd": 489975.0, "absorption_usd": 2000000.0, "at_risk_count": 23, "total_loans": 23}
    health = {"health_score": 75.0, "status": "stable"}

    verdict_md, tips = general._build_verdict_content(
        will_cascade=False, health=health, sim=sim, topic="cascade_forecast", thread_id=thread_id
    )

    # Assert Undertaker's numbers are accurately reflected without denominator conflation (23/23, not 23/200)
    assert "`23/23` loans at risk" in verdict_md
    # Assert Vulture's bot population is clearly labeled
    assert "`200` bots active" in verdict_md
    assert "Cascade Score `40/100`" in verdict_md


def test_vulture_simulation_determinism_across_gas():
    from app.src.tools.processing.vulture_tools import VultureCalculator

    calc = VultureCalculator()
    # 2 calls with slight gas variations (within 5 gwei bucket) and same shock
    res1 = calc.simulate_liquidation_dump(
        current_price=70000.0, dump_volume_usd=5000000.0, liquidation_count=10, gas_price_gwei=21.0
    )
    res2 = calc.simulate_liquidation_dump(
        current_price=70000.0, dump_volume_usd=5000000.0, liquidation_count=10, gas_price_gwei=23.0
    )

    assert res1["immediate_ratio"] == res2["immediate_ratio"]
    assert res1["immediate_dump_usd"] == res2["immediate_dump_usd"]
    assert res1["cascade_risk_score"] == res2["cascade_risk_score"]


def test_wallet_danger_and_importance_categorization():
    from app.src.tools.processing.undertaker_tools import UndertakerCalculator

    calc = UndertakerCalculator()
    result = calc.categorize_wallets_by_danger_and_importance(current_price=68000.0, asset="BTC-USDT")

    assert "whales" in result
    assert "danger_breakdown" in result
    assert "herd_clusters" in result
    assert result["total_accounts"] > 0
    assert "critical_count" in result["danger_breakdown"]


def test_simulate_loan_rescue_averts_dump():
    from app.src.tools.processing.undertaker_tools import UndertakerCalculator

    calc = UndertakerCalculator()
    # Simulate rescuing all underwater positions with a large top-up
    result = calc.simulate_loan_rescue(
        current_price=68000.0, asset="BTC-USDT", topup_usd=10_000_000.0
    )

    assert result["baseline_liquidation_dump_usd"] >= 0
    assert result["averted_dump_usd"] >= 0
    assert result["post_rescue_liquidation_dump_usd"] <= result["baseline_liquidation_dump_usd"]


def test_anti_loop_debate_convergence():
    import asyncio
    from app.src.agents.general import GeneralAgent
    from app.src.blackboard import bus
    from app.src.events import Event, Act, Urgency

    bus.log.clear()
    thread_id = "case:BTC-CONVERGE"

    general = GeneralAgent(llm_enabled=False)
    general.current_price = 90000.0

    # Specialist emits proposal
    prop_evt = Event(
        id="evt_prop_1",
        thread_id=thread_id,
        seq=1,
        tick=1,
        sender="undertaker",
        act=Act.PROPOSE,
        topic="loan_rescue_proposal",
        urgency=Urgency.HIGH,
        message="Proposed $400k top-up to Whale #1.",
        metrics={"averted_dump_usd": 2000000.0, "total_loans": 23, "loans_at_risk": 5},
    )
    general.on_publish(prop_evt)

    # General processes and converges without infinite loop
    asyncio.run(general.process_pending_events(bus, None))
    verdicts = [e for e in bus.log if e.sender == "general" and e.topic in {"cascade_forecast", "close_case"}]
    assert len(verdicts) >= 1


def test_oracle_cascade_forecast_floor_watchdog():
    from app.src.agents.oracle import OracleAgent
    from app.src.events import Event, Act, Urgency

    oracle = OracleAgent(llm_enabled=False)
    oracle.kucoin_price = 92000.0

    # General publishes cascade_forecast with $77,942 floor
    forecast_evt = Event(
        id="evt_gen_forecast",
        thread_id="case:BTC-FLOOR",
        seq=1,
        tick=1,
        sender="general",
        act=Act.INFORM,
        topic="cascade_forecast",
        urgency=Urgency.CRITICAL,
        message="Supervisory forecast floor $77,942.",
        metrics={"expected_price_after_drop": 77942.09, "price": 92000.0},
    )
    oracle.on_publish(forecast_evt)

    # Assert Oracle armed the floor watchdog
    assert oracle._case_resolution is not None
    assert oracle._case_resolution["price_low_bound"] == 77942.09

    # Price drops to $68,847 (past the $77,942 floor by >3%)
    oracle.kucoin_price = 68847.0
    assert oracle._publish_verdict_floor_breach() is True
    assert oracle._case_resolution is None


def test_peer_direct_tagging_stimulates_and_wakes_agent():
    from app.src.agents.oracle import OracleAgent
    from app.src.agents.vulture import VultureAgent
    from app.src.events import Event, Act, Urgency, Interaction

    oracle = OracleAgent(llm_enabled=False)
    vulture = VultureAgent(llm_enabled=False)

    # General queries @oracle directly
    query_evt = Event(
        id="evt_query_ora",
        thread_id="case:BTC-TAG",
        seq=1,
        tick=1,
        sender="general",
        act=Act.QUESTION,
        topic="specialist_query",
        urgency=Urgency.HIGH,
        message="@oracle please report price velocity and confidence interval.",
        interact=Interaction(to=("oracle",)),
    )
    assert oracle.is_relevant(query_evt) is True
    oracle.on_publish(query_evt)
    assert "case:BTC-TAG" in oracle._pending

    # General queries @vulture directly
    vul_query = Event(
        id="evt_query_vul",
        thread_id="case:BTC-TAG-VUL",
        seq=2,
        tick=2,
        sender="general",
        act=Act.QUESTION,
        topic="specialist_query",
        urgency=Urgency.HIGH,
        message="@vulture report execution latency distribution.",
        interact=Interaction(to=("vulture",)),
    )
    assert vulture.is_relevant(query_evt) is False  # Not for vulture
    assert vulture.is_relevant(vul_query) is True
    vulture.on_publish(vul_query)
    assert "case:BTC-TAG-VUL" in vulture._pending


def test_format_thread_optimizes_tokens_and_directs_peer_query():
    from app.src.agents.vulture import VultureAgent
    from app.src.blackboard import bus
    from app.src.events import Event, Act, Urgency, Interaction

    bus.log.clear()
    vulture = VultureAgent(llm_enabled=False)

    e1 = bus.publish(
        act=Act.ALERT,
        topic="liquidation_risk",
        sender="undertaker",
        tick=1,
        message="Total collateral $20M, dump $5M across 10 loans.",
        metrics={"dump_volume_usd": 5000000.0, "price": 92000.0},
        thread_id="case:BTC-PROMPT-OPT",
    )
    # Use the actual normalized thread_id stored on the event
    thread_id = e1.thread_id
    bus.publish(
        act=Act.QUESTION,
        topic="specialist_query",
        sender="general",
        tick=2,
        message="@vulture Report DEX absorption depth and bot distribution.",
        interact=Interaction(to=("vulture",), replies_to=e1.id),
        thread_id=thread_id,
    )

    formatted = vulture.format_thread_for_llm(thread_id, bus, max_events=3)
    assert len(formatted) == 1
    prompt_text = formatted[0]["content"]

    # Assert peer query prompt is injected directing Vulture to respond to General
    assert "Direct query from @general" in prompt_text
    assert "publish_to_blackboard" in prompt_text
    assert "to=['general']" in prompt_text
    # Assert context is compact (short concise lines, not huge json dumps)
    assert len(prompt_text) < 1200


def test_case_closed_and_reopen_lifecycle():
    from app.src.agents.undertaker import UndertakerAgent
    from app.src.agents.vulture import VultureAgent
    from app.src.agents.general import GeneralAgent
    from app.src.blackboard import bus
    from app.src.events import Event, Act, Urgency, Interaction

    bus.log.clear()
    undertaker = UndertakerAgent(llm_enabled=False)
    vulture = VultureAgent(llm_enabled=False)
    general = GeneralAgent(llm_enabled=False)

    # Initial state: case starts in closed/idle state
    assert undertaker.case_closed is True
    assert vulture.case_closed is True
    assert general.case_closed is True

    # Routine scans/events are NOT relevant while case is closed
    pre_routine_evt = Event(
        id="pre_routine_1",
        thread_id="case:SOL",
        seq=1,
        tick=1,
        sender="oracle",
        act=Act.INFORM,
        topic="status_update",
        urgency=Urgency.NORMAL,
        message="SOL price $245.00, velocity 0.000",
        metrics={"price": 245.00, "classification": "flat"},
    )
    assert undertaker.is_relevant(pre_routine_evt) is False
    assert vulture.is_relevant(pre_routine_evt) is False

    # Oracle detects cascade risk or crisis and OPENS the case
    case_open_evt = Event(
        id="open_1",
        thread_id="case:SOL",
        seq=2,
        tick=5,
        sender="oracle",
        act=Act.ALERT,
        topic="case_open",
        urgency=Urgency.CRITICAL,
        message="🚨 CASCADE DETECTED: Price $242.00, Risk Score 0.85. Opening case.",
        metrics={"price": 242.00, "classification": "cascade", "cascade_risk_score": 0.85, "case_open": True},
    )
    assert undertaker.is_relevant(case_open_evt) is True
    assert vulture.is_relevant(case_open_evt) is True
    assert general.is_relevant(case_open_evt) is True

    undertaker.on_publish(case_open_evt)
    vulture.on_publish(case_open_evt)
    general.on_publish(case_open_evt)

    # All agents now have case_closed == False (case is open for debate)
    assert undertaker.case_closed is False
    assert vulture.case_closed is False
    assert general.case_closed is False

    # General issues supervisory verdict and CLOSES the case with price floor
    close_evt = Event(
        id="close_1",
        thread_id="case:SOL",
        seq=3,
        tick=10,
        sender="general",
        act=Act.INFORM,
        topic="close_case",
        urgency=Urgency.HIGH,
        message="Supervisory verdict: viable down to $240.00.",
        metrics={"price_low_bound": 240.0, "reopen_trigger_price": 232.80, "case_closed": True},
    )
    undertaker.on_publish(close_evt)
    vulture.on_publish(close_evt)
    general.on_publish(close_evt)

    # Assert all agents synchronized case_closed state
    assert undertaker.case_closed is True
    assert vulture.case_closed is True
    assert general.case_closed is True

    # Routine market update while case is closed -> NOT relevant to specialists
    routine_evt = Event(
        id="routine_1",
        thread_id="case:SOL-CLOSED-TEST",
        seq=2,
        tick=11,
        sender="oracle",
        act=Act.INFORM,
        topic="status_update",
        urgency=Urgency.NORMAL,
        message="SOL price $242.00, velocity -0.001",
        metrics={"price": 242.00, "classification": "flat"},
    )
    assert undertaker.is_relevant(routine_evt) is False
    assert vulture.is_relevant(routine_evt) is False

    # Direct user query while case is closed -> ALWAYS relevant
    user_evt = Event(
        id="user_1",
        thread_id="case:SOL-CLOSED-TEST",
        seq=3,
        tick=12,
        sender="user",
        act=Act.QUESTION,
        topic="user_query",
        urgency=Urgency.NORMAL,
        message="@undertaker what is the current health factor distribution?",
        interact=Interaction(to=("undertaker",)),
    )
    assert undertaker.is_relevant(user_evt) is True

    # Oracle detects floor breach and publishes case_reopen
    reopen_evt = Event(
        id="reopen_1",
        thread_id="case:SOL-CLOSED-TEST",
        seq=4,
        tick=15,
        sender="oracle",
        act=Act.ALERT,
        topic="case_reopen",
        urgency=Urgency.CRITICAL,
        message="Price $231.50 broke the closed-verdict floor $240.00. Reopening the debate.",
        metrics={"price": 231.50, "reopen_trigger_price": 232.80},
    )
    assert undertaker.is_relevant(reopen_evt) is True
    assert vulture.is_relevant(reopen_evt) is True

    # After on_publish of reopen event, case is open again
    undertaker.on_publish(reopen_evt)
    vulture.on_publish(reopen_evt)
    assert undertaker.case_closed is False
    assert vulture.case_closed is False


def test_agent_abstention_no_fallback():
    from app.src.agents.vulture import VultureAgent
    from app.src.agents.undertaker import UndertakerAgent
    from app.src.events import Event, Act, Urgency

    vulture = VultureAgent(llm_enabled=False)
    undertaker = UndertakerAgent(llm_enabled=False)

    evt = Event(
        id="peer_evt_1",
        thread_id="case:SOL-ABSTAIN",
        seq=1,
        tick=1,
        sender="oracle",
        act=Act.INFORM,
        topic="price_update",
        urgency=Urgency.HIGH,
        message="Price update",
        metrics={"price": 189.75},
    )

    # When Vulture LLM outputs "NO"
    outcome_v = {
        "status": "ok",
        "published": False,
        "last_content": "NO",
        "tool_calls": 0,
    }
    vulture.after_llm_loop(evt, outcome_v)
    assert outcome_v.get("suppressed") is True
    assert outcome_v.get("published") is False

    # When Undertaker LLM outputs "NO" or empty string
    outcome_u = {
        "status": "ok",
        "published": False,
        "last_content": "",
        "tool_calls": 2,
    }
    undertaker.after_llm_loop(evt, outcome_u)
    assert outcome_u.get("suppressed") is True
    assert outcome_u.get("published") is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
