import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from app.src.agents.tool_runtime import (
    coerce_act,
    coerce_dump_volume_usd,
    coerce_urgency,
    filter_tool_kwargs,
    resolve_publish_thread_id,
)
from app.src.blackboard import Blackboard
from app.src.events import Act, Urgency
import constants


def test_filter_tool_kwargs_drops_unknown_fields():
    def publish_to_blackboard(act: str, topic: str, message: str):
        return act

    filtered = filter_tool_kwargs(
        publish_to_blackboard,
        {"act": "alert", "topic": "liquidation_risk", "message": "hi", "asset": "WBTC", "data_source": "db"},
    )
    assert filtered == {"act": "alert", "topic": "liquidation_risk", "message": "hi"}


def test_coerce_act_maps_topic_names_and_missing_replies():
    assert coerce_act("simulation_report", topic="simulation_report") == Act.ALERT
    assert coerce_act("question", topic="liquidation_risk", replies_to=None) == Act.ALERT
    assert coerce_act("inform", topic="regime_shift") == Act.INFORM


def test_resolve_publish_thread_id_collapses_placeholders():
    canonical = f"case:{constants.SYMBOL.upper()}"
    assert resolve_publish_thread_id("latest") == canonical
    assert resolve_publish_thread_id("none") == canonical
    assert resolve_publish_thread_id("wbtc_manipulation_cascade") == canonical
    assert resolve_publish_thread_id("case:BTC") == canonical
    assert resolve_publish_thread_id("t-1") == "t-1"


def test_coerce_dump_volume_prefers_undertaker_fallback():
    assert coerce_dump_volume_usd(14.17, liquidation_count=23, fallback_usd=14_170_000) == 14_170_000
    assert coerce_dump_volume_usd(14.17, liquidation_count=23, fallback_usd=None) == 14_170_000.0
    assert coerce_dump_volume_usd(490_000, liquidation_count=23, fallback_usd=14_170_000) == 490_000


def test_blackboard_normalizes_latest_onto_case_thread():
    bb = Blackboard()
    event = bb.publish(
        act=Act.ALERT,
        topic="pattern_alert",
        message="Panic",
        sender="oracle",
        tick=1,
        urgency=Urgency.CRITICAL,
        metrics={"asset": constants.SYMBOL, "price": 92798.4},
        thread_id="latest",
    )
    assert event.thread_id == f"case:{constants.SYMBOL.upper()}"


def test_verdict_floor_break_is_only_downside():
    from app.src.agents.tool_runtime import price_broke_verdict_floor, verdict_reopen_trigger_price

    assert verdict_reopen_trigger_price(68000.0) == 65960.0
    assert price_broke_verdict_floor(68010.0, 68000.0) is False
    assert price_broke_verdict_floor(70000.0, 68000.0) is False
    assert price_broke_verdict_floor(65960.0, 68000.0) is True
    assert price_broke_verdict_floor(65000.0, 68000.0) is True


def test_coerce_urgency_falls_back():
    assert coerce_urgency("critical") == Urgency.CRITICAL
    assert coerce_urgency("urgent") == Urgency.NORMAL


def test_parse_operator_targets_and_addressing():
    from app.src.agents.tool_runtime import parse_operator_targets, message_addresses_agent

    # Single tag
    assert parse_operator_targets("@oracle what is the velocity?") == ("oracle",)
    assert parse_operator_targets(message="", target="oracle") == ("oracle",)
    assert parse_operator_targets(message="", target="@undertaker") == ("undertaker",)

    # Multi-tag
    assert parse_operator_targets("@oracle @undertaker verify loans against price") == ("oracle", "undertaker")
    
    # Broadcast / all
    all_targets = parse_operator_targets("@all status check")
    assert set(all_targets) == {"oracle", "undertaker", "vulture", "general"}
    assert parse_operator_targets(message="status check", target="@all") == all_targets

    # Untagged
    assert parse_operator_targets("What is the current status?", target=None) is None

    # Message addressing
    assert message_addresses_agent("@oracle check this", "oracle") is True
    assert message_addresses_agent("Oracle, what is the trend?", "oracle") is True
    assert message_addresses_agent("Boss, what is our verdict?", "general", aliases=("boss", "supervisor")) is True
    assert message_addresses_agent("General: give status", "general") is True
    assert message_addresses_agent("no tag here", "oracle") is False

