#!/usr/bin/env python3
"""
test_llm_structured_logging.py — Verification tests for LLM structured ReAct logging & thinking process extraction.
"""

import asyncio
import json
import pytest
from app.src.agents.llm_engine import LLMEngine, extract_thinking_and_content


def test_extract_thinking_and_content_xml_tags():
    # 1. XML <think>...</think> tags inside content
    msg = {
        "content": "<think>First check the orderbook depth to ensure liquidity.</think>Here is the market update."
    }
    choice = {}
    thoughts, clean_content = extract_thinking_and_content(msg, choice)
    assert thoughts == "First check the orderbook depth to ensure liquidity."
    assert clean_content == "Here is the market update."


def test_extract_thinking_and_content_reasoning_field():
    # 2. reasoning_content field (DeepSeek / OpenRouter / NVIDIA NIM)
    msg = {
        "reasoning_content": "Calculated cascade risk based on current loan clusters.",
        "content": "Alert: Cascade risk is elevated."
    }
    choice = {}
    thoughts, clean_content = extract_thinking_and_content(msg, choice)
    assert thoughts == "Calculated cascade risk based on current loan clusters."
    assert clean_content == "Alert: Cascade risk is elevated."


def test_extract_thinking_and_content_claude_thinking_dict():
    # 3. thinking field (Anthropic Claude 3.7)
    msg = {
        "thinking": {"text": "Evaluate vulture bot execution speed against high gas spikes."},
        "content": "Simulation indicates 80% absorption."
    }
    choice = {}
    thoughts, clean_content = extract_thinking_and_content(msg, choice)
    assert thoughts == "Evaluate vulture bot execution speed against high gas spikes."
    assert clean_content == "Simulation indicates 80% absorption."


def test_llm_engine_structured_trace_generation(monkeypatch):
    """
    Simulates a 2-step ReAct loop with tool execution and verifies the structured trace dictionary.
    """
    call_count = 0

    class MockResponse:
        def __init__(self, data):
            self._data = data
            self.status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    class MockAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json_body=None, timeout=None, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Step 1: LLM thinks and calls a tool
                return MockResponse({
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "reasoning_content": "I should inspect the loan book at current price.",
                            "content": "Inspecting loans...",
                            "tool_calls": [{
                                "id": "call_123",
                                "type": "function",
                                "function": {
                                    "name": "mock_tool",
                                    "arguments": json.dumps({"asset": "WBTC"})
                                }
                            }]
                        }
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50}
                })
            else:
                # Step 2: Final response
                return MockResponse({
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {
                            "reasoning_content": "Risk is manageable.",
                            "content": "Final analysis: Market is stable."
                        }
                    }],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 30}
                })

    import app.src.agents.llm_engine as llm_mod
    monkeypatch.setattr(llm_mod.httpx, "AsyncClient", lambda *args, **kwargs: MockAsyncClient())

    def mock_tool(asset: str = "WBTC"):
        return {"total_debt": 500000.0, "status": "ok"}

    engine = LLMEngine(
        system_prompt="You are a DeFi test specialist.",
        tools=[{"type": "function", "function": {"name": "mock_tool"}}],
        tool_map={"mock_tool": mock_tool},
        logger_name="test_undertaker",
        model="claude-3-7-sonnet",
        api_key="test-key",
    )

    engine.add_user_message("Check loans for potential liquidation cascade.")

    stimulus = {
        "type": "blackboard_event",
        "sender": "oracle",
        "topic": "pattern_alert",
        "act": "alert",
        "urgency": "high",
        "thread_id": "case:BTC",
        "message": "Panic drop detected on BTC.",
    }

    outcome = asyncio.run(engine.run_loop(max_loops=5, stimulus=stimulus))

    assert outcome["status"] == "ok"
    assert outcome["tool_calls"] == 1
    assert "trace" in outcome

    trace = outcome["trace"]
    assert trace["agent"] == "test_undertaker"
    assert trace["model"] == "claude-3-7-sonnet"
    assert trace["num_iterations"] == 2
    assert "total_time" in trace
    assert trace["stimulus"]["sender"] == "oracle"
    assert trace["stimulus"]["topic"] == "pattern_alert"
    assert "start" in trace["context_snippet"]
    assert "finish" in trace["context_snippet"]
    
    # Check iterations
    inferences = trace["inference"]
    assert len(inferences) == 2
    
    # Iteration 1
    assert inferences[0]["iteration"] == 1
    assert inferences[0]["thoughts"] == "I should inspect the loan book at current price."
    assert inferences[0]["output"] == "Inspecting loans..."
    assert len(inferences[0]["tools_called"]) == 1
    assert inferences[0]["tools_called"][0]["tool_name"] == "mock_tool"
    assert "total_debt" in inferences[0]["tools_called"][0]["tool_output"]
    
    # Iteration 2
    assert inferences[1]["iteration"] == 2
    assert inferences[1]["thoughts"] == "Risk is manageable."
    assert inferences[1]["output"] == "Final analysis: Market is stable."
    assert len(inferences[1]["tools_called"]) == 0

    assert trace["final_output"] == "Final analysis: Market is stable."


def test_reset_log_files(tmp_path, monkeypatch):
    """Verifies that reset_log_files truncates log files to 0 bytes."""
    from app.src.agents.swarm import reset_log_files
    
    # Create fake log files in a temp dir
    fake_log1 = tmp_path / "oracle_debug.log"
    fake_log2 = tmp_path / "undertaker_debug.log"
    fake_log1.write_text("Previous log line 1\nPrevious log line 2\n", encoding="utf-8")
    fake_log2.write_text("Previous undertaker log line\n", encoding="utf-8")

    assert fake_log1.stat().st_size > 0
    assert fake_log2.stat().st_size > 0

    import app.src.agents.swarm as swarm_mod
    monkeypatch.setattr(swarm_mod, "Path", lambda *args: type("FakePath", (), {
        "resolve": lambda self: type("FakeResolve", (), {
            "parent": type("FakeParent", (), {
                "parent": type("FakeParent2", (), {
                    "parent": type("FakeParent3", (), {
                        "parent": type("FakeParent4", (), {
                            "__truediv__": lambda s, other: tmp_path
                        })()
                    })()
                })()
            })()
        })()
    })())

    reset_log_files()

    assert fake_log1.stat().st_size == 0
    assert fake_log2.stat().st_size == 0
