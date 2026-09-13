import asyncio
import inspect
import json
import logging
import os
import random
import re
import time
from typing import Callable, Dict, Any, List, Optional, Tuple

import httpx

from app.src.agents.tool_runtime import filter_tool_kwargs

LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
LLM_REASONING_BUDGET = int(os.getenv("LLM_REASONING_BUDGET", "256"))
LLM_TOOL_RESULT_MAX_CHARS = int(os.getenv("LLM_TOOL_RESULT_MAX_CHARS", "2500"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "300.0"))


def extract_thinking_and_content(message: Dict[str, Any], choice: Dict[str, Any]) -> Tuple[str, str]:
    """
    Extracts thoughts/reasoning and cleaned output content from various LLM response formats:
    - reasoning_content / reasoning (DeepSeek-R1, OpenRouter, NVIDIA NIM)
    - thinking (Anthropic Claude 3.7 / OpenRouter)
    - <think>...</think> XML blocks inside content
    """
    thoughts = ""
    content = message.get("content") or ""

    # 1. Check direct reasoning fields
    if message.get("reasoning_content"):
        thoughts = str(message["reasoning_content"])
    elif message.get("reasoning"):
        thoughts = str(message["reasoning"])
    elif message.get("thinking"):
        thinking_val = message["thinking"]
        if isinstance(thinking_val, dict):
            thoughts = str(thinking_val.get("text", ""))
        else:
            thoughts = str(thinking_val)
    elif choice.get("reasoning_content"):
        thoughts = str(choice["reasoning_content"])
    elif choice.get("thinking"):
        thoughts = str(choice["thinking"])

    # 2. Check for <think>...</think> tags in content
    if "<think>" in content and "</think>" in content:
        start_idx = content.find("<think>")
        end_idx = content.find("</think>")
        extracted_thought = content[start_idx + 7:end_idx].strip()
        if not thoughts:
            thoughts = extracted_thought
        content = (content[:start_idx] + content[end_idx + 8:]).strip()
    elif content.startswith("<think>"):
        if not thoughts:
            thoughts = content[7:].strip()
        content = ""

    # If thoughts were extracted from reasoning fields and content matches thoughts, don't duplicate
    if thoughts and content.strip() == thoughts.strip():
        content = ""

    return thoughts.strip(), content.strip()


class LLMEngine:
    """
    Handles LLM interactions (OpenRouter / Groq / NVIDIA / Anthropic) with tool calling,
    conversation memory management, and structured ReAct trace logging.
    """
    def __init__(
        self,
        system_prompt: str,
        tools: List[Dict] = None,
        tool_map: Dict[str, Callable] = None,
        logger_name: str = "oracle",
        model: str = None,
        api_key: str = None,
        base_url: str = None,
        max_tokens: Optional[int] = None,
    ):
        self.logger = logging.getLogger(logger_name)
        self.api_key = (api_key or os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))).strip()
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")).strip()
        self.model = (model or os.getenv("LLM_MODEL", "gpt-4o-mini")).strip()
        self.max_tokens = max_tokens or LLM_MAX_TOKENS

        self.system_prompt = system_prompt
        self.tools = tools or []
        self.tool_map = tool_map or {}
        self._tool_cache: Dict[str, Any] = {}

        self.messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        self.last_run: Dict[str, Any] = {}

    def add_user_message(self, content: str):
        self.messages.append({"role": "user", "content": content})
        self._trim_memory()

    def set_messages(self, thread_messages: List[Dict[str, str]]):
        """
        Replace the active conversation context directly with thread-formatted messages,
        preserving the system prompt at index 0.
        """
        self.messages = [
            {"role": "system", "content": self.system_prompt}
        ] + list(thread_messages or [])

    def _trim_memory(self):
        if len(self.messages) > 8:
            self.messages = [self.messages[0]] + self.messages[-7:]

    def _extract_context_snippet(self) -> Dict[str, str]:
        """Extracts start and finish snippets from active messages context."""
        if not self.messages:
            return {"start": "None", "finish": "None"}

        user_msgs = [m.get("content", "") for m in self.messages if m.get("role") == "user" and m.get("content")]
        if not user_msgs:
            user_msgs = [m.get("content", "") for m in self.messages if m.get("content")]

        full_text = "\n---\n".join(user_msgs).strip() if user_msgs else ""
        if not full_text:
            return {"start": "(empty context)", "finish": "(empty context)"}

        start_snippet = full_text[:180].replace("\n", " ")
        if len(full_text) > 180:
            start_snippet += "..."

        finish_snippet = full_text[-180:].replace("\n", " ")
        if len(full_text) > 180:
            finish_snippet = "..." + finish_snippet

        return {
            "start": start_snippet,
            "finish": finish_snippet
        }

    def _extract_pseudo_tool_calls(self, content: str) -> List[Dict[str, Any]]:
        """
        Fix: some models (observed with nemotron-3-nano-30b-a3b via NVIDIA NIM)
        do not reliably populate the structured `tool_calls` field on the API
        response, even when `tools` + `tool_choice: "auto"` are set and the
        model clearly intends to call one or more tools. Instead they emit
        tool-call-shaped JSON objects as plain `content` text.

        This scans `content` for balanced top-level JSON objects with a
        "name" key matching a known tool, and converts them into the same
        shape as real `tool_calls` entries so they get executed normally.
        """
        if not content or '"name"' not in content:
            return []

        pseudo_calls: List[Dict[str, Any]] = []
        depth = 0
        start_idx = None

        for i, ch in enumerate(content):
            if ch == '{':
                if depth == 0:
                    start_idx = i
                depth += 1
            elif ch == '}':
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start_idx is not None:
                        chunk = content[start_idx:i + 1]
                        start_idx = None
                        try:
                            obj = json.loads(chunk)
                        except (json.JSONDecodeError, TypeError):
                            continue
                        if isinstance(obj, dict) and obj.get("name") in self.tool_map:
                            pseudo_calls.append({
                                "id": f"pseudo_{len(pseudo_calls)}_{int(time.time() * 1000)}",
                                "function": {
                                    "name": obj["name"],
                                    "arguments": json.dumps(obj.get("arguments", {})),
                                },
                            })

        return pseudo_calls

    async def _call_api(
        self,
        client: httpx.AsyncClient,
        max_retries: int = 3,
        force_tool_choice: bool = False,
        force_tool_name: Optional[str] = None
    ) -> Dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "accept": "application/json",
        }

        base_url = self.base_url.rstrip("/")
        endpoint = f"{base_url}/chat/completions"

        is_nvidia = "integrate.api.nvidia.com" in base_url.lower()

        payload = {
            "model": self.model,
            "messages": self.messages,
            "temperature": 0.3,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        is_reasoning_model = any(tag in self.model.lower() for tag in ("r1", "reasoning", "deepseek-r1"))
        if is_nvidia:
            payload["top_p"] = 0.95
            if is_reasoning_model and LLM_REASONING_BUDGET > 0:
                payload["reasoning_budget"] = LLM_REASONING_BUDGET

        if self.tools:
            payload["tools"] = self.tools
            if force_tool_choice:
                if force_tool_name and any(t.get("function", {}).get("name") == force_tool_name for t in self.tools):
                    # Force a specific tool
                    payload["tool_choice"] = {"type": "function", "function": {"name": force_tool_name}}
                else:
                    # Fallback to "required" if the specific tool is not available
                    payload["tool_choice"] = "required"
            else:
                payload["tool_choice"] = "auto"

        for attempt in range(max_retries):
            try:
                response = await client.post(endpoint, headers=headers, json=payload, timeout=LLM_TIMEOUT)
                if response.status_code == 429:
                    if attempt < max_retries - 1:
                        backoff = (2 ** attempt) + random.uniform(0.5, 1.5)
                        self.logger.warning(f"⚠️ [429 Rate Limit] Backing off for {backoff:.2f}s (attempt {attempt + 1}/{max_retries})")
                        await asyncio.sleep(backoff)
                        continue
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                resp_text = e.response.text if hasattr(e, "response") and e.response is not None else ""
                if e.response.status_code == 429 and attempt < max_retries - 1:
                    backoff = (2 ** attempt) + random.uniform(0.5, 1.5)
                    self.logger.warning(f"⚠️ [429 Rate Limit] Backing off for {backoff:.2f}s (attempt {attempt + 1}/{max_retries})")
                    await asyncio.sleep(backoff)
                    continue
                if e.response.status_code == 400 and attempt < max_retries - 1:
                    self.logger.warning(f"⚠️ HTTP 400 Bad Request from {endpoint}: {resp_text}")
                    healed = False
                    if "reasoning_budget" in payload:
                        self.logger.info("  🩹 Stripping unsupported 'reasoning_budget' and retrying...")
                        payload.pop("reasoning_budget", None)
                        healed = True
                    if payload.get("tool_choice") not in (None, "auto"):
                        self.logger.info("  🩹 Relaxing 'tool_choice' to 'auto' and retrying...")
                        payload["tool_choice"] = "auto"
                        healed = True
                    if "top_p" in payload:
                        self.logger.info("  🩹 Stripping 'top_p' and retrying...")
                        payload.pop("top_p", None)
                        healed = True
                    if healed:
                        continue
                self.logger.error(f"  ❌ HTTP {e.response.status_code} from {endpoint}: {resp_text}")
                raise
            except httpx.TimeoutException:
                self.logger.warning("⏱️ Request timed out; skipping retries to trigger immediate fallback.")
                raise

    def _log_react_trace(self, trace: Dict[str, Any]):
        """
        Renders a crystal-clear, readable, visually structured ReAct trace to the agent logger.
        """
        agent_name = str(trace.get("agent", "agent")).upper()
        model_name = trace.get("model", "unknown")
        num_iter = trace.get("num_iterations", 0)
        total_time = trace.get("total_time", "0.00s")
        stimulus = trace.get("stimulus") or {}
        ctx = trace.get("context_snippet") or {}
        inferences = trace.get("inference") or []
        final_output = trace.get("final_output", "")
        published = trace.get("published")

        lines = [
            "",
            "╔" + "═" * 78 + "╗",
            f"║ 🤖 [{agent_name}] REASONING TRACE (Model: {model_name} | Loops: {num_iter} | Time: {total_time})".ljust(79) + "║",
            "╠" + "═" * 78 + "╣",
        ]

        # 1. Stimulus Section
        lines.append("║ 📥 STIMULUS:".ljust(79) + "║")
        stim_type = stimulus.get("type", "routine_or_event")
        sender = stimulus.get("sender", "system")
        topic = stimulus.get("topic", "none")
        act = stimulus.get("act", "inform")
        urgency = stimulus.get("urgency", "normal")
        thread_id = stimulus.get("thread_id", "none")
        stim_msg = stimulus.get("message", "")

        lines.append(f"║    • Trigger Type: {stim_type}".ljust(79) + "║")
        lines.append(f"║    • Sender:       @{sender} (topic: {topic}, act: {act}, urgency: {urgency})".ljust(79) + "║")
        if thread_id != "none":
            lines.append(f"║    • Thread:       {thread_id}".ljust(79) + "║")
        if stim_msg:
            stim_msg_clean = " ".join(stim_msg.split())[:120]
            lines.append(f"║    • Message:      \"{stim_msg_clean}{'...' if len(stim_msg) > 120 else ''}\"".ljust(79) + "║")

        # 2. Context Snippet Section
        lines.append("║".ljust(79) + "║")
        lines.append("║ 📋 CONTEXT SNIPPET:".ljust(79) + "║")
        lines.append(f"║    [Start]:  \"{ctx.get('start', '')}\"".ljust(79) + "║")
        lines.append(f"║    [Finish]: \"{ctx.get('finish', '')}\"".ljust(79) + "║")

        # 3. Iterations / ReAct Loops
        for inf in inferences:
            lines.append("╠" + "─" * 78 + "╣")
            it_idx = inf.get("iteration", 1)
            it_time = inf.get("inference_time", "0.00s")
            it_tot_time = inf.get("total_iteration_time", it_time)
            lines.append(f"║ 🔁 ITERATION {it_idx}/{num_iter} (Inference: {it_time} | Total Step: {it_tot_time})".ljust(79) + "║")
            lines.append("║ ────────────────────────────────────────────────────────────────────────────".ljust(79) + "║")

            # Thoughts / Thinking
            thoughts = inf.get("thoughts", "")
            if thoughts:
                lines.append("║ 💭 THOUGHTS / THINKING PROCESS:".ljust(79) + "║")
                for thought_line in thoughts.strip().split("\n")[:10]:
                    clean_tl = " ".join(thought_line.split())[:110]
                    if clean_tl:
                        lines.append(f"║    {clean_tl}".ljust(79) + "║")
                if len(thoughts.strip().split("\n")) > 10:
                    lines.append("║    ... [thinking process truncated for brevity]".ljust(79) + "║")

            # Model Output
            out_txt = inf.get("output", "")
            if out_txt:
                lines.append("║ 💬 MODEL OUTPUT:".ljust(79) + "║")
                for out_line in out_txt.strip().split("\n")[:8]:
                    clean_ol = " ".join(out_line.split())[:110]
                    if clean_ol:
                        lines.append(f"║    {clean_ol}".ljust(79) + "║")

            # Tools Called
            tools_called = inf.get("tools_called", [])
            if tools_called:
                lines.append(f"║ 🔧 TOOLS CALLED ({len(tools_called)}):".ljust(79) + "║")
                for t_idx, tc in enumerate(tools_called, 1):
                    t_name = tc.get("tool_name", "unknown")
                    t_args = tc.get("tool_args", {})
                    t_dur = tc.get("duration", "0.00s")
                    t_out = tc.get("tool_output", "")

                    args_str = json.dumps(t_args, ensure_ascii=False) if isinstance(t_args, dict) else str(t_args)
                    if len(args_str) > 80:
                        args_str = args_str[:77] + "..."

                    lines.append(f"║    ┌─ #{t_idx} {t_name}({args_str}) [{t_dur}]".ljust(79) + "║")
                    out_snippet = " ".join(str(t_out).split())[:105]
                    lines.append(f"║    │  📦 Result: {out_snippet}{'...' if len(str(t_out)) > 105 else ''}".ljust(79) + "║")
                    lines.append("║    └" + "─" * 72 + "║")
            elif not out_txt and not thoughts:
                lines.append("║    (No tool calls or direct text)".ljust(79) + "║")

        # 4. Final Decision Section
        lines.append("╠" + "═" * 78 + "╣")
        lines.append("║ 🏁 DECISION & SUMMARY:".ljust(79) + "║")
        lines.append(f"║    • Total ReAct Iterations: {num_iter}".ljust(79) + "║")
        lines.append(f"║    • Total Execution Time:   {total_time}".ljust(79) + "║")

        if final_output:
            clean_fo = " ".join(str(final_output).split())[:115]
            lines.append(f"║    • Final Output:           \"{clean_fo}{'...' if len(str(final_output)) > 115 else ''}\"".ljust(79) + "║")
        else:
            lines.append("║    • Final Output:           (Tools executed, no standalone prose)".ljust(79) + "║")

        if published:
            if isinstance(published, dict):
                p_topic = published.get("topic", "unknown")
                p_act = published.get("act", "inform")
                p_to = published.get("to", "all")
                lines.append(f"║    • Published to Blackboard: Yes (topic: {p_topic}, act: {p_act}, to: {p_to})".ljust(79) + "║")
            else:
                lines.append("║    • Published to Blackboard: Yes".ljust(79) + "║")
        else:
            lines.append("║    • Published to Blackboard: No".ljust(79) + "║")

        lines.append("╚" + "═" * 78 + "╝")
        lines.append("")

        formatted_trace = "\n".join(lines)
        self.logger.info(formatted_trace)

    async def run_loop(
        self,
        max_loops: int = 3,
        stimulus: Optional[Dict[str, Any]] = None,
        force_publish_on_missing: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes a ReAct (Reason/Act) loop up to max_loops times with rich structured logging.
        If force_publish_on_missing is True and by the last iteration the agent has not
        published, the system forces a specific call to `publish_to_blackboard` on the final iteration.
        """
        # Clear tool cache per run to prevent stale tool results across different ticks
        self._tool_cache.clear()
        loop_start_time = time.time()
        context_snippet = self._extract_context_snippet()

        outcome: Dict[str, Any] = {
            "status": "ok",
            "timed_out": False,
            "tool_calls": 0,
            "published": False,
            "published_event": None,
            "last_content": "",
            "finish_reason": None,
            "truncated_mid_thought": False,
            "trace": {},
            "forced_publish_attempted": False,
        }

        inferences: List[Dict[str, Any]] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        self.logger.debug(
            f"  📤 LLM request — model={self.model}, "
            f"messages={len(self.messages)}, tools={len(self.tools)}"
        )

        async with httpx.AsyncClient(timeout=httpx.Timeout(LLM_TIMEOUT + 60.0, connect=30.0)) as client:
            for loop_idx in range(max_loops):
                iter_start_time = time.time()
                self.logger.debug(f"  🔁 LLM loop iteration {loop_idx + 1}/{max_loops}")

                # ---------- Forced final iteration logic ----------
                is_last_iteration = (loop_idx == max_loops - 1)
                force_tool_choice = False
                force_tool_name = None
                temp_system_inserted = False

                if is_last_iteration and not outcome["published"] and self.tools and force_publish_on_missing:
                    force_tool_choice = True
                    force_tool_name = "publish_to_blackboard"
                    force_publish_instruction = (
                        "You are on the FINAL iteration. You have not yet published your findings. "
                        "You MUST call publish_to_blackboard with your final analysis or a brief status update. "
                        "Do not call any other tool. This is your last chance to publish."
                    )
                    self.messages.insert(1, {"role": "system", "content": force_publish_instruction})
                    temp_system_inserted = True
                    outcome["forced_publish_attempted"] = True
                    self.logger.info("  🚨 Forced final iteration: forcing publish_to_blackboard.")
                # --------------------------------------------------

                api_start_time = time.time()
                try:
                    data = await self._call_api(
                        client,
                        force_tool_choice=force_tool_choice,
                        force_tool_name=force_tool_name
                    )
                except httpx.TimeoutException:
                    self.logger.warning("  ⏱️ API request timed out; proceeding to fallback without retrying.")
                    if temp_system_inserted:
                        self.messages.pop(1)
                    outcome["status"] = "error"
                    outcome["timed_out"] = True
                    break
                except Exception as e:
                    resp_detail = ""
                    if hasattr(e, "response") and getattr(e.response, "text", None):
                        resp_detail = f" | Details: {e.response.text}"
                    self.logger.error(f"  ❌ API error: {e}{resp_detail}", exc_info=True)
                    if temp_system_inserted:
                        self.messages.pop(1)
                    outcome["status"] = "error"
                    outcome["timed_out"] = False
                    break
                finally:
                    if temp_system_inserted:
                        self.messages.pop(1)  # remove the temporary system message

                api_elapsed = time.time() - api_start_time

                choice = data.get("choices", [{}])[0]
                finish_reason = choice.get("finish_reason", "unknown")
                outcome["finish_reason"] = finish_reason
                usage = data.get("usage") or {}
                self.logger.debug(f"  📊 usage: {usage}")

                p_tokens = usage.get("prompt_tokens", 0) or 0
                c_tokens = usage.get("completion_tokens", 0) or 0
                total_prompt_tokens += p_tokens
                total_completion_tokens += c_tokens

                self.logger.debug(
                    f"  📥 LLM response — finish_reason={finish_reason}, "
                    f"prompt_tokens={p_tokens}, completion_tokens={c_tokens}, time={api_elapsed:.2f}s"
                )

                message = choice.get("message", {})
                if not message:
                    self.logger.warning("  ⚠️  Empty message in LLM response")
                    break

                # Extract thoughts/reasoning and clean assistant content
                thoughts, clean_content = extract_thinking_and_content(message, choice)

                iter_tools_called: List[Dict[str, Any]] = []

                assist_msg = {"role": "assistant"}
                if message.get("content"):
                    assist_msg["content"] = message["content"]

                tool_calls = message.get("tool_calls")

                # Recover pseudo tool calls from plain-text JSON
                if not tool_calls:
                    pseudo_calls = self._extract_pseudo_tool_calls(message.get("content") or "")
                    if pseudo_calls:
                        self.logger.warning(
                            f"  ⚠️  Model emitted {len(pseudo_calls)} tool call(s) as plain-text "
                            f"JSON instead of structured tool_calls (finish_reason={finish_reason}) "
                            f"— recovering and executing them."
                        )
                        tool_calls = pseudo_calls
                        assist_msg.pop("content", None)

                if tool_calls:
                    assist_msg["tool_calls"] = tool_calls
                    self.messages.append(assist_msg)

                    for tc in tool_calls:
                        func_name = tc.get("function", {}).get("name")
                        if not func_name:
                            self.logger.warning(f"  ⚠️  Ignoring malformed tool call payload: {tc}")
                            continue

                        func_args_str = tc.get("function", {}).get("arguments", "{}")
                        cache_key = f"{func_name}:{func_args_str}"

                        tool_t0 = time.time()
                        if func_name != "publish_to_blackboard" and cache_key in self._tool_cache:
                            result = self._tool_cache[cache_key]
                            tool_elapsed = time.time() - tool_t0
                            self.logger.debug(f"  ⚡ Using cached tool result for {func_name}")
                        else:
                            try:
                                func_args = json.loads(func_args_str) if isinstance(func_args_str, str) else (func_args_str or {})
                                if not isinstance(func_args, dict):
                                    func_args = {}
                                if func_name in self.tool_map:
                                    filtered = filter_tool_kwargs(self.tool_map[func_name], func_args)
                                    result = self.tool_map[func_name](**filtered)
                                    if inspect.isawaitable(result):
                                        result = await result
                                    if func_name != "publish_to_blackboard":
                                        self._tool_cache[cache_key] = result
                                else:
                                    result = f"Error: Tool '{func_name}' not found in tool_map."
                                    self.logger.error(f"  ❌ Tool not found: {func_name}. Available: {list(self.tool_map.keys())}")
                            except Exception as e:
                                self.logger.error(f"  ❌ Tool execution error [{func_name}]: {e}", exc_info=True)
                                result = f"Error executing tool '{func_name}': {str(e)}"
                            tool_elapsed = time.time() - tool_t0

                        outcome["tool_calls"] += 1

                        # Process publish_to_blackboard
                        if func_name == "publish_to_blackboard":
                            result_text = result if isinstance(result, str) else json.dumps(result)
                            if "successfully" in result_text.lower():
                                outcome["published"] = True
                                try:
                                    p_args = json.loads(func_args_str) if isinstance(func_args_str, str) else func_args_str
                                    outcome["published_event"] = {
                                        "topic": p_args.get("topic"),
                                        "act": p_args.get("act"),
                                        "urgency": p_args.get("urgency"),
                                        "to": p_args.get("to"),
                                        "thread_id": p_args.get("thread_id"),
                                        "message": (p_args.get("message") or "")[:200]
                                    }
                                except Exception:
                                    outcome["published_event"] = {"status": "published"}

                        try:
                            result_str = result if isinstance(result, str) else json.dumps(result)
                        except TypeError:
                            result_str = str(result)

                        result_preview = result_str[:800] + ("...[truncated]" if len(result_str) > 800 else "")
                        iter_tools_called.append({
                            "tool_name": func_name,
                            "tool_args": json.loads(func_args_str) if isinstance(func_args_str, str) and func_args_str.startswith("{") else func_args_str,
                            "tool_output": result_preview,
                            "duration": f"{tool_elapsed:.2f}s"
                        })

                        if len(result_str) > LLM_TOOL_RESULT_MAX_CHARS:
                            result_str = result_str[:LLM_TOOL_RESULT_MAX_CHARS] + "...[truncated]"

                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id", "call_unknown"),
                            "name": func_name,
                            "content": result_str
                        })
                    self._trim_memory()
                else:
                    # No tool calls – record the assistant’s content
                    if message.get("content"):
                        self.messages.append(assist_msg)
                        outcome["last_content"] = clean_content or message["content"]
                    self.logger.debug(f"  ✅ LLM finished reasoning (no tool calls, finish_reason={finish_reason})")

                    if finish_reason == "length":
                        outcome["truncated_mid_thought"] = True

                iter_total_time = time.time() - iter_start_time
                inferences.append({
                    "iteration": loop_idx + 1,
                    "inference_time": f"{api_elapsed:.2f}s",
                    "total_iteration_time": f"{iter_total_time:.2f}s",
                    "thoughts": thoughts,
                    "output": clean_content or (message.get("content") or ""),
                    "tools_called": iter_tools_called,
                })

                # Early break conditions: stop iterating if published or no tool calls were made
                if outcome["published"]:
                    self.logger.debug("  ✅ Event published to blackboard; exiting ReAct loop early.")
                    break
                if not tool_calls:
                    self.logger.debug("  ✅ ReAct loop finished (no tool calls executed).")
                    break

        total_loop_time = time.time() - loop_start_time

        # Assemble and log trace summary
        trace_summary = {
            "agent": self.logger.name,
            "model": self.model,
            "num_iterations": len(inferences),
            "total_time": f"{total_loop_time:.2f}s",
            "stimulus": stimulus or {
                "type": "internal_event_or_routine",
                "sender": "internal",
                "topic": "routine",
                "act": "inform",
                "urgency": "normal",
                "thread_id": "none",
                "message": ""
            },
            "context_snippet": context_snippet,
            "inference": inferences,
            "final_output": outcome.get("last_content", ""),
            "published": outcome.get("published_event") or (True if outcome.get("published") else False),
            "tokens": {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
            }
        }
        outcome["trace"] = trace_summary
        self.last_run = outcome

        self._log_react_trace(trace_summary)
        return outcome