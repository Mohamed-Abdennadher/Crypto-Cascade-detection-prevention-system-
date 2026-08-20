import json
import logging
import os
from typing import Callable, Dict, Any, List

import httpx


class LLMEngine:
    """
    Handles LLM interactions (OpenRouter / Groq) with tool calling capabilities
    and conversation memory management.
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
    ):
        self.logger = logging.getLogger(logger_name)
        self.api_key = (api_key or os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))).strip()
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")).strip()
        self.model = (model or os.getenv("LLM_MODEL", "gpt-4o-mini")).strip()
        
        self.system_prompt = system_prompt
        self.tools = tools or []
        self.tool_map = tool_map or {}
        
        # Memory stores the running conversation
        self.messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        self.last_run: Dict[str, Any] = {
            "status": "ok",
            "timed_out": False,
            "tool_calls": 0,
            "published": False,
        }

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
        ] + thread_messages

    def _trim_memory(self):
        """
        Keep the system prompt and the last N messages to prevent context overflow.
        We'll keep the last 15 messages max to allow a full think/act loop + previous state.
        """
        if len(self.messages) > 8:
            self.messages = [self.messages[0]] + self.messages[-7:]

    async def _call_api(self, client: httpx.AsyncClient) -> Dict:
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
        }

        payload["max_tokens"] = LLM_MAX_TOKENS
        payload["stream"] = False
        if is_nvidia:
            payload["top_p"] = 0.95

        if self.tools:
            payload["tools"] = self.tools
            payload["tool_choice"] = "auto"

        response = await client.post(endpoint, headers=headers, json=payload, timeout=30.0)
        response.raise_for_status()
        return response.json()

    async def run_loop(self, max_loops: int = 15):
        """
        Executes a ReAct (Reason/Act) loop up to max_loops times.
        Calls the LLM, executes any requested tools, and feeds the results back.
        Returns when the LLM stops calling tools or max_loops is reached.
        Agents self-regulate via prompt Rule #1 (reply "NO" if nothing to add).
        Logs every request, response, tool call, tool result, and error verbosely.
        """
        self.logger.debug(
            f"  📤 LLM request — model={self.model}, "
            f"messages={len(self.messages)}, tools={len(self.tools)}"
        )

        async with httpx.AsyncClient() as client:
            for loop_idx in range(max_loops):
                self.logger.debug(f"  🔁 LLM loop iteration {loop_idx + 1}/{max_loops}")
                try:
                    data = await self._call_api(client)
                except httpx.HTTPStatusError as e:
                    err_body = ""
                    try:
                        err_body = e.response.text
                    except Exception:
                        pass
                    self.logger.error(
                        f"  ❌ LLM HTTP {e.response.status_code} Error on endpoint {self.base_url}: {err_body or e}"
                    )
                    break
                except httpx.TimeoutException as e:
                    self.logger.error(f"  ❌ LLM Request Timeout (30s) on {self.base_url}: {e}")
                    break
                except Exception as e:
                    self.logger.error(f"  ❌ LLM API Error: {e}", exc_info=True)
                    break

                
                # Log raw finish_reason for diagnosis
                choice = data.get("choices", [{}])[0]
                finish_reason = choice.get("finish_reason", "unknown")
                usage = data.get("usage", {})
                self.logger.debug(
                    f"  📥 LLM response — finish_reason={finish_reason}, "
                    f"prompt_tokens={usage.get('prompt_tokens', '?')}, "
                    f"completion_tokens={usage.get('completion_tokens', '?')}"
                )

                message = choice.get("message", {})
                
                if not message:
                    self.logger.warning("  ⚠️  Empty message in LLM response")
                    break

                # Append the assistant's message to memory
                assist_msg = {"role": "assistant"}
                if message.get("content"):
                    assist_msg["content"] = message["content"]
                    thought = message['content'][:200].replace('\n', ' ')
                    self.logger.info(f"  💭 {thought}{'...' if len(message['content']) > 200 else ''}")
                
                tool_calls = message.get("tool_calls")
                if tool_calls:
                    assist_msg["tool_calls"] = tool_calls
                    self.messages.append(assist_msg)

                    # Execute tools
                    for tc in tool_calls:
                        func_name = tc.get("function", {}).get("name")
                        if not func_name:
                            self.logger.warning(f"  ⚠️  Ignoring malformed tool call payload: {tc}")
                            continue

                        func_args_str = tc.get("function", {}).get("arguments", "{}")
                        self.logger.info(f"  🔧 {func_name}({func_args_str if func_args_str != '{}' else ''})")

                        try:
                            func_args = json.loads(func_args_str) if isinstance(func_args_str, str) else func_args_str
                            if func_name in self.tool_map:
                                result = self.tool_map[func_name](**func_args)
                                import inspect
                                if inspect.isawaitable(result):
                                    result = await result
                            else:
                                result = f"Error: Tool '{func_name}' not found in tool_map."
                                self.logger.error(f"  ❌ Tool not found: {func_name}. Available: {list(self.tool_map.keys())}")
                        except Exception as e:
                            self.logger.error(f"  ❌ Tool execution error [{func_name}]: {e}", exc_info=True)
                            result = f"Error executing tool '{func_name}': {str(e)}"

                        result_str = json.dumps(result)
                        if len(result_str) > LLM_TOOL_RESULT_MAX_CHARS:
                            result_str = result_str[:LLM_TOOL_RESULT_MAX_CHARS] + "...[truncated]"
                        self.logger.debug(
                            f"  📦 Tool result [{func_name}]: "
                            f"{result_str[:300]}{'...' if len(result_str) > 300 else ''}"
                        )

                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id", "call_unknown"),
                            "name": func_name,
                            "content": result_str
                        })
                else:
                    # No tool calls — LLM finished reasoning
                    if message.get("content"):
                        self.messages.append(assist_msg)
                        outcome["last_content"] = message["content"]
                    self.logger.debug(f"  ✅ LLM finished reasoning (no tool calls, finish_reason={finish_reason})")
                    break
