"""OpenAI Responses for GPT-6 Luna and Chat Completions for compatible endpoints."""
from __future__ import annotations

from typing import Any

from ..errors import LLMError
from .base import LLMClient, LLMResponse, ToolCall, tool_calls_from_text


class OpenAICompatibleClient(LLMClient):
    provider = "openai"

    def __init__(
        self,
        model: str | None,
        api_key: str | None,
        base_url: str | None = None,
        timeout: float = 120.0,
        temperature: float = 0.0,
        client: Any = None,
        reasoning_effort: str = "medium",
    ) -> None:
        if not model:
            raise LLMError("LLM_PROVIDER=openai needs OPENAI_MODEL")
        if not api_key and not base_url:
            raise LLMError("LLM_PROVIDER=openai needs OPENAI_API_KEY (or OPENAI_BASE_URL for a keyless local server)")
        self.use_responses = model == "gpt-6-luna" or model.startswith("gpt-6-luna-")
        if self.use_responses and reasoning_effort not in {"none", "low", "medium", "high", "xhigh", "max"}:
            raise LLMError("OPENAI_REASONING_EFFORT must be none, low, medium, high, xhigh, or max")
        self.reasoning_effort = reasoning_effort
        self.model = model
        self.temperature = temperature
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - dependency listed in requirements.txt
                raise LLMError("the 'openai' package is not installed") from exc
            client = OpenAI(api_key=api_key or "not-needed", base_url=base_url, timeout=timeout, max_retries=0)
        self._client = client

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        try:
            if self.use_responses:
                return self._responses_chat(messages, tools)
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=self.temperature,
            )
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001 - every client error becomes an LLMError
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        try:
            msg = resp.choices[0].message
        except (AttributeError, IndexError) as exc:
            raise LLMError("the endpoint returned no message") from exc
        calls = [
            ToolCall(id=c.id or f"call_{i}", name=c.function.name, raw_arguments=c.function.arguments or "{}")
            for i, c in enumerate(msg.tool_calls or [])
        ]
        if not calls:
            known = {t["function"]["name"] for t in tools}
            calls = tool_calls_from_text(msg.content, known)
        return LLMResponse(content=msg.content, tool_calls=calls)

    def _responses_chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        # Replay the complete output, including encrypted reasoning and function
        # calls, before submitting each tool result under its original call_id.
        items: list[Any] = []
        for message in messages:
            if message["role"] == "tool":
                items.append({"type": "function_call_output", "call_id": message["tool_call_id"],
                              "output": message["content"]})
            elif "output_items" in message:
                items.extend(message["output_items"])
            else:
                items.append(message)

        # Optional constraint fields must stay optional in Responses.
        functions = [{"type": "function", **tool["function"], "strict": False} for tool in tools]
        response = self._client.responses.create(
            model=self.model,
            input=items,
            tools=functions,
            tool_choice="auto",
            parallel_tool_calls=False,
            reasoning={"effort": self.reasoning_effort},
            store=False,
            include=["reasoning.encrypted_content"],
        )
        if response.status != "completed":
            raise LLMError(f"Responses API returned status {response.status}")
        calls = [
            ToolCall(id=item.call_id, name=item.name, raw_arguments=item.arguments)
            for item in response.output if item.type == "function_call"
        ]
        return LLMResponse(content=response.output_text, tool_calls=calls, output_items=response.output)
