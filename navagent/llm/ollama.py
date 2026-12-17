"""A local Ollama model through its native /api/chat endpoint (tool calling)."""
from __future__ import annotations

import itertools
import json
from typing import Any

from ..errors import LLMError
from .base import LLMClient, LLMResponse, ToolCall, tool_calls_from_text


class OllamaClient(LLMClient):
    provider = "ollama"

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
        temperature: float = 0.0,
        transport: Any = None,
    ) -> None:
        if not model:
            raise LLMError("LLM_PROVIDER=ollama needs OLLAMA_MODEL")
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - installed with the openai package
            raise LLMError("the 'httpx' package is not installed") from exc
        self.model = model
        self.temperature = temperature
        self._http = httpx.Client(base_url=host.rstrip("/"), timeout=timeout, transport=transport)
        self._ids = itertools.count(1)

    @staticmethod
    def _to_ollama(messages: list[dict]) -> list[dict]:
        names: dict[str, str] = {}
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    names[c["id"]] = c["function"]["name"]
                    try:
                        args = json.loads(c["function"]["arguments"] or "{}")
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    calls.append({"function": {"name": c["function"]["name"], "arguments": args}})
                out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
            elif m["role"] == "tool":
                item = {"role": "tool", "content": m["content"]}
                if m.get("tool_call_id") in names:
                    item["tool_name"] = names[m["tool_call_id"]]
                out.append(item)
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        return out

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": self._to_ollama(messages),
            "tools": tools,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        try:
            r = self._http.post("/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
        except Exception as exc:  # noqa: BLE001 - network, HTTP and JSON errors alike
            raise LLMError(f"Ollama request failed: {type(exc).__name__}: {exc}") from exc
        msg = data.get("message") or {}
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments", {})
            raw = args if isinstance(args, str) else json.dumps(args)
            calls.append(ToolCall(id=f"ollama_{next(self._ids)}", name=fn.get("name", ""), raw_arguments=raw))
        if not calls:
            known = {t["function"]["name"] for t in tools}
            calls = tool_calls_from_text(msg.get("content"), known, prefix=f"ollama_{next(self._ids)}")
        return LLMResponse(content=msg.get("content"), tool_calls=calls)
