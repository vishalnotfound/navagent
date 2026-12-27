"""Provider-neutral chat interface with tool calling (OpenAI message format)."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    raw_arguments: str = "{}"

    def arguments(self) -> dict[str, Any]:
        """Parsed arguments; raises ValueError if they are not a JSON object."""
        raw = self.raw_arguments.strip() if isinstance(self.raw_arguments, str) else self.raw_arguments
        if raw in ("", None):
            return {}
        if isinstance(raw, dict):
            return raw
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("tool arguments must be a JSON object")
        return data

    def to_message(self) -> dict:
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.raw_arguments}}


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Native response items stay in memory for subsequent calls in this request.
    output_items: list[Any] = field(default_factory=list, repr=False)


class LLMClient(ABC):
    provider: str = "abstract"
    model: str = "abstract"

    @abstractmethod
    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        """Send the conversation and tool schemas; return text and/or tool calls."""


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def tool_calls_from_text(content: str | None, known_tools: set[str], prefix: str = "text") -> list[ToolCall]:
    """Fallback for models that write a tool call as JSON text instead of using the API field.

    Accepts {"name": ..., "arguments": {...}} or {"tool": ..., "args": {...}}, alone
    or in a list, optionally inside a code fence.
    """
    if not content:
        return []
    m = _JSON_BLOCK.search(content)
    candidates: list[Any] = []
    for blob in (content.strip(), m.group(0) if m else None):
        if not blob:
            continue
        blob = blob.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            data = json.loads(blob)
        except (json.JSONDecodeError, ValueError):
            continue
        candidates = data if isinstance(data, list) else [data]
        break
    calls = []
    for i, item in enumerate(candidates):
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("tool") or (item.get("function") or {}).get("name")
        args = item.get("arguments", item.get("args", item.get("parameters", (item.get("function") or {}).get("arguments", {}))))
        if name in known_tools:
            raw = args if isinstance(args, str) else json.dumps(args or {})
            calls.append(ToolCall(id=f"{prefix}_{i}", name=name, raw_arguments=raw))
    return calls
